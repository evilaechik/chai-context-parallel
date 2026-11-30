"""Row-sharded operations using the reconstructed Chai weights.

Inputs have no batch dimension; each rank owns [N/world, N, C].
"""
import torch
import torch.nn.functional as F
from .comm import gather_rows, ring_outer, transpose_pair
from .chai1_exact_pairformer import _ln, _ln_fp32


def triangle_multiplication(module, z, mask, cp):
    w = module.w
    x = _ln(z, w.get('layernorm_z_in.weight'), w.get('layernorm_z_in.bias'))
    c = z.shape[-1]
    pw = w.get('merged_linear_p.weight')
    gw = w.get('merged_linear_g.weight')
    first = F.linear(x, pw[:2*c]) * torch.sigmoid(F.linear(x, gw[:2*c]))
    a1, b1 = first.chunk(2, dim=-1)
    outgoing = ring_outer(a1.masked_fill(~mask[..., None], 0), b1, cp)
    del first, a1, b1
    # Incoming contracts the first pair index; transpose both operands into
    # row ownership before performing the same distributed contraction.
    mask_t = transpose_pair(mask[..., None], cp).squeeze(-1)
    second = F.linear(x, pw[2*c:4*c]) * torch.sigmoid(F.linear(x, gw[2*c:4*c]))
    a2, b2 = second.chunk(2, dim=-1)
    a2 = a2.masked_fill(~mask_t[..., None], 0)
    incoming = ring_outer(transpose_pair(a2, cp), transpose_pair(b2, cp), cp)
    del second, a2, b2, x
    # Normalize and project independent row slices.  Normalizing the whole
    # slab promotes two large bf16 tensors to fp32 at the same time.
    result = torch.empty_like(z)
    for start in range(0, z.shape[0], 16):
        stop = min(start + 16, z.shape[0])
        combined = _ln_fp32(outgoing[start:stop]) + _ln_fp32(incoming[start:stop])
        gate_input = _ln(z[start:stop], w.get('layernorm_z_in.weight'), w.get('layernorm_z_in.bias'))
        gate = torch.sigmoid(F.linear(gate_input, gw[4*c:5*c]))
        result[start:stop] = F.linear(
            combined.to(z.dtype), w.get('linear_z_out.weight')
        ) * gate
    return result


def _triangle_attention_start(module, z, mask, cp, return_parts=False):
    """Exact Chai triangle attention for locally-owned first pair rows."""
    w = module.w
    n, N, _ = z.shape
    pair = _ln(z)
    # Pair bias is indexed by (j,k), so it is narrow enough to replicate.
    raw_bias = gather_rows(F.linear(pair, w.get('pair2b.weight')), cp)
    raw_bias = raw_bias.view(N, N, 2, 4).permute(2, 3, 0, 1)
    full_mask = gather_rows(mask, cp)

    def direction(x, bias, weight, key_mask):
        # Chai stores [head, q/k/v/gate, channel] after projection.
        qkvg = F.linear(x, weight).view(n, N, 4, 4, -1).permute(3, 2, 0, 1, 4)
        q, k, v, gate = qkvg.unbind(0)
        # i is implemented as the attention-head axis; each local i remains local.
        # ``n`` is the local row/head axis.  The pair bias is the same for
        # every such row, so retain its singleton axis and let SDPA broadcast
        # it.  ``expand`` followed by ``masked_fill`` materialized an
        # [heads, n, N, N] temporary (32 GB at the long-input test size).
        attention_bias = bias[:, None].masked_fill(~key_mask[None, None], -10000)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_bias)
        return (out * torch.sigmoid(gate)).permute(1, 2, 0, 3).reshape(n, N, -1)

    out_start = direction(pair, raw_bias[0], w.get('pair2qkvg1.weight'), full_mask)
    pair_t = transpose_pair(pair, cp)
    # Chai combines this transposed-direction result in its current layout.
    # It must remain in that layout; transposing it back produces an incorrect
    # end update even though it has the same shape.
    out_end = direction(pair_t, raw_bias[1], w.get('pair2qkvg2.weight'), full_mask.transpose(0, 1))
    scaled = w.get('linear_out.weight') * w.get('out_scalers')[:, None]
    if return_parts:
        return out_start, out_end
    return F.linear(torch.cat((out_start, out_end), -1), scaled)


def pairformer_pair_update(block, z, mask, cp):
    """Exact row-sharded pair branch of one Chai Pairformer block."""
    return z + triangle_multiplication(block.tri_mul, z, mask, cp) + _triangle_attention_start(block.tri_att, z, mask, cp) + block.pair_transition.forward_chunked(z)


def pair_biased_single_attention(module, single, pair, single_mask, pair_mask, cp):
    """Chai's single update, with query rows aligned to local pair rows."""
    w = module.w
    s = _ln(single, w.get('single_layer_norm.weight'), w.get('single_layer_norm.bias'))
    p = _ln(pair, w.get('pair_layer_norm.weight'), w.get('pair_layer_norm.bias'))
    qkvg = torch.einsum('na,aehd->ehnd', s, w.get('attention.input2qkvg.weight'))
    q, k, v, gate = qkvg.unbind(0)
    q = q + w.get('attention.query_bias')[:, None]
    rows = cp.rows(single.shape[0])
    q, gate = q[:, rows], gate[:, rows]
    bias = F.linear(p, w.get('pair_linear.weight')).permute(2, 0, 1)
    bias = bias.masked_fill(~pair_mask[None], -10000)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    local = torch.einsum('hnd,hdc->nc', out * torch.sigmoid(gate + 1), w.get('attention.output_proj.weight'))
    local = local * single_mask[rows, None]
    return gather_rows(local, cp)


def pairformer_block(block, single, pair, single_mask, pair_mask, cp):
    """Exact distributed result of one Pairformer block."""
    single_input, pair_input = single, pair
    pair = pairformer_pair_update(block, pair_input, pair_mask, cp)
    single = single_input + pair_biased_single_attention(
        block.pair_attention, single_input, pair_input, single_mask, pair_mask, cp
    ) + block.single_transition(single_input)
    return single, pair


def pairformer_stack(blocks, single, pair, single_mask, pair_mask, cp):
    for block in blocks:
        single, pair = pairformer_block(block, single, pair, single_mask, pair_mask, cp)
    return single, pair
