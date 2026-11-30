"""Serial reference for Chai-1's exported Pairformer block.

This module is deliberately separate from the older AF3-style prototype.  Its
operations and tensor layouts were reconstructed from Chai 0.6.1's
``trunk.pt`` TorchScript trace.  It is a reference implementation used for
numerical parity before adding context-parallel communication.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ln(x: torch.Tensor, weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None) -> torch.Tensor:
    # The exported Chai trace promotes every LayerNorm input to float32 and
    # casts it back to bf16 immediately before the following projection.  A
    # direct bf16 LayerNorm is visibly unstable after dozens of trunk blocks.
    target_dtype = x.dtype
    normed = F.layer_norm(
        x.float(),
        (x.shape[-1],),
        None if weight is None else weight.float(),
        None if bias is None else bias.float(),
    )
    return normed.to(target_dtype)


def _ln_fp32(x: torch.Tensor) -> torch.Tensor:
    """Unweighted LayerNorm retained as float32 for a following fp32 sum."""
    return F.layer_norm(x.float(), (x.shape[-1],))


class _Weights(nn.Module):
    """Named, non-trainable tensors that follow their exported Chai names."""

    def add(self, name: str, tensor: torch.Tensor) -> None:
        self.register_buffer(name.replace(".", "__"), tensor.detach().clone())

    def get(self, name: str) -> torch.Tensor:
        return getattr(self, name.replace(".", "__"))


class ExactTransition(nn.Module):
    def __init__(self, exported: Mapping[str, torch.Tensor], prefix: str):
        super().__init__()
        self.w = _Weights()
        for suffix in ("layer_norm.weight", "layer_norm.bias", "linear_no_bias_ab.weight", "linear_out.weight"):
            self.w.add(suffix, exported[f"{prefix}.{suffix}"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _ln(x, self.w.get("layer_norm.weight"), self.w.get("layer_norm.bias"))
        a, b = F.linear(x, self.w.get("linear_no_bias_ab.weight")).chunk(2, dim=-1)
        return F.linear(F.silu(a) * b, self.w.get("linear_out.weight"))

    def forward_chunked(self, x: torch.Tensor, rows: int = 16) -> torch.Tensor:
        """Evaluate a pair transition in row blocks to bound its hidden activations."""
        out = torch.empty_like(x)
        for start in range(0, x.shape[-3], rows):
            out[..., start:start + rows, :, :] = self.forward(
                x[..., start:start + rows, :, :]
            )
        return out


class ExactTriangleMultiplication(nn.Module):
    def __init__(self, exported: Mapping[str, torch.Tensor], prefix: str):
        super().__init__()
        self.w = _Weights()
        for suffix in ("layernorm_z_in.weight", "layernorm_z_in.bias", "merged_linear_p.weight", "merged_linear_g.weight", "linear_z_out.weight"):
            self.w.add(suffix, exported[f"{prefix}.{suffix}"])

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        # This is the two-direction triangular multiplication seen in the export:
        # p has four C-wide chunks; g has those four gates plus one output gate.
        x = _ln(z, self.w.get("layernorm_z_in.weight"), self.w.get("layernorm_z_in.bias"))
        p = F.linear(x, self.w.get("merged_linear_p.weight"))
        g = torch.sigmoid(F.linear(x, self.w.get("merged_linear_g.weight")))
        c = z.shape[-1]
        a1b1, a2b2 = (p * g[..., :-c]).chunk(2, dim=-1)
        a1, b1 = a1b1.chunk(2, dim=-1)
        a2, b2 = a2b2.chunk(2, dim=-1)
        a1 = a1.masked_fill(~pair_mask[..., None], 0)
        a2 = a2.masked_fill(~pair_mask.transpose(-1, -2)[..., None], 0)
        outgoing = torch.einsum("...ikd,...jkd->...ijd", a1, b1)
        incoming = torch.einsum("...kid,...kjd->...ijd", a2, b2)
        # The TorchScript export keeps both unweighted norms in float32 for
        # this sum, then casts the combined tensor once for the projection.
        combined = _ln_fp32(outgoing) + _ln_fp32(incoming)
        projected = F.linear(combined.to(z.dtype), self.w.get("linear_z_out.weight"))
        return projected * g[..., -c:]


class ExactTriangleAttention(nn.Module):
    """The export combines start/end triangle attention in one fused module."""

    def __init__(self, exported: Mapping[str, torch.Tensor], prefix: str):
        super().__init__()
        self.w = _Weights()
        for suffix in ("pair2b.weight", "pair2qkvg1.weight", "pair2qkvg2.weight", "out_scalers", "linear_out.weight"):
            self.w.add(suffix, exported[f"{prefix}.{suffix}"])

    @staticmethod
    def _direction(x: torch.Tensor, bias: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # Chai's weights are [4 * heads * head_dim, pair_dim], with 4 heads and
        # a 64-wide head in the released 0.6.1 export.
        b, n, _, c = x.shape
        heads = 4
        # Export layout is [head, Q/K/V/gate, channel], not the reverse.
        # The TorchScript trace reshapes to [B, N, N, heads, 4, D] and then
        # permutes the Q/K/V/gate axis to the front.
        qkvg = F.linear(x, weight).view(b, n, n, heads, 4, -1).permute(4, 0, 3, 1, 2, 5)
        q, k, v, gate = qkvg.unbind(0)
        # Chai flattens batch × head before SDPA.  The remaining first pair
        # index acts as SDPA's head dimension, which is why the bias carries a
        # singleton in that position in the TorchScript trace.
        d = q.shape[-1]
        q = q.reshape(b * heads, n, n, d)
        k = k.reshape(b * heads, n, n, d)
        v = v.reshape(b * heads, n, n, d)
        gate = gate.reshape(b * heads, n, n, d)
        bias = bias.reshape(b * heads, 1, n, n)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        out = out.reshape(b, heads, n, n, d)
        gate = gate.reshape(b, heads, n, n, d)
        return (out * torch.sigmoid(gate)).permute(0, 2, 3, 1, 4).reshape(b, n, n, -1)

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        b, n, _, _ = z.shape
        pair = _ln(z)
        # pair2b has eight channels: four heads for each triangle direction.
        raw_bias = F.linear(pair, self.w.get("pair2b.weight")).view(b, n, n, 2, 4)
        bias = raw_bias.permute(3, 0, 4, 1, 2)
        valid = pair_mask[:, None]
        out_start = self._direction(pair, bias[0].masked_fill(~valid, -10000), self.w.get("pair2qkvg1.weight"))
        pair_t = pair.transpose(1, 2)
        mask_t = pair_mask.transpose(1, 2)[:, None]
        # Chai transposes the input for the second direction but concatenates
        # the resulting orientation directly with the first direction.
        out_end = self._direction(pair_t, bias[1].masked_fill(~mask_t, -10000), self.w.get("pair2qkvg2.weight"))
        scaled_weight = self.w.get("linear_out.weight") * self.w.get("out_scalers")[:, None]
        return F.linear(torch.cat((out_start, out_end), dim=-1), scaled_weight)


class ExactPairBiasedAttention(nn.Module):
    def __init__(self, exported: Mapping[str, torch.Tensor], prefix: str):
        super().__init__()
        self.w = _Weights()
        for suffix in (
            "single_layer_norm.weight", "single_layer_norm.bias", "pair_layer_norm.weight", "pair_layer_norm.bias",
            "pair_linear.weight", "attention.query_bias", "attention.input2qkvg.weight", "attention.output_proj.weight",
        ):
            self.w.add(suffix, exported[f"{prefix}.{suffix}"])

    def forward(self, single: torch.Tensor, pair: torch.Tensor, single_mask: torch.Tensor,
                pair_mask: torch.Tensor) -> torch.Tensor:
        s = _ln(single, self.w.get("single_layer_norm.weight"), self.w.get("single_layer_norm.bias"))
        p = _ln(pair, self.w.get("pair_layer_norm.weight"), self.w.get("pair_layer_norm.bias"))
        qkvg = torch.einsum("bna,aehd->ebhnd", s, self.w.get("attention.input2qkvg.weight"))
        q, k, v, gate = qkvg.unbind(0)
        q = q + self.w.get("attention.query_bias")[None, :, None]
        bias = F.linear(p, self.w.get("pair_linear.weight")).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~pair_mask[:, None], -10000)
        # The released trunk adds a fixed +1 before the single-attention
        # sigmoid (g44 + CONSTANTS.c0). Triangle attention has no such offset.
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias) * torch.sigmoid(gate + 1)
        update = torch.einsum("bhnd,hdc->bnc", out, self.w.get("attention.output_proj.weight"))
        return update * single_mask[..., None]


@dataclass(frozen=True)
class PairformerSummary:
    pair_width: int
    single_width: int


class ExactPairformerBlock(nn.Module):
    """One exact Chai 0.6.1 Pairformer block, reconstructed from ``trunk.pt``."""

    def __init__(self, exported: Mapping[str, torch.Tensor], index: int):
        super().__init__()
        prefix = f"pairformer_stack.blocks.{index}"
        self.tri_mul = ExactTriangleMultiplication(exported, f"{prefix}.triangle_multiplication")
        self.tri_att = ExactTriangleAttention(exported, f"{prefix}.triangle_attention")
        self.pair_transition = ExactTransition(exported, f"{prefix}.transition_pair")
        self.pair_attention = ExactPairBiasedAttention(exported, f"{prefix}.attention_pair_bias")
        self.single_transition = ExactTransition(exported, f"{prefix}.transition_single")
        self.summary = PairformerSummary(
            pair_width=exported[f"{prefix}.transition_pair.layer_norm.weight"].numel(),
            single_width=exported[f"{prefix}.transition_single.layer_norm.weight"].numel(),
        )

    def forward(self, single: torch.Tensor, pair: torch.Tensor, single_mask: torch.Tensor,
                pair_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Chai evaluates the single and pair branches from the same block input
        # and combines their residual updates afterward.  In particular, the
        # pair-biased single attention reads the *pre-pair-update* tensor.
        # Feeding it the updated pair changes the 48-block trajectory.
        single_input = single
        pair_input = pair
        # In the main Pairformer stack (unlike the MSA pair-update stack),
        # all three pair updates are parallel residual branches of pair_input.
        # This follows the exported block: z + triangle_mul(z) +
        # triangle_attention(z) + transition_pair(z).
        pair = (
            pair_input
            + self.tri_mul(pair_input, pair_mask)
            + self.tri_att(pair_input, pair_mask)
            + self.pair_transition(pair_input)
        )
        single = (
            single_input
            + self.pair_attention(single_input, pair_input, single_mask, pair_mask)
            + self.single_transition(single_input)
        )
        return single, pair
