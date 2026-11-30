"""Serial, weight-backed reconstruction of the Chai 0.6.1 trunk.

This is a parity scaffold, not a prediction backend.  It follows the exported
root order and is meant to be compared against ``trunk.pt`` on identical
inputs before any of its blocks are context-parallelised.
"""
from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .chai1_exact_msa import ExactMSABlock
from .chai1_exact_pairformer import ExactPairformerBlock, _Weights, _ln
from .chai1_exact_template import ExactTemplatePairformer


class _LayerNormLinear(nn.Module):
    """Parameter-free Sequential wrapper represented by LayerNorm then Linear."""

    def __init__(self, exported: Mapping[str, torch.Tensor], prefix: str):
        super().__init__()
        self.w = _Weights()
        for suffix in ("0.weight", "0.bias", "1.weight"):
            self.w.add(suffix, exported[f"{prefix}.{suffix}"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(
            _ln(x, self.w.get("0.weight"), self.w.get("0.bias")),
            self.w.get("1.weight"),
        )


class ExactTemplateEmbedder(nn.Module):
    """Root-level Chai template embedding, excluding feature generation."""

    def __init__(self, exported: Mapping[str, torch.Tensor]):
        super().__init__()
        self.proj_in = _LayerNormLinear(exported, "template_embedder.proj_in")
        self.pairformer = ExactTemplatePairformer(exported)
        self.w = _Weights()
        for suffix in (
            "template_layernorm.weight",
            "template_layernorm.bias",
            "proj_out.1.weight",
        ):
            self.w.add(suffix, exported[f"template_embedder.{suffix}"])

    def forward(self, pair: torch.Tensor, template_feats: torch.Tensor,
                template_masks: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        # Chai evaluates each of four template feature planes independently,
        # normalizes/masks them, averages across available templates, and
        # projects the result back to the 256-wide pair representation.
        base = self.proj_in(pair)
        outputs = []
        for index in range(template_feats.shape[1]):
            mask = template_masks[:, index] & pair_mask
            z = base + template_feats[:, index]
            z = self.pairformer(z, mask)
            z = _ln(z, self.w.get("template_layernorm.weight"), self.w.get("template_layernorm.bias"))
            outputs.append(z * mask[..., None])
        stacked = torch.stack(outputs, dim=1)
        available = template_masks.any(dim=(-2, -1)).sum(dim=1).clamp_min(1)
        averaged = stacked.sum(dim=1) / available[:, None, None, None]
        # proj_out.0 is a parameter-free ReLU in the released Sequential.
        return pair + F.linear(F.relu(averaged), self.w.get("proj_out.1.weight"))

    def forward_context_parallel(self, pair: torch.Tensor, template_feats: torch.Tensor,
                                 template_masks: torch.Tensor, pair_mask: torch.Tensor,
                                 cp) -> torch.Tensor:
        """Distributed equivalent of :meth:`forward` for pair rows.

        Inputs are already sliced to [local_rows, N, ...].  Template presence
        is reduced globally because a template may have no atoms in one rank's
        row slice but still be valid overall.
        """
        import torch.distributed as dist

        any_template = template_masks.any().to(torch.int32)
        dist.all_reduce(any_template, op=dist.ReduceOp.MAX)
        if not bool(any_template.item()):
            return pair

        base = self.proj_in(pair)
        outputs = []
        for index in range(template_feats.shape[0]):
            mask = template_masks[index] & pair_mask
            z = base + template_feats[index]
            z = self.pairformer.forward_context_parallel(z, mask, cp)
            z = _ln(z, self.w.get("template_layernorm.weight"), self.w.get("template_layernorm.bias"))
            outputs.append(z * mask[..., None])
        stacked = torch.stack(outputs, dim=0)
        local_present = template_masks.any(dim=(-2, -1)).to(torch.int64)
        dist.all_reduce(local_present, op=dist.ReduceOp.MAX)
        available = local_present.sum().clamp_min(1)
        averaged = stacked.sum(dim=0) / available
        return pair + F.linear(F.relu(averaged), self.w.get("proj_out.1.weight"))


class ExactChaiTrunk(nn.Module):
    """Complete serial trunk order for the 0.6.1 256-token exported entrypoint."""

    def __init__(self, exported: Mapping[str, torch.Tensor]):
        super().__init__()
        self.single_recycle = _LayerNormLinear(exported, "token_single_recycle_proj")
        self.pair_recycle = _LayerNormLinear(exported, "token_pair_recycle_proj")
        self.template = ExactTemplateEmbedder(exported)
        self.w = _Weights()
        self.w.add("msa_module.linear_s2m.weight", exported["msa_module.linear_s2m.weight"])
        self.msa_blocks = nn.ModuleList([ExactMSABlock(exported, index) for index in range(4)])
        self.pairformer = nn.ModuleList([ExactPairformerBlock(exported, index) for index in range(48)])

    def distribute(self, devices):
        """Split layer weights across GPUs; activations remain unsharded.

        This is sequential model parallelism, not context parallelism. It
        reduces weight residency but does not remove quadratic pair memory.
        """
        devices = [torch.device(d) for d in devices]
        if not devices:
            raise ValueError('At least one device is required')
        self.to(devices[0])
        for i, block in enumerate(self.pairformer):
            block.to(devices[min(i * len(devices) // len(self.pairformer), len(devices) - 1)])
        return self

    def forward(self, single_initial: torch.Tensor, pair_initial: torch.Tensor,
                single_recycled: torch.Tensor, pair_recycled: torch.Tensor,
                msa_input: torch.Tensor, msa_mask: torch.Tensor,
                template_feats: torch.Tensor, template_masks: torch.Tensor,
                single_mask: torch.Tensor, pair_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        single, pair = self.before_pairformer(single_initial, pair_initial, single_recycled, pair_recycled,
                                              msa_input, msa_mask, template_feats, template_masks, pair_mask)
        for block in self.pairformer:
            device = next(block.buffers()).device
            single, pair = single.to(device), pair.to(device)
            single_mask, pair_mask = single_mask.to(device), pair_mask.to(device)
            single, pair = block(single, pair, single_mask, pair_mask)
        return single, pair

    def before_pairformer(self, single_initial: torch.Tensor, pair_initial: torch.Tensor,
                          single_recycled: torch.Tensor, pair_recycled: torch.Tensor,
                          msa_input: torch.Tensor, msa_mask: torch.Tensor,
                          template_feats: torch.Tensor, template_masks: torch.Tensor,
                          pair_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pair = pair_initial + self.pair_recycle(pair_recycled)
        single = single_initial + self.single_recycle(single_recycled)
        pair = self.template(pair, template_feats, template_masks, pair_mask)
        template_pair = pair
        msa = msa_input + F.linear(single, self.w.get("msa_module.linear_s2m.weight"))[:, None]
        # The first three MSA cycles are conventional residual updates.  The
        # exported fourth cycle is different: its final residual is anchored
        # to the template pair representation (not the immediately preceding
        # pair state).  This is easy to miss when reading the flattened JIT
        # graph and was the source of a large downstream parity error.
        for block in self.msa_blocks[:3]:
            msa, pair = block(msa, pair, msa_mask, pair_mask)
        final_block = self.msa_blocks[3]
        pair_input = pair + final_block.opm(msa, msa_mask)
        pair_after_parallel = (
            pair_input
            + final_block.tri_mul(pair_input, pair_mask)
            + final_block.pair_transition(pair_input)
        )
        pair = template_pair + (
            pair_after_parallel
            + final_block.tri_att(pair_after_parallel, pair_mask)
        )
        return single, pair

    def forward_context_parallel(self, single_initial: torch.Tensor, pair_initial: torch.Tensor,
                                 single_recycled: torch.Tensor, pair_recycled: torch.Tensor,
                                 msa_input: torch.Tensor, msa_mask: torch.Tensor,
                                 template_feats: torch.Tensor, template_masks: torch.Tensor,
                                 single_mask: torch.Tensor, pair_mask: torch.Tensor, cp) -> tuple[torch.Tensor, torch.Tensor]:
        from .comm import gather_rows
        from .exact_sharded import pairformer_stack
        # Context parallelism requires equal row blocks.  Chai can internally
        # crop an input to a token count that is not divisible by the selected
        # GPU count. Add masked zero tokens only inside this reconstructed
        # trunk, then remove them from the returned representations.
        real_tokens = pair_initial.shape[1]
        padded_tokens = ((real_tokens + cp.P - 1) // cp.P) * cp.P
        if padded_tokens != real_tokens:
            extra = padded_tokens - real_tokens

            def pad_tokens(x, dims):
                for dim in dims:
                    shape = list(x.shape)
                    shape[dim] = extra
                    x = torch.cat((x, x.new_zeros(shape)), dim=dim)
                return x

            single_initial = pad_tokens(single_initial, (1,))
            single_recycled = pad_tokens(single_recycled, (1,))
            pair_initial = pad_tokens(pair_initial, (1, 2))
            pair_recycled = pad_tokens(pair_recycled, (1, 2))
            msa_input = pad_tokens(msa_input, (2,))
            msa_mask = pad_tokens(msa_mask, (2,)).bool()
            template_feats = pad_tokens(template_feats, (2, 3))
            template_masks = pad_tokens(template_masks, (2, 3)).bool()
            single_mask = pad_tokens(single_mask, (1,)).bool()
            pair_mask = pad_tokens(pair_mask, (1, 2)).bool()
        # The template Pairformer is the first large quadratic stage.  Keep
        # only a row slice before it runs; running it serially on every rank
        # consumed the memory saved by the distributed main Pairformer.
        rows = cp.rows(pair_initial.shape[1])
        pair_initial_local = cp.shard(pair_initial[0])
        pair_recycled_local = cp.shard(pair_recycled[0])
        template_feats_local = template_feats[0, :, rows]
        template_masks_local = template_masks[0, :, rows]
        local_pair_mask = cp.shard(pair_mask[0])
        # Release the full quadratic inputs before the first distributed
        # template update.  Their local slices above are the only pieces the
        # CP path needs, and retaining both consumed several GB per rank.
        # This experimental CP runner uses one trunk recycle.  Once the local
        # copies above exist, the caller's full pair tensors are not needed by
        # any later stage of that recycle; release their storage explicitly.
        # (Do not enable this for multi-recycle production inference.)
        pair_initial.set_(pair_initial.new_empty(0))
        pair_recycled.set_(pair_recycled.new_empty(0))
        del pair_initial, pair_recycled, template_feats, template_masks

        # Apply the recycle projection after slicing.  The layer norm inside
        # this projection promotes to fp32; doing it on the full N×N pair
        # tensor recreated a 4 GB temporary on every rank.
        pair = pair_initial_local + self.pair_recycle(pair_recycled_local)
        single = single_initial + self.single_recycle(single_recycled)
        pair_local = self.template.forward_context_parallel(
            pair, template_feats_local, template_masks_local, local_pair_mask, cp,
        )
        # Keep the MSA pair path distributed as well.  Its OPM and triangular
        # updates are quadratic and otherwise recreate a full pair tensor on
        # every rank before the main Pairformer starts.
        pair = pair_local
        template_pair = pair
        # Chai's exported runner pads every MSA to 16,384 rows.  Rows whose
        # mask is entirely false make no contribution to OPM or pair-weighted
        # averaging, but converting them to fp32 costs several GB.  Remove
        # only those mathematically inert rows before the reconstructed MSA
        # stack; real alignment rows remain untouched.
        active_msa_rows = msa_mask[0].any(dim=-1)
        # Some inputs have no MSA at all.  Retain one fully masked padding row
        # so downstream exported-shape logic still has a nonzero depth.
        if not bool(active_msa_rows.any()):
            active_msa_rows = active_msa_rows.clone()
            active_msa_rows[0] = True
        msa_input = msa_input[:, active_msa_rows]
        msa_mask = msa_mask[:, active_msa_rows]
        msa = msa_input + F.linear(single, self.w.get("msa_module.linear_s2m.weight"))[:, None]
        for block in self.msa_blocks[:3]:
            msa, pair = block.forward_context_parallel(msa, pair, msa_mask, local_pair_mask, cp)
        final_block = self.msa_blocks[3]
        pair_input = pair + final_block.opm.forward_context_parallel(msa, msa_mask, cp)[0]
        from .exact_sharded import triangle_multiplication, _triangle_attention_start
        pair_after_parallel = (pair_input + triangle_multiplication(final_block.tri_mul, pair_input, local_pair_mask, cp)
                               + final_block.pair_transition.forward_chunked(pair_input))
        pair = template_pair + (pair_after_parallel
                                + _triangle_attention_start(final_block.tri_att, pair_after_parallel, local_pair_mask, cp))
        single, pair = pairformer_stack(self.pairformer, single[0], pair,
                                        single_mask[0], local_pair_mask, cp)
        return single[None, :real_tokens], gather_rows(pair, cp)[None, :real_tokens, :real_tokens]

    def pair_stages(self, single_initial: torch.Tensor, pair_initial: torch.Tensor,
                    single_recycled: torch.Tensor, pair_recycled: torch.Tensor,
                    msa_input: torch.Tensor, msa_mask: torch.Tensor,
                    template_feats: torch.Tensor, template_masks: torch.Tensor,
                    single_mask: torch.Tensor, pair_mask: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return pair states after template embedding and each MSA pair cycle."""
        pair = pair_initial + self.pair_recycle(pair_recycled)
        single = single_initial + self.single_recycle(single_recycled)
        pair = self.template(pair, template_feats, template_masks, pair_mask)
        template_pair = pair
        stages = [pair]
        msa = msa_input + F.linear(single, self.w.get("msa_module.linear_s2m.weight"))[:, None]
        for block in self.msa_blocks[:3]:
            msa, pair = block(msa, pair, msa_mask, pair_mask)
            stages.append(pair)
        final_block = self.msa_blocks[3]
        pair_input = pair + final_block.opm(msa, msa_mask)
        pair_after_parallel = (
            pair_input
            + final_block.tri_mul(pair_input, pair_mask)
            + final_block.pair_transition(pair_input)
        )
        pair = template_pair + (
            pair_after_parallel
            + final_block.tri_att(pair_after_parallel, pair_mask)
        )
        stages.append(pair)
        return tuple(stages)
