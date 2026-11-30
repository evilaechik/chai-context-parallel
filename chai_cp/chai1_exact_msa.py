"""Serial reference components for Chai-1's exported MSA stack.

The implementation is reconstructed from the Chai 0.6.1 ``trunk.pt``
TorchScript export.  It is intentionally serial: these routines establish a
numerically checkable baseline before any context-parallel sharding is added.
"""
from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .chai1_exact_pairformer import (
    ExactTransition,
    ExactTriangleAttention,
    ExactTriangleMultiplication,
    _Weights,
    _ln,
)
from .comm import gather_rows
from .exact_sharded import triangle_multiplication, _triangle_attention_start


class ExactOuterProductMean(nn.Module):
    """Chai's OPMv2c pair update for one MSA block."""

    def __init__(self, exported: Mapping[str, torch.Tensor], prefix: str):
        super().__init__()
        self.w = _Weights()
        for suffix in (
            "weight_ab",
            "ln_out.weight",
            "ln_out.bias",
            "linear_out.weight",
            "linear_out.bias",
        ):
            self.w.add(suffix, exported[f"{prefix}.{suffix}"])

    def forward(self, msa: torch.Tensor, msa_mask: torch.Tensor) -> torch.Tensor:
        # The export first applies a non-affine layer norm and zeroes invalid
        # MSA positions.  weight_ab maps the 64-wide MSA representation into
        # two [8 heads x 8 channels] factors.
        x = _ln(msa).masked_fill(~msa_mask[..., None], 0)
        wa, wb = self.w.get("weight_ab").unbind(0)
        a = torch.einsum("hdc,bsnc->bshdn", wa, x)
        b = torch.einsum("hdc,bsnc->bshdn", wb, x)
        # Sum the outer products over MSA rows; this is the unchunked form of
        # Chai's 4096-row accumulation in the TorchScript export.
        outer = torch.einsum("bshdi,bshej->bijhde", a, b)
        batch, length, _, heads, da, db = outer.shape
        outer = outer.reshape(batch, length, length, heads * da * db)
        outer = F.layer_norm(
            outer,
            (outer.shape[-1],),
            self.w.get("ln_out.weight"),
            self.w.get("ln_out.bias"),
            eps=0.1,
        )
        return F.linear(
            outer,
            self.w.get("linear_out.weight"),
            self.w.get("linear_out.bias"),
        )

    def forward_context_parallel(self, msa: torch.Tensor, msa_mask: torch.Tensor, cp) -> torch.Tensor:
        """Return only the locally-owned rows of the OPM pair update."""
        x = _ln(msa).masked_fill(~msa_mask[..., None], 0)
        wa, wb = self.w.get("weight_ab").unbind(0)
        a = torch.einsum("hdc,bsnc->bshdn", wa, x)
        b = torch.einsum("hdc,bsnc->bshdn", wb, x)
        rows = cp.rows(a.shape[-1])
        # LayerNorm promotes a [local_rows, N, 512] outer-product slab and
        # was the next 4 GB peak after pair sharding.  Rows are independent,
        # so process bounded chunks without changing the calculation.
        outputs = []
        for start in range(rows.start, rows.stop, 64):
            stop = min(start + 64, rows.stop)
            outer = torch.einsum("bshdi,bshej->bijhde", a[..., start:stop], b)
            batch, local_length, length, heads, da, db = outer.shape
            outer = outer.reshape(batch, local_length, length, heads * da * db)
            outer = F.layer_norm(
                outer, (outer.shape[-1],), self.w.get("ln_out.weight"),
                self.w.get("ln_out.bias"), eps=0.1,
            )
            outputs.append(F.linear(outer, self.w.get("linear_out.weight"), self.w.get("linear_out.bias")))
        return torch.cat(outputs, dim=1)


class ExactMSAPairWeightedAveraging(nn.Module):
    """Chai's pair-biased MSA averaging with output gating."""

    def __init__(self, exported: Mapping[str, torch.Tensor], prefix: str):
        super().__init__()
        self.w = _Weights()
        for suffix in (
            "layernorm_msa.weight",
            "layernorm_msa.bias",
            "linear_msa2vg.weight",
            "layernorm_pair.weight",
            "layernorm_pair.bias",
            "linear_pair.weight",
            "linear_out_no_bias.weight",
        ):
            self.w.add(suffix, exported[f"{prefix}.{suffix}"])

    def forward(self, msa: torch.Tensor, pair: torch.Tensor, msa_mask: torch.Tensor,
                pair_mask: torch.Tensor) -> torch.Tensor:
        bsz, depth, length, _ = msa.shape
        msa_x = _ln(msa, self.w.get("layernorm_msa.weight"), self.w.get("layernorm_msa.bias"))
        vg = F.linear(msa_x, self.w.get("linear_msa2vg.weight"))
        # Released weights encode value and gate as 2 x 8 heads x 32 channels.
        vg = vg.view(bsz, depth, length, 2, 8, 32)
        value, gate = vg.unbind(3)
        value = value.masked_fill(~msa_mask[..., None, None], 0)

        pair_x = _ln(pair, self.w.get("layernorm_pair.weight"), self.w.get("layernorm_pair.bias"))
        logits = F.linear(pair_x, self.w.get("linear_pair.weight")).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~pair_mask[:, None], -10000)
        attention = torch.softmax(logits, dim=-1)
        out = torch.einsum("bhij,bsjhd->bsihd", attention, value)
        out = out * torch.sigmoid(gate)
        out = out.reshape(bsz, depth, length, -1)
        return F.linear(out, self.w.get("linear_out_no_bias.weight")) * msa_mask[..., None]

    def forward_context_parallel(self, msa: torch.Tensor, pair: torch.Tensor,
                                 msa_mask: torch.Tensor, pair_mask: torch.Tensor, cp) -> torch.Tensor:
        """MSA update for a row-sharded pair representation.

        Returns the corresponding local token rows of the MSA representation.
        """
        bsz, depth, length, _ = msa.shape
        msa_x = _ln(msa, self.w.get("layernorm_msa.weight"), self.w.get("layernorm_msa.bias"))
        vg = F.linear(msa_x, self.w.get("linear_msa2vg.weight")).view(bsz, depth, length, 2, 8, 32)
        value, gate = vg.unbind(3)
        value = value.masked_fill(~msa_mask[..., None, None], 0)
        pair_x = _ln(pair, self.w.get("layernorm_pair.weight"), self.w.get("layernorm_pair.bias"))
        logits = F.linear(pair_x, self.w.get("linear_pair.weight")).permute(2, 0, 1)
        logits = logits.masked_fill(~pair_mask[None], -10000)
        attention = torch.softmax(logits, dim=-1)
        out = torch.einsum("hij,bsjhd->bsihd", attention, value)
        rows = cp.rows(length)
        out = out * torch.sigmoid(gate[:, :, rows])
        out = out.reshape(bsz, depth, len(range(*rows.indices(length))), -1)
        return F.linear(out, self.w.get("linear_out_no_bias.weight")) * msa_mask[:, :, rows, None]


class ExactMSABlock(nn.Module):
    """One of the four released Chai 0.6.1 MSA/pair-update blocks.

    This uses the exported component order: outer-product pair update,
    pair-weighted MSA update, MSA transition, triangular multiplication,
    pair transition, then triangular attention.
    """

    def __init__(self, exported: Mapping[str, torch.Tensor], index: int):
        super().__init__()
        root = "msa_module"
        self.opm = ExactOuterProductMean(exported, f"{root}.outer_product_mean.{index}")
        # The release has four pair-update cycles, but only the first three
        # contain an MSA weighted-average/transition update.
        self.has_msa_update = index < 3
        if self.has_msa_update:
            self.pwa = ExactMSAPairWeightedAveraging(exported, f"{root}.msa_pair_weighted_averaging.{index}")
            self.msa_transition = ExactTransition(exported, f"{root}.msa_transition.{index}")
        self.tri_mul = ExactTriangleMultiplication(exported, f"{root}.triangular_multiplication.{index}")
        self.pair_transition = ExactTransition(exported, f"{root}.pair_transition.{index}")
        self.tri_att = ExactTriangleAttention(exported, f"{root}.triangular_attention.{index}")

    def forward(self, msa: torch.Tensor, pair: torch.Tensor, msa_mask: torch.Tensor,
                pair_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pair = pair + self.opm(msa, msa_mask)
        if self.has_msa_update:
            # Both updates consume the original MSA in the released graph:
            # msa_repr0 = (msa_repr + transition(msa_repr)) + pwa(msa_repr).
            msa_input = msa
            msa = (msa_input + self.msa_transition(msa_input)
                   + self.pwa(msa_input, pair, msa_mask, pair_mask))
        # In Chai's MSA pair path, triangle multiplication and the pair
        # transition are parallel residual branches. Triangle attention then
        # consumes their combined representation.
        pair_input = pair
        pair = (
            pair_input
            + self.tri_mul(pair_input, pair_mask)
            + self.pair_transition(pair_input)
        )
        pair = pair + self.tri_att(pair, pair_mask)
        return msa, pair

    def forward_context_parallel(self, msa: torch.Tensor, pair: torch.Tensor,
                                 msa_mask: torch.Tensor, pair_mask: torch.Tensor, cp) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact block order while keeping the quadratic pair tensor sharded."""
        pair = pair + self.opm.forward_context_parallel(msa, msa_mask, cp)[0]
        if self.has_msa_update:
            msa_input = msa
            local_msa_update = self.pwa.forward_context_parallel(msa_input, pair, msa_mask, pair_mask, cp)
            msa = msa_input + self.msa_transition(msa_input) + gather_rows(local_msa_update, cp, dim=2)
        pair_input = pair
        pair = pair_input + triangle_multiplication(self.tri_mul, pair_input, pair_mask, cp) + self.pair_transition.forward_chunked(pair_input)
        pair = pair + _triangle_attention_start(self.tri_att, pair, pair_mask, cp)
        return msa, pair
