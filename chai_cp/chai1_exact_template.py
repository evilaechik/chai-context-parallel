"""Reference for Chai-1's template Pairformer path.

This covers the two parameterized template Pairformer blocks.  Template feature
construction and aggregation remain outside this module because they belong to
the root trunk input pipeline; keeping the pair stack isolated lets us compare
it directly before attempting distributed execution.
"""
from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn

from .chai1_exact_pairformer import (
    ExactTransition,
    ExactTriangleAttention,
    ExactTriangleMultiplication,
)
from .exact_sharded import triangle_multiplication, _triangle_attention_start


class ExactTemplatePairformerBlock(nn.Module):
    """One parameterized Chai template Pairformer block (pair path only)."""

    def __init__(self, exported: Mapping[str, torch.Tensor], index: int):
        super().__init__()
        prefix = f"template_embedder.pairformer.blocks.{index}"
        self.tri_mul = ExactTriangleMultiplication(exported, f"{prefix}.triangle_multiplication")
        self.tri_att = ExactTriangleAttention(exported, f"{prefix}.triangle_attention")
        self.transition = ExactTransition(exported, f"{prefix}.transition_pair")

    def forward(self, pair: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        # In the released Chai graph all three branches read the same input.
        # The residual is added only after those updates are computed.
        return (pair + self.tri_mul(pair, pair_mask)
                + self.tri_att(pair, pair_mask) + self.transition(pair))


class ExactTemplatePairformer(nn.Module):
    """Serial two-block template pair stack in the released Chai 0.6.1 trunk."""

    def __init__(self, exported: Mapping[str, torch.Tensor]):
        super().__init__()
        self.blocks = nn.ModuleList(
            [ExactTemplatePairformerBlock(exported, index) for index in range(2)]
        )

    def forward(self, pair: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            pair = block(pair, pair_mask)
        return pair

    def forward_context_parallel(self, pair: torch.Tensor, pair_mask: torch.Tensor, cp) -> torch.Tensor:
        """Row-sharded template Pairformer stack.

        ``pair`` is [local_rows, N, C].  Each block evaluates its three
        parallel residual branches from that same row-sharded input.
        """
        for block in self.blocks:
            pair = (pair + triangle_multiplication(block.tri_mul, pair, pair_mask, cp)
                    + _triangle_attention_start(block.tri_att, pair, pair_mask, cp)
                    + block.transition.forward_chunked(pair))
        return pair
