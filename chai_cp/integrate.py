"""Hooks into Chai without editing its installed package.

Chai 0.6.1 obtains exported components through the module-global
``chai_lab.chai1.load_exported`` function.  We temporarily replace that loader so
only ``trunk.pt`` resolves to the eager context-parallel component; feature
embedding, diffusion, and confidence still use Chai's stock exports.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


@contextmanager
def chai_trunk_replaced(component):
    import chai_lab.chai1 as chai1

    orig = chai1.load_exported

    def patched(comp_key, device):
        if comp_key == "trunk.pt":
            return component
        return orig(comp_key, device)

    chai1.load_exported = patched
    try:
        yield
    finally:
        chai1.load_exported = orig


class ParityRecorder:
    """
    Wraps the STOCK TorchScript trunk: on every recycle it runs stock and eager on
    identical inputs, logs the difference, and returns the STOCK result so the
    recycle chain stays on the reference trajectory.
    """

    def __init__(self, stock, eager, log=print):
        self.stock, self.eager, self.log = stock, eager, log
        self.jit_module = stock.jit_module
        self.records = []

    @torch.no_grad()
    def forward(self, crop_size, **kw):
        s_ref, z_ref = self.stock.forward(crop_size=crop_size, **kw)
        kw_cpu = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in kw.items() if k != "move_to_device"}
        s_eag, z_eag = self.eager.forward(crop_size=crop_size, **kw_cpu)
        s_ref, z_ref = s_ref.float().cpu(), z_ref.float().cpu()
        mask = kw["token_single_mask"][0].bool().cpu()
        pm = mask[:, None] & mask[None, :]
        rec = {
            "single_max_abs": (s_ref[0][mask] - s_eag[0][mask]).abs().max().item(),
            "single_rel": ((s_ref[0][mask] - s_eag[0][mask]).norm() / s_ref[0][mask].norm()).item(),
            "pair_max_abs": (z_ref[0][pm] - z_eag[0][pm]).abs().max().item(),
            "pair_rel": ((z_ref[0][pm] - z_eag[0][pm]).norm() / z_ref[0][pm].norm()).item(),
        }
        self.records.append(rec)
        self.log(f"[parity] recycle {len(self.records)}: " + ", ".join(f"{k}={v:.3e}" for k, v in rec.items()))
        return s_ref, z_ref


@contextmanager
def chai_trunk_parity(eager_component, log=print):
    import chai_lab.chai1 as chai1

    orig = chai1.load_exported
    holder = {}

    def patched(comp_key, device):
        component = orig(comp_key, device)
        if comp_key == "trunk.pt":
            holder.setdefault("rec", ParityRecorder(component, eager_component, log))
            holder["rec"].stock = component
            return holder["rec"]
        return component

    chai1.load_exported = patched
    try:
        yield holder
    finally:
        chai1.load_exported = orig
