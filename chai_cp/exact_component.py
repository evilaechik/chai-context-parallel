"""Chai loader adapter for the real-weight reconstruction (experimental)."""
import torch
from .chai1_exact_trunk import ExactChaiTrunk


class ExactTrunkComponent:
    # This adapter is serial. It must not be described as context parallel.
    def __init__(self, state, device, devices=None, cp=None):
        self.device = torch.device(device)
        self.devices = devices
        self.cp = cp
        self.model = ExactChaiTrunk(state).to(self.device, dtype=torch.bfloat16).eval()
        if devices:
            self.model.distribute(devices)
        self.jit_module = self

    def to(self, device):
        self.device = torch.device(device)
        if self.devices and self.device.type == 'cuda':
            self.device = torch.device(self.devices[0])
            self.model.distribute(self.devices)
        else:
            self.model.to(self.device)
        return self

    @torch.inference_mode()
    def forward(self, crop_size, *, return_on_cpu=True, move_to_device=None, **kw):
        names = (
            'token_single_trunk_initial_repr', 'token_pair_trunk_initial_repr',
            'token_single_trunk_repr', 'token_pair_trunk_repr',
            'msa_input_feats', 'msa_mask', 'template_input_feats',
            'template_input_masks', 'token_single_mask', 'token_pair_mask',
        )
        args = [kw[name].to(self.device) for name in names]
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            result = self.model.forward_context_parallel(*args, self.cp) if self.cp and self.cp.P > 1 else self.model(*args)
        return tuple(x.cpu() if return_on_cpu else x for x in result)
