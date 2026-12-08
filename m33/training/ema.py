"""Exponential Moving Average (EMA) wrapper with warmup ramp-up."""

import copy

import torch


class ModelEMA:
    def __init__(self, model, decay=0.98):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(v.device, v.dtype), alpha=1.0 - d)
            else:
                v.copy_(msd[k])
