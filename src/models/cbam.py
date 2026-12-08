from __future__ import annotations

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.shared = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )
        nn.init.normal_(self.shared[0].weight, 0, 0.01)
        nn.init.zeros_(self.shared[0].bias)
        nn.init.normal_(self.shared[2].weight, 0, 0.001)
        nn.init.constant_(self.shared[2].bias, 4.0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.shared(torch.mean(x, dim=(2, 3), keepdim=True))
        mx = self.shared(torch.amax(x, dim=(2, 3), keepdim=True))
        return self.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=True)
        nn.init.normal_(self.conv.weight, 0, 0.001)
        nn.init.constant_(self.conv.bias, 4.0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx = torch.amax(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels=None, reduction=16, kernel_size=7):
        super().__init__()
        self.channels = channels
        self.reduction = reduction
        self.kernel_size = kernel_size
        self.channel = None
        self.spatial = None
        if channels:
            self._build(channels)

    def _build(self, channels):
        self.channel = ChannelAttention(channels, self.reduction)
        self.spatial = SpatialAttention(self.kernel_size)
        self.channels = channels

    def forward(self, x):
        if self.channel is None:
            self._build(x.shape[1])
            self.channel.to(x.device)
            self.spatial.to(x.device)
        return x * self.channel(x) * self.spatial(x)


class CBAMWrapper(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.cbam = CBAM()

    def forward(self, x, *args, **kwargs):
        out = self.module(x, *args, **kwargs)
        if isinstance(out, torch.Tensor):
            return self.cbam(out)
        if isinstance(out, (list, tuple)):
            items = [self.cbam(o) if isinstance(o, torch.Tensor) else o for o in out]
            return type(out)(items)
        return out

    def __getattr__(self, name):
        modules = self.__dict__.get("_modules")
        if modules:
            if name in modules:
                return modules[name]
            if "module" in modules:
                return getattr(modules["module"], name)
        raise AttributeError(name)

    def fuse(self):
        if hasattr(self.module, "fuse"):
            self.module.fuse()
        return self
