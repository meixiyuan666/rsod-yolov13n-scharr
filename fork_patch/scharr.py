# -*- coding: utf-8 -*-
"""Fixed-kernel Scharr edge prior (zero trainable parameters).

Explicit edge prior for shallow layers: depthwise fixed Scharr kernels
estimate a per-channel edge magnitude map of the incoming feature map; the
magnitude is normalized per sample (divided by its spatial mean) and added
back as a residual, so channel count and trainable parameters are unchanged:

    y = x + alpha * norm(|Gx * x| + |Gy * x|)

Design notes:
- Kernels are registered buffers, never trained.
- Per-sample normalization keeps the term scale-stable between train (batch 8)
  and val (batch 16): each (sample, channel) map is divided by its own mean.
- alpha is fixed at build time from the YAML args (calibrated once on
  training images, then frozen for every run).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ("ScharrEdge",)


class ScharrEdge(nn.Module):
    """Zero-parameter Scharr edge prior, residual on the input feature map.

    Args:
        alpha (float): residual strength of the normalized edge term.
    """

    def __init__(self, alpha=0.2):
        """Build the fixed depthwise Scharr kernels (Gx, Gy)."""
        super().__init__()
        kx = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]])
        ky = kx.t().contiguous()
        # (2, 1, 3, 3): two output "groups" applied depthwise per channel
        self.register_buffer("kernel", torch.stack([kx, ky]).unsqueeze(1))
        self.alpha = float(alpha)

    def forward(self, x):
        """Run the fixed edge extraction and add it back to x."""
        b, c, h, w = x.shape
        flat = x.reshape(b * c, 1, h, w)
        g = F.conv2d(flat, self.kernel.to(x.dtype), padding=1)  # (b*c, 2, h, w)
        mag = g.abs().sum(1)  # |Gx| + |Gy|, (b*c, h, w)
        mag = mag / (mag.mean(dim=(1, 2), keepdim=True) + 1e-6)  # per-map mean-1
        return x + self.alpha * mag.view(b, c, h, w)
