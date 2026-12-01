"""Shallow detail injection for the top-down feature pyramid."""

import torch
from torch import nn

from ..conv import Conv
from .fusion import RSFIRAlign
from .ssf_core import SAF


class SAFDetailFusion(nn.Module):
    """Fuse pyramid features with an optional narrower SAF and output projection."""

    def __init__(self, inc, ouc, saf_channels=None):
        super().__init__()
        top_channels, lateral_channels, *detail_channels = inc
        projected_channels = detail_channels[0]
        self.detail_proj = Conv(sum(detail_channels), projected_channels, k=3, s=2)
        saf_channels = ouc if saf_channels is None else saf_channels
        saf = SAF([top_channels, lateral_channels, projected_channels], saf_channels)
        self.saf = saf if saf_channels == ouc else nn.Sequential(saf, Conv(saf_channels, ouc, k=1))

    def forward(self, features):
        top_down, lateral, *detail_features = features
        shallow = detail_features[0] if len(detail_features) == 1 else torch.cat(detail_features, dim=1)
        detail = self.detail_proj(shallow)
        return self.saf([top_down, lateral, detail])


class SAFP2Fusion(SAFDetailFusion):
    """P3 FPN fusion with RGB P2 and optional IR P2 detail."""


class SAFP2FusionDirect(nn.Module):
    """Fuse equal-width P3 inputs with RGB and IR P2 projected in one downsampling step."""

    def __init__(self, inc):
        super().__init__()
        top_channels, lateral_channels, rgb_p2_channels, ir_p2_channels = inc
        if top_channels != lateral_channels:
            raise ValueError("SAFP2FusionDirect requires matching top-down and lateral channel counts")
        self.detail_proj = Conv(rgb_p2_channels + ir_p2_channels, top_channels, k=3, s=2)
        self.saf = SAF((top_channels,) * 3, top_channels, use_projections=False)

    def forward(self, features):
        top_down, lateral, rgb_p2, ir_p2 = features
        detail = self.detail_proj(torch.cat((rgb_p2, ir_p2), dim=1))
        return self.saf((top_down, lateral, detail))


class SAFP2FusionDirectAligned(SAFP2FusionDirect):
    """Align IR to RGB on the P2 grid before projecting the joint detail to P3."""

    def __init__(self, inc, stride, max_offset_input, num_points):
        super().__init__(inc)
        self.p2_align = RSFIRAlign(inc[2:], stride, max_offset_input, num_points)

    def forward(self, features):
        top_down, lateral, rgb_p2, ir_p2 = features
        aligned_ir_p2 = self.p2_align((rgb_p2, ir_p2))
        return super().forward((top_down, lateral, rgb_p2, aligned_ir_p2))
