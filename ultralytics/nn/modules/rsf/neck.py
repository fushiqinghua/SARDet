"""Shallow detail injection for the top-down feature pyramid."""

import torch
from torch import nn

from ..conv import Conv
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
