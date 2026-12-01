"""Modality-specific SSF blocks and differentiable Haar subband selection.

RGBSSFBlock keeps the user's spatial/FFT SSF implementation. IRWaveletSSFBlock
retains its CSP, SCSU, parallel interaction, channel weighting, GLU, and layer
scale structure, replacing the FFT branch with local wavelet selection.

The Haar basis follows the conventional orthonormal [1, 1]/sqrt(2),
[1, -1]/sqrt(2) filters. No code or pretrained weights from WTConv, WaveTD,
or other external implementations are copied here. Learnable gains do not
represent target probabilities, and no subband is assumed to contain only
targets or only noise. Complete four-band DWT/IDWT reconstruction is invertible;
learned modulation is intentionally not an information-preserving operation.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..conv import Conv
from .ssf_core import (
    ConvolutionalGLU,
    Local_Branch,
    MFE,
    SSF_block,
    _positive_int,
    _ratio,
    _spatial_kernels,
)

__all__ = [
    "haar_dwt2d", "haar_idwt2d", "wavelet_energy_descriptor",
    "WaveletSubbandSelector", "RGBSSFBlock", "IRWaveletSSFBlock",
    "SpatialSSFBlock", "RSFMFE",
]


def _feature(x: torch.Tensor, name: str) -> None:
    if not isinstance(x, torch.Tensor) or x.ndim != 4:
        raise ValueError(f"{name} requires a BCHW tensor")
    if not x.is_floating_point() or min(x.shape) < 1:
        raise ValueError(f"{name} requires a nonempty floating-point tensor")


def _transform_dtype(x: torch.Tensor):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def haar_dwt2d(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """Return four signed Haar subbands and the original spatial shape.

    Output shape: B,C,4,ceil(H/2),ceil(W/2), ordered LL,LH,HL,HH.
    LH is low-pass over height and high-pass over width; HL is the reverse.
    Odd dimensions are padded at the bottom/right by replicating the boundary.
    Arithmetic uses FP32, or FP64 when the input is FP64. Returned coefficients
    keep this computation dtype, including under an outer autocast context.
    """
    _feature(x, "haar_dwt2d")
    height, width = x.shape[-2:]
    with torch.autocast(device_type=x.device.type, enabled=False):
        work = x.to(dtype=_transform_dtype(x))
        if height % 2 or width % 2:
            work = F.pad(work, (0, width % 2, 0, height % 2), mode="replicate")
        a, b = work[..., 0::2, 0::2], work[..., 0::2, 1::2]
        c, d = work[..., 1::2, 0::2], work[..., 1::2, 1::2]
        bands = torch.stack(((a + b + c + d) * .5,
                             (a - b + c - d) * .5,
                             (a + b - c - d) * .5,
                             (a - b - c + d) * .5), dim=2)
    return bands, (height, width)


def haar_idwt2d(bands: torch.Tensor, original_hw: tuple[int, int] | None = None) -> torch.Tensor:
    """Reconstruct BCHW features from the signed LL,LH,HL,HH subbands.

    original_hw, when supplied, removes only the matching bottom/right odd-size
    padding. The returned dtype is FP32 or FP64, as for haar_dwt2d.
    """
    if (not isinstance(bands, torch.Tensor) or bands.ndim != 5
            or bands.shape[2] != 4 or not bands.is_floating_point()
            or min(bands.shape) < 1):
        raise ValueError("haar_idwt2d requires nonempty floating B,C,4,H,W subbands")
    batch, channels, _, half_h, half_w = bands.shape
    height, width = 2 * half_h, 2 * half_w
    if original_hw is not None:
        if not isinstance(original_hw, (tuple, list)) or len(original_hw) != 2:
            raise ValueError("original_hw must be (height, width)")
        height, width = original_hw
        if height not in (2 * half_h - 1, 2 * half_h) or width not in (2 * half_w - 1, 2 * half_w):
            raise ValueError("original_hw does not match these Haar subband dimensions")
    with torch.autocast(device_type=bands.device.type, enabled=False):
        ll, lh, hl, hh = bands.to(dtype=_transform_dtype(bands)).unbind(dim=2)
        a, b = (ll + lh + hl + hh) * .5, (ll - lh + hl - hh) * .5
        c, d = (ll + lh - hl - hh) * .5, (ll - lh - hl + hh) * .5
        phases = torch.stack((a, b, c, d), dim=-1)
        full = phases.reshape(batch, channels, half_h, half_w, 2, 2)
        full = full.permute(0, 1, 2, 4, 3, 5).reshape(batch, channels, 2 * half_h, 2 * half_w)
        return full[..., :height, :width]


def wavelet_energy_descriptor(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Return nonnegative local feature-energy composition, shaped B,4,H,W.

    The four values describe LL/LH/HL/HH energy fractions averaged over input
    channels. They are not confidence scores. All-zero blocks yield all zeros.
    Fractions for blocks above eps sum to one before/after interpolation.
    Interpolation first restores the padded even grid, then crops it so an odd
    input does not change the two-pixel analysis-cell phase.
    """
    if not isinstance(eps, (float, int)) or isinstance(eps, bool) or eps <= 0:
        raise ValueError("eps must be positive")
    bands, (height, width) = haar_dwt2d(x)
    with torch.autocast(device_type=x.device.type, enabled=False):
        energy = bands.square().mean(dim=1)
        fractions = energy / energy.sum(dim=1, keepdim=True).clamp_min(eps)
        full = F.interpolate(fractions, size=(2 * bands.shape[-2], 2 * bands.shape[-1]),
                             mode="bilinear", align_corners=False)
        return full[..., :height, :width]


class WaveletSubbandSelector(nn.Module):
    """Learn signed-coefficient modulation from local four-band context.

    Gains are 2*sigmoid(logits), independently in (0,2) for every channel,
    subband, and analysis location. All four bands can be retained, attenuated,
    or enhanced; they do not compete through a softmax. The zero-initialized
    final gate gives gain=1 and therefore identity reconstruction initially.
    The final gate learns on the first step; preceding gate layers start to
    receive gradients after its weights move away from zero.

    DWT, gain application and IDWT use FP32/FP64. The small learned gate follows
    the ordinary parameter dtype/autocast policy, including explicit half().
    The module output is cast back to the input dtype. No forward dtype or
    parameter mutation occurs, and no graph-bearing diagnostics are cached.
    """

    def __init__(self, in_channels: int, reduction: int = 4):
        super().__init__()
        self.in_channels = _positive_int(in_channels, "in_channels")
        _positive_int(reduction, "reduction")
        hidden = max(4, in_channels // reduction)
        self.context = nn.Sequential(
            nn.Conv2d(4 * in_channels, 4 * in_channels, 3, padding=1,
                      groups=4 * in_channels, bias=True),
            nn.Conv2d(4 * in_channels, hidden, 1, bias=True),
            nn.GELU(),
        )
        self.gain_head = nn.Conv2d(hidden, 4 * in_channels, 1, bias=True)
        nn.init.zeros_(self.gain_head.weight)
        nn.init.zeros_(self.gain_head.bias)

    def forward_with_gains(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _feature(x, "WaveletSubbandSelector")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.shape[1]}")
        bands, original_hw = haar_dwt2d(x)
        # Signed coefficients are always preserved in the reconstruction path.
        # The gate observes signed LL and magnitudes of the three detail bands.
        context = torch.cat((bands[:, :, 0], bands[:, :, 1].abs(),
                             bands[:, :, 2].abs(), bands[:, :, 3].abs()), dim=1)
        context = context.to(dtype=self.context[0].weight.dtype)
        logits = self.gain_head(self.context(context))
        with torch.autocast(device_type=x.device.type, enabled=False):
            gains = 2 * torch.sigmoid(logits.to(dtype=bands.dtype))
            gains = gains.reshape(x.shape[0], 4, self.in_channels, *bands.shape[-2:]).permute(0, 2, 1, 3, 4)
            selected = haar_idwt2d(bands * gains, original_hw)
        return selected.to(dtype=x.dtype), gains

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_gains(x)[0]


class _WaveletBranch(nn.Module):
    def __init__(self, channels: int, reduction: int):
        super().__init__()
        self.conv_init = nn.Sequential(nn.Conv2d(channels, 2 * channels, 1), nn.GELU())
        self.selector = WaveletSubbandSelector(2 * channels, reduction)
        self.proj = nn.Sequential(nn.Conv2d(2 * channels, channels, 1), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # selector already reconstructs the full feature. Adding another copy
        # here would produce 2*x when all gains initialize to one.
        return self.proj(self.selector(self.conv_init(x)))


class _SpatialWaveletInteraction(nn.Module):
    """SSF's parallel interaction, with a selected wavelet reconstruction arm."""

    def __init__(self, channels: int, spatial_kernels, reduction: int):
        super().__init__()
        self.in_channels = channels
        self.conv_init = nn.Conv2d(channels, 2 * channels, 1)
        self.local_extraction = Local_Branch(channels, spatial_kernels)
        self.wavelet_extraction = _WaveletBranch(channels, reduction)
        self.gelu = nn.GELU()
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * channels, channels, 1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, 2 * channels, 1), nn.Sigmoid(),
        )
        self.proj = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local, wavelet = self.conv_init(x).split(self.in_channels, dim=1)
        x = self.gelu(torch.cat((self.local_extraction(local), self.wavelet_extraction(wavelet)), dim=1))
        return self.proj(self.ca(x) * x)


class _SelectiveModule(nn.Module):
    """Preserve SSF's two pre-normalized residuals and convolutional GLU."""

    def __init__(self, channels: int, mixer: nn.Module):
        super().__init__()
        self.norm1, self.norm2 = nn.BatchNorm2d(channels), nn.BatchNorm2d(channels)
        self.mixer = mixer
        self.ffn = ConvolutionalGLU(channels)
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 1e-2))
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.beta * self.mixer(self.norm1(x))
        return x + self.gamma * self.ffn(self.norm2(x))


class _SelectiveCSPBlock(nn.Module):
    def __init__(self, c1, c2, spatial_kernels, reduction, e, n, use_wavelet):
        super().__init__()
        _positive_int(c1, "c1")
        _positive_int(c2, "c2")
        _positive_int(n, "n")
        _positive_int(reduction, "reduction")
        kernels = _spatial_kernels(spatial_kernels)
        self.c = int(c2 * _ratio(e, "e"))
        if self.c < 2 or self.c % 2:
            raise ValueError("SSF hidden channels int(c2*e) must be positive and even for the two spatial arms")
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            _SelectiveModule(self.c, _SpatialWaveletInteraction(self.c, kernels, reduction)
                             if use_wavelet else Local_Branch(self.c, kernels))
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(module(y[-1]) for module in self.m)
        return self.cv2(torch.cat(y, dim=1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).split((self.c, self.c), dim=1))
        y.extend(module(y[-1]) for module in self.m)
        return self.cv2(torch.cat(y, dim=1))


class RGBSSFBlock(SSF_block):
    """Original spatial/FFT SSF block with the existing FP32 FFT adapter."""

    def __init__(self, c1, c2, spatial_kernels=(3, 5), frequency_groups=4, e=.5, n=1):
        super().__init__(c1, c2, spatial_kernels, frequency_groups, e, n)


class IRWaveletSSFBlock(_SelectiveCSPBlock):
    """Infrared spatial/wavelet selection block; same external CSP signature."""

    def __init__(self, c1, c2, spatial_kernels=(3, 5), reduction=4, e=.5, n=1):
        super().__init__(c1, c2, spatial_kernels, reduction, e, n, use_wavelet=True)


class SpatialSSFBlock(_SelectiveCSPBlock):
    """Spatial-only SCSU/GLU block for shallow detail extraction.

    reduction is a validated reserved constructor slot so the framework can
    parse both new CSP blocks uniformly. There is no wavelet gate in this block.
    """

    def __init__(self, c1, c2, spatial_kernels=(3, 5), reduction=4, e=.5, n=1):
        super().__init__(c1, c2, spatial_kernels, reduction, e, n, use_wavelet=False)


class RSFMFE(MFE):
    """Namespaced original MFE for the fixed common neck in scheme two."""

    def __init__(self, dim, e=.75):
        super().__init__(dim, e)
