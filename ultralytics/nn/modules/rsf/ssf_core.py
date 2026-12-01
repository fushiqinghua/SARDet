"""SFS-DETR blocks adapted to this Ultralytics multimodal framework.

Algorithm source: the user's latest ``SSFDETR_blocks(2).py`` (byte-identical
to ``SSFDETR_blocks(1).py``; SHA256
407765e73265f1262f9410d89761f477a06eed4f9be15d6ded49bb3634cc2c56).  SSF is the SSFNet
backbone building block, SAF means Semantic-Aligned Fusion, and MFE means
Multi-branch Feature Enhancer.  Their placement is selected by the model YAML.
SAF performs feature weighting; it does not estimate geometric alignment.

This adapter preserves the original named submodules, parameter names, and
computation paths.  It removes unused imports/einops, validates channel
constraints, makes MFE channel splitting exact, and keeps the whole frequency
path in FP32 even when the enclosing model is converted to FP16/BF16.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..conv import Conv

__all__ = ["SSF_block", "SAF", "MFE"]


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _ratio(value, name, allow_one=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real ratio, got {value!r}")
    value = float(value)
    upper_ok = value <= 1.0 if allow_one else value < 1.0
    if not math.isfinite(value) or value <= 0.0 or not upper_ok:
        interval = "(0, 1]" if allow_one else "(0, 1)"
        raise ValueError(f"{name} must be in {interval}, got {value!r}")
    return value


def _spatial_kernels(values):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError("spatial_kernels must contain exactly two positive odd integers")
    kernels = tuple(_positive_int(v, "spatial kernel") for v in values)
    if any(v % 2 == 0 for v in kernels):
        raise ValueError(f"spatial kernels must be odd, got {kernels}")
    return kernels


def _check_feature(x, channels, name):
    if not isinstance(x, torch.Tensor) or x.ndim != 4:
        raise ValueError(f"{name} expects one NCHW tensor")
    if x.shape[1] != channels:
        raise ValueError(f"{name} expects {channels} channels, got {x.shape[1]}")
    if not x.is_floating_point():
        raise TypeError(f"{name} expects a floating-point tensor, got {x.dtype}")


class ConvolutionalGLU(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        _positive_int(in_features, "in_features")
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        if out_features != in_features:
            raise ValueError("ConvolutionalGLU's original residual requires out_features == in_features")
        hidden_features = int(2 * hidden_features / 3)
        _positive_int(hidden_features, "GLU hidden channels")
        self.fc1 = nn.Conv2d(in_features, hidden_features * 2, 1)
        self.dwconv = nn.Sequential(
            nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, bias=True, groups=hidden_features),
            act_layer(),
        )
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x_shortcut = x
        x, v = self.fc1(x).chunk(2, dim=1)
        x = self.dwconv(x) * v
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x_shortcut + x


class SCSU(nn.Module):
    def __init__(self, in_channels, square_kernel_size=3, strip_kernel_size=11):
        super().__init__()
        _positive_int(in_channels, "SCSU in_channels")
        for name, kernel in (("square_kernel_size", square_kernel_size), ("strip_kernel_size", strip_kernel_size)):
            _positive_int(kernel, name)
            if kernel % 2 == 0:
                raise ValueError(f"{name} must be odd to preserve the feature size")
        self.dwconv = nn.ModuleList(
            [
                nn.Conv2d(in_channels, in_channels, square_kernel_size, padding=square_kernel_size // 2, groups=in_channels),
                nn.Conv2d(in_channels, in_channels, (1, strip_kernel_size), padding=(0, strip_kernel_size // 2), groups=in_channels),
                nn.Conv2d(in_channels, in_channels, (strip_kernel_size, 1), padding=(strip_kernel_size // 2, 0), groups=in_channels),
            ]
        )
        self.bn = nn.BatchNorm2d(in_channels)
        self.act = nn.SiLU()
        self.kernel_weight_selector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_channels, in_channels * 3, 1)
        )

    def forward(self, x):
        # Equivalent to: 'bs (g ch) h w -> g bs ch h w', g=3.
        weights = self.kernel_weight_selector(x)
        weights = weights.reshape(x.shape[0], 3, x.shape[1], 1, 1).permute(1, 0, 2, 3, 4)
        weights = F.softmax(weights, dim=0)
        x = torch.stack([conv(x) * weights[i] for i, conv in enumerate(self.dwconv)]).sum(0)
        return self.act(self.bn(x))


class FCSU(nn.Module):
    """Original equal-channel frequency selector with an FP32 compute island.

    ``model.half()`` is used by this framework's validator as well as by explicit
    inference calls.  ``_apply`` therefore preserves this submodule's floating
    parameters, gradients, and BN buffers in FP32 while honoring device moves.
    No parameter dtype is changed during forward.  Checkpoint key names remain
    identical to the source implementation.
    """

    def __init__(self, in_channels, out_channels, groups=4):
        super().__init__()
        _positive_int(in_channels, "FCSU in_channels")
        _positive_int(out_channels, "FCSU out_channels")
        _positive_int(groups, "FCSU groups")
        if in_channels != out_channels:
            raise ValueError("Original FCSU requires in_channels == out_channels; use a separate projection")
        if (2 * in_channels) % groups:
            raise ValueError(f"FCSU groups={groups} must divide 2 * in_channels={2 * in_channels}")
        self.in_channels = in_channels
        self.groups = groups
        self.norm = nn.BatchNorm2d(out_channels * 2)
        self.frequency_position_encoder = nn.Conv2d(
            in_channels * 2, in_channels * 2, 3, padding=1, groups=in_channels * 2, bias=True
        )
        self.frequency_weight_selector = nn.Sequential(
            nn.Conv2d(in_channels * 2, groups, 1), nn.Softmax(dim=1)
        )
        self.frequency_pointwise_convs = nn.Conv2d(
            in_channels * 2, out_channels * 2 * groups, 1, groups=groups, bias=True
        )

    def _apply(self, fn, recurse=True):
        def keep_frequency_fp32(tensor):
            converted = fn(tensor)
            if converted.is_floating_point() and converted.dtype != torch.float32:
                # Recasting fn(tensor).float() would first round existing FP32
                # weights through FP16/BF16. Copy from the original tensor to
                # retain its values, while keeping the requested device/layout.
                if converted.is_meta or tensor.is_meta:
                    return converted.to(dtype=torch.float32)
                restored = torch.empty_like(converted, dtype=torch.float32, memory_format=torch.preserve_format)
                with torch.no_grad():
                    restored.copy_(tensor)
                return restored
            return converted

        return super()._apply(keep_frequency_fp32, recurse=recurse)

    def forward(self, x):
        _check_feature(x, self.in_channels, "FCSU")
        # Assignment-style state loading can bypass _apply. Fail explicitly if
        # a caller replaced parameters/buffers with lower-precision tensors.
        for name, tensor in list(self.named_parameters()) + list(self.named_buffers()):
            if tensor.is_floating_point() and tensor.dtype != torch.float32:
                raise RuntimeError(
                    f"FCSU.{name} must remain FP32. Call model.float() after assignment-style "
                    "checkpoint loading; ordinary AMP and model.half() are supported."
                )
        original_dtype = x.dtype
        batch, channels, height, width = x.shape
        # Disable autocast even when x is already float32: convolutions inside
        # an active autocast context could otherwise downcast the spectrum.
        with torch.autocast(device_type=x.device.type, enabled=False):
            spectrum = torch.fft.rfft2(x.float(), norm="ortho")
            frequency_width = spectrum.shape[-1]
            spectrum = torch.view_as_real(spectrum)
            spectrum = spectrum.permute(0, 1, 4, 2, 3).contiguous()
            spectrum = spectrum.reshape(batch, channels * 2, height, frequency_width)
            spectrum = self.norm(spectrum)
            spectrum = self.frequency_position_encoder(spectrum) + spectrum
            weights = self.frequency_weight_selector(spectrum)
            spectrum = self.frequency_pointwise_convs(spectrum)
            spectrum = spectrum.reshape(batch, self.groups, channels * 2, height, frequency_width)
            spectrum = torch.einsum("ijkml,ijml->ikml", spectrum, weights)
            spectrum = F.gelu(spectrum)
            spectrum = spectrum.reshape(batch, channels, 2, height, frequency_width)
            spectrum = spectrum.permute(0, 1, 3, 4, 2).contiguous()
            spectrum = torch.view_as_complex(spectrum)
            output = torch.fft.irfft2(spectrum, s=(height, width), norm="ortho")
        return output.to(dtype=original_dtype)


class Local_Branch(nn.Module):
    def __init__(self, in_channels=256, kernels=(3, 5)):
        super().__init__()
        _positive_int(in_channels, "Local_Branch in_channels")
        if in_channels % 2:
            raise ValueError("Local_Branch requires an even channel count")
        kernels = _spatial_kernels(kernels)
        self.convs = nn.ModuleList([SCSU(in_channels // 2, ks, ks * 3 + 2) for ks in kernels])
        self.proj = Conv(in_channels, in_channels, k=1)

    def forward(self, x):
        channels = x.shape[1]
        groups = torch.split(x, [channels // 2, channels // 2], dim=1)
        return self.proj(torch.cat([conv(groups[i]) for i, conv in enumerate(self.convs)], dim=1))


class Gloal_Branch(nn.Module):
    # Keep the source spelling and FSK attribute for state-dict compatibility.
    def __init__(self, in_channels, gropus=4):
        super().__init__()
        self.conv_init = nn.Sequential(nn.Conv2d(in_channels, in_channels * 2, 1), nn.GELU())
        self.proj = nn.Sequential(nn.Conv2d(in_channels * 2, in_channels, 1), nn.GELU())
        self.FSK = FCSU(in_channels * 2, in_channels * 2, gropus)

    def forward(self, x):
        x = self.conv_init(x)
        return self.proj(self.FSK(x) + x)


class SFIF(nn.Module):
    def __init__(self, in_channels, spatial_kernels=(3, 5), frequency_groups=4):
        super().__init__()
        self.in_channels = in_channels
        self.conv_init = nn.Conv2d(in_channels, 2 * in_channels, 1)
        self.local_extraction = Local_Branch(in_channels, spatial_kernels)
        self.gloal_extraction = Gloal_Branch(in_channels, frequency_groups)
        self.gelu = nn.GELU()
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * in_channels, in_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 2 * in_channels, 1),
            nn.Sigmoid(),
        )
        self.proj = nn.Conv2d(2 * in_channels, in_channels, 1)

    def forward(self, x):
        local, global_ = torch.split(self.conv_init(x), self.in_channels, dim=1)
        x = torch.cat([self.local_extraction(local), self.gloal_extraction(global_)], dim=1)
        x = self.gelu(x)
        return self.proj(self.ca(x) * x)


class SSF_Module(nn.Module):
    def __init__(self, in_channels, spatial_kernels=(3, 5), frequency_groups=4):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.norm2 = nn.BatchNorm2d(in_channels)
        self.mixer = SFIF(in_channels, spatial_kernels, frequency_groups)
        self.ffn = ConvolutionalGLU(in_channels)
        self.beta = nn.Parameter(1e-2 * torch.ones((1, in_channels, 1, 1)))
        self.gamma = nn.Parameter(1e-2 * torch.ones((1, in_channels, 1, 1)))

    def forward(self, x):
        x = self.mixer(self.norm1(x)) * self.beta + x
        # Preserve the source GLU's internal residual as well as this residual.
        return self.ffn(self.norm2(x)) * self.gamma + x


class SSF_block(nn.Module):
    def __init__(self, c1, c2, spatial_kernels=(3, 5), frequency_groups=4, e=0.5, n=1):
        super().__init__()
        self.in_channels = _positive_int(c1, "SSF_block c1")
        _positive_int(c2, "SSF_block c2")
        _positive_int(n, "SSF_block n")
        _positive_int(frequency_groups, "frequency_groups")
        spatial_kernels = _spatial_kernels(spatial_kernels)
        e = _ratio(e, "SSF_block e")
        self.c = int(c2 * e)
        if self.c < 2 or self.c % 2:
            raise ValueError(f"SSF hidden channels int(c2*e) must be positive and even, got {self.c}")
        if (4 * self.c) % frequency_groups:
            raise ValueError("SSF frequency_groups must divide 4 * hidden_channels")
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(SSF_Module(self.c, spatial_kernels, frequency_groups) for _ in range(n))

    def forward(self, x):
        _check_feature(x, self.in_channels, "SSF_block")
        y = list(self.cv1(x).chunk(2, dim=1))
        y.extend(module(y[-1]) for module in self.m)
        return self.cv2(torch.cat(y, dim=1))

    def forward_split(self, x):
        _check_feature(x, self.in_channels, "SSF_block")
        y = list(self.cv1(x).split((self.c, self.c), dim=1))
        y.extend(module(y[-1]) for module in self.m)
        return self.cv2(torch.cat(y, dim=1))


class Channel_Align(nn.Module):
    def __init__(self, in_channels, ratio=4, flag=True):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.conv1 = nn.Conv2d(in_channels, in_channels // ratio, 1, bias=False)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels // ratio, in_channels, 1, bias=False)
        self.flag = flag
        self.sigmoid = nn.Sigmoid()
        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.xavier_uniform_(self.conv2.weight)

    def forward(self, x):
        avg_out = self.conv2(self.relu(self.conv1(self.avg_pool(x))))
        max_out = self.conv2(self.relu(self.conv1(self.max_pool(x))))
        weights = self.sigmoid(avg_out + max_out)
        return weights * x if self.flag else weights


class SAF(nn.Module):
    """Three-input Semantic-Aligned Fusion, without geometric warping/resizing."""

    def __init__(self, inc, ouc, *, use_projections=True):
        super().__init__()
        if not isinstance(inc, (list, tuple)) or len(inc) != 3:
            raise ValueError("SAF requires exactly three input channel counts")
        self.in_channels = tuple(_positive_int(c, "SAF input channels") for c in inc)
        _positive_int(ouc, "SAF output channels")
        if ouc % 4:
            raise ValueError("SAF output channels must be a positive multiple of four")
        if not use_projections and self.in_channels != (ouc,) * 3:
            raise ValueError("SAF without projections requires all input widths to match the output width")
        self.conv_align1 = Conv(inc[0], ouc, 1) if use_projections else nn.Identity()
        self.conv_align2 = Conv(inc[1], ouc, 1) if use_projections else nn.Identity()
        self.conv_align3 = Conv(inc[2], ouc, 1) if use_projections else nn.Identity()
        self.channel_spatial_align = nn.Sequential(
            Channel_Align(ouc * 3),
            nn.Conv2d(ouc * 3, ouc, 1),
            nn.Conv2d(ouc, ouc, 3, padding=1, groups=ouc // 4),
            Conv(ouc, ouc * 3, 1),
            nn.Sigmoid(),
        )
        self.x1_param = nn.Parameter(torch.ones((1, ouc, 1, 1)) * 0.33)
        self.x2_param = nn.Parameter(torch.ones((1, ouc, 1, 1)) * 0.33)
        self.x3_param = nn.Parameter(torch.ones((1, ouc, 1, 1)) * 0.33)
        self.conv_final = Conv(ouc, ouc, 1) if use_projections else nn.Identity()

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 3:
            raise ValueError("SAF expects [feature_1, feature_2, feature_3]")
        for i, (feature, channels) in enumerate(zip(x, self.in_channels)):
            _check_feature(feature, channels, f"SAF input {i}")
        if any(feature.shape[0] != x[0].shape[0] or feature.shape[-2:] != x[0].shape[-2:] for feature in x[1:]):
            raise ValueError("SAF inputs must share batch size and spatial size; resize explicitly before SAF")
        self._clamp_params()
        x1 = self.conv_align1(x[0])
        x2 = self.conv_align2(x[1])
        x3 = self.conv_align3(x[2])
        weights = self.channel_spatial_align(torch.cat([x1, x2, x3], dim=1))
        w1, w2, w3 = torch.chunk(weights, 3, dim=1)
        return self.conv_final(x1 * w1 * self.x1_param + x2 * w2 * self.x2_param + x3 * w3 * self.x3_param)

    def _clamp_params(self):
        # Preserve the source's projected-parameter training rule: coefficients
        # may be negative and need not sum to one. A functional clamp would have
        # different gradients outside the interval, so it is NOT substituted.
        # no_grad + clamp_ replaces the unsafe .data/sign/abs mutation only.
        with torch.no_grad():
            for parameter in (self.x1_param, self.x2_param, self.x3_param):
                parameter.clamp_(-1.0, 1.0)

    @staticmethod
    def _clamp_abs(data, value):
        # Retained as a source-compatible helper; no .data access is necessary.
        with torch.no_grad():
            data.clamp_(-value, value)


class Spatial_Frequency_Enhence(nn.Module):
    # Keep the source spelling for state-dict and review compatibility.
    def __init__(self, dim):
        super().__init__()
        self.conv_init = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.GELU())
        self.local1 = SCSU(dim)
        self.local2 = SCSU(dim, square_kernel_size=5, strip_kernel_size=17)
        self.details = nn.Conv2d(dim, dim, 1, groups=dim)
        self.global1 = FCSU(dim, dim, 4)
        self.conv = nn.Conv2d(dim, dim, 1)
        self.act = nn.ReLU()
        self.out_proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        out = self.conv_init(x)
        x_global = self.conv(out + self.global1(out))
        out = x + self.local1(out) + self.local2(out) + self.details(out) + x_global
        return self.out_proj(self.act(out))


class MFE(nn.Module):
    def __init__(self, dim, e=0.75):
        super().__init__()
        self.dim = _positive_int(dim, "MFE dim")
        self.e = _ratio(e, "MFE e", allow_one=False)
        self.enhanced_channels = int(dim * self.e)
        self.identity_channels = dim - self.enhanced_channels
        if self.enhanced_channels < 2 or self.enhanced_channels % 2:
            raise ValueError("MFE enhanced channels int(dim*e) must be positive and even for FCSU groups=4")
        if self.identity_channels < 1:
            raise ValueError("MFE requires at least one bypass channel")
        self.cv1 = Conv(dim, dim, 1)
        self.cv2 = Conv(dim, dim, 1)
        self.m = Spatial_Frequency_Enhence(self.enhanced_channels)

    def forward(self, x):
        _check_feature(x, self.dim, "MFE")
        enhanced, identity = torch.split(self.cv1(x), [self.enhanced_channels, self.identity_channels], dim=1)
        return self.cv2(torch.cat((self.m(enhanced), identity), dim=1))
