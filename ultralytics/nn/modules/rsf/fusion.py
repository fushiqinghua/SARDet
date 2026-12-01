"""RGB-reference residual sampling and task-driven reliability fusion.

This is a research implementation for RSF-Det, not the CVPR 2024 OAFA code.
Its quality descriptors are learned-task proxies, not calibrated probabilities.
The default nine-point sampler follows the report's 2N-offset interface. Its
initialization is close to identity; the one-point control is exactly identity
up to floating-point grid interpolation error. Without an external registration
mask, sampling support only describes in-bounds coverage, not camera overlap.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..conv import Conv
from .wavelet import wavelet_energy_descriptor

__all__ = ["RSFAlignFusion", "RSFIRAlign", "sample_ir_with_offsets"]


def _work_dtype(tensor: Tensor) -> torch.dtype:
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def sample_ir_with_offsets(
    ir: Tensor,
    offsets: Tensor,
    point_weights: Tensor,
    valid_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample IR with backward displacements, preserving constant amplitudes.

    ``offsets`` is B,N,2,H,W in feature pixels, with (dx,dy) component order.
    ``point_weights`` is B,N,H,W and must be nonnegative and normalized along N
    (as produced by softmax). Output at (x,y) reads source (x+dx,y+dy).
    The return is (BCHW aligned feature, B1HW sampling support). Computation uses
    FP32 or preserves FP64; the aligned feature restores the input dtype.
    """
    if not isinstance(ir, Tensor) or ir.ndim != 4:
        raise ValueError("ir must be a BCHW tensor")
    b, _, h, w = ir.shape
    if (offsets.ndim != 5 or offsets.shape[0] != b or offsets.shape[2] != 2
            or tuple(offsets.shape[3:]) != (h, w)):
        raise ValueError("offsets must have shape B,N,2,H,W")
    n = offsets.shape[1]
    if n < 1 or tuple(point_weights.shape) != (b, n, h, w):
        raise ValueError("point_weights must have shape B,N,H,W")
    if ir.device != offsets.device or ir.device != point_weights.device:
        raise ValueError("Sampling inputs must share a device")
    mask = RSFAlignFusion._valid_mask(ir, valid_mask)
    return _sample_prepared_ir(ir, offsets, point_weights, mask)


def _sample_prepared_ir(ir: Tensor, offsets: Tensor, point_weights: Tensor, mask: Tensor):
    """Internal path for validated masks, avoiding repeated GPU synchronizations."""
    b, _, h, w = ir.shape
    n = offsets.shape[1]
    dtype = _work_dtype(ir)
    with torch.autocast(device_type=ir.device.type, enabled=False):
        offsets = offsets.to(dtype)
        point_weights = point_weights.to(dtype)
        y, x = torch.meshgrid(torch.arange(h, device=ir.device, dtype=dtype),
                              torch.arange(w, device=ir.device, dtype=dtype), indexing="ij")
        source = torch.where(mask > 0, ir.to(dtype), torch.zeros_like(ir, dtype=dtype)) * mask
        numerator = torch.zeros_like(source)
        support = torch.zeros_like(mask)
        for k in range(n):
            gx = 2.0 * (x + .5 + offsets[:, k, 0]) / w - 1.0
            gy = 2.0 * (y + .5 + offsets[:, k, 1]) / h - 1.0
            grid = torch.stack((gx, gy), dim=-1)
            sampled = F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            valid = F.grid_sample(mask, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            weight = point_weights[:, k:k + 1]
            numerator = numerator + weight * sampled
            support = support + weight * valid
        eps = 1e-12 if dtype == torch.float64 else 1e-6
        support = support.clamp(0, 1)
        aligned = numerator / support.clamp_min(eps)
        aligned = torch.where(support > eps, aligned, torch.zeros_like(aligned))
    return aligned.to(ir.dtype), support


class RSFAlignFusion(nn.Module):
    """Fuse two equally sized feature maps while keeping the RGB grid fixed.

    Args:
        inc: Input channels, in the order [RGB, IR].
        ouc: Output channels after the two separate pointwise projections.
        stride: Feature stride relative to the network input image.
        max_offset_input: Maximum displacement per coordinate in input pixels.
        align: Enable bounded IR residual sampling.
        reliability: Enable learned modality weights and interaction residual.
        wavelet_quality: Supply four separate subband descriptors to the gate.
            False zeros just these descriptors, preserving the gate's capacity.
        num_points: 9 for the main design or 1 for the dense-warp control.

    ``forward([rgb, ir])`` returns one BCHW tensor. ``forward_with_details``
    additionally returns diagnostics and optionally accepts a real IR validity
    mask. No per-forward tensor or graph is stored on the module.
    """

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        stride: int = 8,
        max_offset_input: float = 8.0,
        align: bool = True,
        reliability: bool = True,
        wavelet_quality: bool = True,
        num_points: int = 9,
    ) -> None:
        super().__init__()
        if (not isinstance(inc, (list, tuple)) or len(inc) != 2
                or any(type(c) is not int or c < 1 for c in inc)):
            raise ValueError("inc must contain the positive [RGB, IR] input channel counts")
        if type(ouc) is not int or ouc < 1:
            raise ValueError("ouc must be a positive integer")
        if type(stride) is not int or stride < 1:
            raise ValueError("stride must be a positive integer")
        if not math.isfinite(float(max_offset_input)) or max_offset_input < 0:
            raise ValueError("max_offset_input must be finite and nonnegative")
        if any(type(value) is not bool for value in (align, reliability, wavelet_quality)):
            raise ValueError("align, reliability, and wavelet_quality must be booleans")
        if type(num_points) is not int or num_points not in (1, 9):
            raise ValueError("num_points must be 1 or 9")
        self.inc = tuple(inc)
        self.ouc = ouc
        self.stride = stride
        self.max_offset_input = float(max_offset_input)
        self.align_enabled = align
        self.reliability_enabled = reliability
        self.wavelet_quality = wavelet_quality
        self.num_points = num_points

        # These projections never alter spatial coordinates. Their parameters
        # remain independent because the two modalities have different features.
        self.rgb_proj = Conv(inc[0], ouc, 1)
        self.ir_proj = Conv(inc[1], ouc, 1)
        hidden = max(16, min(64, ouc // 2))
        if align:
            self.offset_body = nn.Sequential(Conv(4 * ouc, hidden, 1), Conv(hidden, hidden, 3))
            self.offset_head = nn.Conv2d(hidden, 2 * num_points, 3, padding=1)
            nn.init.zeros_(self.offset_head.weight)
            nn.init.zeros_(self.offset_head.bias)
            if num_points == 9:
                self.sample_head = nn.Conv2d(hidden, num_points, 1)
                nn.init.zeros_(self.sample_head.weight)
                nn.init.zeros_(self.sample_head.bias)
                with torch.no_grad():
                    self.sample_head.bias[4] = 10.0
                # Fixed symmetric starts break the identical-point symmetry.
                # tanh(atanh(.25))=.25 of the displacement bound in each axis.
                b = math.atanh(.25)
                starts = [(x * b, y * b) for y in (-1, 0, 1) for x in (-1, 0, 1)]
            else:
                self.sample_head = None
                starts = [(0.0, 0.0)]
            self.register_buffer("initial_offset_bias", torch.tensor(starts).reshape(1, num_points, 2, 1, 1))
        else:
            self.offset_body = self.offset_head = self.sample_head = None
            self.register_buffer("initial_offset_bias", None)

        if reliability:
            # Per modality: four subband energy fractions, local contrast,
            # log mean absolute response. Plus cosine, normalized difference,
            # and sampling support: 6+6+2+1=15 channels.
            self.gate_body = Conv(15, hidden, 3)
            self.gate_head = nn.Conv2d(hidden, 2, 1)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.zeros_(self.gate_head.bias)
            self.interaction = nn.Sequential(Conv(4 * ouc, hidden, 1), Conv(hidden, ouc, 3))
            self.interaction_scale = nn.Parameter(torch.tensor(.01))
        else:
            self.gate_body = self.gate_head = self.interaction = None
            self.register_parameter("interaction_scale", None)

    def _validate_inputs(self, x) -> tuple[Tensor, Tensor]:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("RSFAlignFusion expects [RGB_feature, IR_feature]")
        rgb, ir = x
        if any(not isinstance(t, Tensor) or t.ndim != 4 for t in x):
            raise ValueError("Both inputs must be BCHW tensors")
        if rgb.shape[0] != ir.shape[0] or rgb.shape[2:] != ir.shape[2:]:
            raise ValueError("RGB and IR must have identical batch and spatial dimensions")
        if (rgb.shape[1], ir.shape[1]) != self.inc:
            raise ValueError(f"Input channels {(rgb.shape[1], ir.shape[1])} do not match {self.inc}")
        if rgb.device != ir.device or rgb.dtype != ir.dtype:
            raise ValueError("RGB and IR must share device and dtype")
        if min(rgb.shape[0], *rgb.shape[2:]) < 1:
            raise ValueError("Batch and spatial dimensions must be nonempty")
        return rgb, ir

    @staticmethod
    def _valid_mask(ir: Tensor, mask: Tensor | None) -> Tensor:
        b, _, h, w = ir.shape
        dtype = _work_dtype(ir)
        if mask is None:
            return torch.ones((b, 1, h, w), device=ir.device, dtype=dtype)
        if not isinstance(mask, Tensor):
            raise ValueError("ir_valid_mask must be a tensor")
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if (mask.ndim != 4 or mask.shape[0] not in (1, b) or mask.shape[1] != 1
                or tuple(mask.shape[2:]) != (h, w)):
            raise ValueError("ir_valid_mask must have shape [B,1,H,W], [B,H,W], or broadcast batch 1")
        mask = mask.to(device=ir.device, dtype=dtype)
        if not bool(torch.isfinite(mask).all()) or bool(((mask < 0) | (mask > 1)).any()):
            raise ValueError("ir_valid_mask must contain finite values in [0,1]")
        return mask.expand(b, 1, h, w)

    @staticmethod
    def _interaction_input(v: Tensor, t: Tensor, dtype: torch.dtype) -> Tensor:
        """Difference/product cues are established fusion ingredients, not a novelty claim."""
        with torch.autocast(device_type=v.device.type, enabled=False):
            vw, tw = v.to(_work_dtype(v)), t.to(_work_dtype(v))
            eps = 1e-12 if vw.dtype == torch.float64 else 1e-6
            nv = F.normalize(vw, p=2, dim=1, eps=eps)
            nt = F.normalize(tw, p=2, dim=1, eps=eps)
            return torch.cat((vw, tw, (nv - nt).abs(), nv * nt), dim=1).to(dtype)

    def _sample_ir(self, v: Tensor, t: Tensor, mask: Tensor):
        dtype = _work_dtype(v)
        with torch.autocast(device_type=v.device.type, enabled=False):
            mask = mask.to(dtype)
        if not self.align_enabled:
            # Soft validity changes the fusion contribution, not the feature's
            # amplitude. Fully invalid source positions are always cleared.
            aligned = torch.where(mask > 0, t.to(dtype), torch.zeros_like(t, dtype=dtype))
            return aligned.to(t.dtype), mask, None, None

        # Invalid IR cannot influence the offset predictor through spatial
        # convolutions. Partial support is represented once by the mask.
        t_for_offsets = torch.where(mask > 0, t, torch.zeros_like(t))
        body = self.offset_body(self._interaction_input(v, t_for_offsets, v.dtype))
        raw = self.offset_head(body)
        logits = self.sample_head(body) if self.sample_head is not None else None
        b, _, h, w = raw.shape
        with torch.autocast(device_type=v.device.type, enabled=False):
            offsets = (raw.to(dtype).reshape(b, self.num_points, 2, h, w)
                       + self.initial_offset_bias.to(dtype)).tanh()
            offsets = offsets * (self.max_offset_input / self.stride)
            sampling_weights = (logits.to(dtype).softmax(dim=1) if logits is not None
                                else torch.ones((b, 1, h, w), dtype=dtype, device=v.device))
        aligned, support = _sample_prepared_ir(t, offsets, sampling_weights, mask)
        return aligned, support, offsets, sampling_weights

    def _quality(self, x: Tensor) -> Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.to(_work_dtype(x))
            eps = 1e-12 if x.dtype == torch.float64 else 1e-6
            if self.wavelet_quality:
                bands = wavelet_energy_descriptor(x)
            else:
                bands = torch.zeros((x.shape[0], 4, *x.shape[2:]), device=x.device, dtype=x.dtype)
            local_mean = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
            response = x.abs().mean(dim=1, keepdim=True)
            contrast = (x - local_mean).abs().mean(dim=1, keepdim=True)
            contrast = contrast / (contrast + response + eps)
            return torch.cat((bands, contrast, response.log1p()), dim=1)

    def _forward_impl(self, x, ir_valid_mask: Tensor | None = None):
        rgb, ir = self._validate_inputs(x)
        mask = self._valid_mask(ir, ir_valid_mask)
        # Remove invalid raw values before the IR pointwise Conv/BN, so they
        # cannot affect valid features through normalization statistics either.
        ir_clean = torch.where(mask > 0, ir, torch.zeros_like(ir)) if ir_valid_mask is not None else ir
        v, t = self.rgb_proj(rgb), self.ir_proj(ir_clean)
        aligned, support, offsets, sampling_weights = self._sample_ir(v, t, mask)
        dtype = _work_dtype(v)
        qv = qt = consistency = None
        if self.reliability_enabled:
            qv, qt = self._quality(v), self._quality(aligned)
            with torch.autocast(device_type=v.device.type, enabled=False):
                eps = 1e-12 if dtype == torch.float64 else 1e-6
                nv = F.normalize(v.to(dtype), p=2, dim=1, eps=eps)
                nt = F.normalize(aligned.to(dtype), p=2, dim=1, eps=eps)
                consistency = torch.cat(((nv * nt).sum(dim=1, keepdim=True),
                                         (nv - nt).abs().mean(dim=1, keepdim=True)), dim=1)
                descriptors = torch.cat((qv, qt, consistency, support), dim=1).to(v.dtype)
            logits = self.gate_head(self.gate_body(descriptors))
            with torch.autocast(device_type=v.device.type, enabled=False):
                raw_weights = logits.to(dtype).softmax(dim=1)
            phi = self.interaction(self._interaction_input(v, aligned, v.dtype))
        else:
            raw_weights = torch.full((v.shape[0], 2, *v.shape[2:]), .5, dtype=dtype, device=v.device)
            phi = None

        with torch.autocast(device_type=v.device.type, enabled=False):
            eps = 1e-12 if dtype == torch.float64 else 1e-6
            ir_weight = raw_weights[:, 1:2] * support
            denominator = raw_weights[:, :1] + ir_weight
            ir_weight = ir_weight / denominator.clamp_min(eps)
            rgb_weight = 1.0 - ir_weight
            fused = rgb_weight * v.to(dtype) + ir_weight * aligned.to(dtype)
            if phi is not None:
                # The same effective IR weight guards every cross-modal path.
                fused = fused + self.interaction_scale.to(dtype) * ir_weight * phi.to(dtype)
            weights = torch.cat((rgb_weight, ir_weight), dim=1)
        details = {
            "rgb_projected": v, "ir_projected": t, "ir_aligned": aligned,
            "support": support, "weights": weights, "offsets": offsets,
            "point_weights": sampling_weights, "quality_rgb": qv,
            "quality_ir": qt, "consistency": consistency,
        }
        return fused.to(v.dtype), details

    def forward(self, x) -> Tensor:
        return self._forward_impl(x)[0]

    def forward_with_details(self, x, ir_valid_mask: Tensor | None = None):
        """Return output plus live diagnostics; the caller chooses detach/logging.

        ``ir_valid_mask`` describes validity on the incoming IR feature grid.
        The standard two-input model YAML does not provide a registration mask;
        applications that possess one must route/downsample it consistently.
        """
        return self._forward_impl(x, ir_valid_mask)


class RSFIRAlign(RSFAlignFusion):
    """Return only resampled IR features for use with an unchanged fusion operator."""

    def __init__(self, inc: Sequence[int], stride: int, max_offset_input: float = 8.0, num_points: int = 9):
        if len(inc) != 2 or inc[0] != inc[1]:
            raise ValueError("RSFIRAlign requires equal RGB and IR channel counts")
        super().__init__(inc, inc[1], stride, max_offset_input, align=True,
                         reliability=False, wavelet_quality=False, num_points=num_points)
        # The inputs share a channel width. Estimate offsets and resample
        # directly on these features without adding modality projections.
        del self.rgb_proj, self.ir_proj

    def _forward_impl(self, x, ir_valid_mask: Tensor | None = None):
        rgb, ir = self._validate_inputs(x)
        mask = self._valid_mask(ir, ir_valid_mask)
        aligned, support, offsets, weights = self._sample_ir(rgb, ir, mask)
        return aligned, {"support": support, "offsets": offsets, "point_weights": weights}
