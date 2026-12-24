"""Self-contained CSP JPEG denoiser + MangaLineExtraction_PyTorch (res_skip) models.

Zero external repo dependencies — only requires torch and numpy.
"""

from __future__ import annotations

import hashlib
import math
import threading
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_DENOISER_WEIGHTS = WEIGHTS_DIR / "csp_jpeg_weights.npz"
DEFAULT_LINE_WEIGHTS = WEIGHTS_DIR / "erika.pth"
EXPECTED_DENOISER_SHA256 = "b37f7683295ad605115c4b63366cdca3cf1bf1f14b0f0d46a6b64f753f89771e"


# ---------------------------------------------------------------------------
# 1. CSP JPEG Denoiser (10,143 frozen FP32 params, halo=4)
# ---------------------------------------------------------------------------


class CSPJpegDenoiser(nn.Module):
    halo = 4

    def __init__(self, tile_size: int = 256, strength: float = 1.0):
        super().__init__()
        if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size < 0:
            raise ValueError("tile_size must be a nonnegative integer")
        if (
            isinstance(strength, bool)
            or not isinstance(strength, (int, float))
            or not math.isfinite(strength)
            or not 0 <= strength <= 1
        ):
            raise ValueError("strength must be finite and in [0, 1]")
        self.tile_size = tile_size
        self.strength = float(strength)
        self.conv1 = nn.Conv2d(3, 30, 3, padding=1, padding_mode="replicate")
        self.conv2 = nn.Conv2d(30, 20, 1)
        self.conv3 = nn.Conv2d(20, 20, 3, padding=1, padding_mode="replicate")
        self.conv4 = nn.Conv2d(20, 20, 3, padding=1, padding_mode="replicate")
        self.conv5 = nn.Conv2d(20, 30, 1)
        self.conv6 = nn.Conv2d(30, 3, 3, padding=1, padding_mode="replicate")
        self.float()
        self.lock = threading.Lock()

    @property
    def device(self) -> torch.device:
        return self.conv1.weight.device

    def predict(self, pixels: torch.Tensor) -> torch.Tensor:
        normalized = ((pixels + 1.0) * 127.5 - 128.0) / 256.0
        value = normalized
        for layer in (self.conv1, self.conv2, self.conv3, self.conv4, self.conv5):
            value = F.relu(layer(value), inplace=True)
        restored = ((normalized + self.conv6(value)) * 256.0 + 128.0).clamp(0.0, 255.0)
        return restored / 127.5 - 1.0

    @torch.inference_mode()
    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        single = pixels.ndim == 3
        if single:
            pixels = pixels[None]
        if pixels.ndim != 4 or pixels.shape[1] != 3:
            raise ValueError("JPEG denoising requires CHW or NCHW RGB pixels in [-1, 1]")
        with self.lock, torch.autocast(device_type=self.device.type, enabled=False):
            pixels = pixels.to(device=self.device, dtype=torch.float32)
            if self.strength == 0.0:
                return pixels[0] if single else pixels
            height, width = pixels.shape[-2:]
            padded = F.pad(pixels, (self.halo,) * 4, mode="replicate")
            if self.tile_size == 0 or (height <= self.tile_size and width <= self.tile_size):
                restored = self.predict(padded)[
                    :, :, self.halo : self.halo + height, self.halo : self.halo + width
                ]
            else:
                restored = torch.empty_like(pixels)
                for top in range(0, height, self.tile_size):
                    for left in range(0, width, self.tile_size):
                        h = min(self.tile_size, height - top)
                        w = min(self.tile_size, width - left)
                        tile = padded[
                            :, :, top : top + h + 2 * self.halo, left : left + w + 2 * self.halo
                        ]
                        value = self.predict(tile)
                        restored[:, :, top : top + h, left : left + w] = value[
                            :, :, self.halo : self.halo + h, self.halo : self.halo + w
                        ]
            restored = pixels.lerp(restored, self.strength)
            return restored[0] if single else restored


def load_jpeg_denoiser(
    weights_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cuda",
    tile_size: int = 256,
    strength: float = 1.0,
    expected_sha256: Optional[str] = EXPECTED_DENOISER_SHA256,
) -> CSPJpegDenoiser:
    path = Path(weights_path) if weights_path is not None else DEFAULT_DENOISER_WEIGHTS
    if not path.is_file():
        raise FileNotFoundError(f"CSP JPEG denoiser weights not found: {path}")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError(f"Checksum mismatch for {path}: got {digest}, expected {expected_sha256}")
    model = CSPJpegDenoiser(tile_size=tile_size, strength=strength)
    with np.load(path, allow_pickle=False) as archive:
        expected = model.state_dict()
        if set(archive.files) != set(expected):
            raise ValueError("Tensor names in NPZ differ from CSPJpegDenoiser")
        state = {}
        for name, param in expected.items():
            val = archive[name]
            if val.dtype != np.float32 or val.shape != tuple(param.shape) or not np.isfinite(val).all():
                raise ValueError(f"Invalid tensor in NPZ: {name}")
            state[name] = torch.from_numpy(val.copy())
        model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval().to(torch.device(device))


# ---------------------------------------------------------------------------
# 2. MangaLineExtraction_PyTorch (res_skip U-Net + Conv-BN folding + Hann stitching)
# ---------------------------------------------------------------------------


class _bn_relu_conv(nn.Module):
    def __init__(self, in_filters, nb_filters, fw, fh, subsample=1):
        super().__init__()
        self.model = nn.Sequential(
            nn.BatchNorm2d(in_filters, eps=1e-3),
            nn.LeakyReLU(0.2),
            nn.Conv2d(
                in_filters,
                nb_filters,
                (fw, fh),
                stride=subsample,
                padding=(fw // 2, fh // 2),
                padding_mode="zeros",
            ),
        )

    def forward(self, x):
        return self.model(x)


class _u_bn_relu_conv(nn.Module):
    def __init__(self, in_filters, nb_filters, fw, fh, subsample=1):
        super().__init__()
        self.model = nn.Sequential(
            nn.BatchNorm2d(in_filters, eps=1e-3),
            nn.LeakyReLU(0.2),
            nn.Conv2d(in_filters, nb_filters, (fw, fh), stride=subsample, padding=(fw // 2, fh // 2)),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )

    def forward(self, x):
        return self.model(x)


class _shortcut(nn.Module):
    def __init__(self, in_filters, nb_filters, subsample=1):
        super().__init__()
        self.process = False
        self.model = None
        if in_filters != nb_filters or subsample != 1:
            self.process = True
            self.model = nn.Sequential(nn.Conv2d(in_filters, nb_filters, (1, 1), stride=subsample))

    def forward(self, x, y):
        return (self.model(x) + y) if self.process else (x + y)


class _u_shortcut(nn.Module):
    def __init__(self, in_filters, nb_filters, subsample):
        super().__init__()
        self.process = False
        self.model = None
        if in_filters != nb_filters:
            self.process = True
            self.model = nn.Sequential(
                nn.Conv2d(in_filters, nb_filters, (1, 1), stride=subsample, padding_mode="zeros"),
                nn.Upsample(scale_factor=2, mode="nearest"),
            )

    def forward(self, x, y):
        return (self.model(x) + y) if self.process else (x + y)


class basic_block(nn.Module):
    def __init__(self, in_filters, nb_filters, init_subsample=1):
        super().__init__()
        self.conv1 = _bn_relu_conv(in_filters, nb_filters, 3, 3, subsample=init_subsample)
        self.residual = _bn_relu_conv(nb_filters, nb_filters, 3, 3)
        self.shortcut = _shortcut(in_filters, nb_filters, subsample=init_subsample)

    def forward(self, x):
        return self.shortcut(x, self.residual(self.conv1(x)))


class _u_basic_block(nn.Module):
    def __init__(self, in_filters, nb_filters, init_subsample=1):
        super().__init__()
        self.conv1 = _u_bn_relu_conv(in_filters, nb_filters, 3, 3, subsample=init_subsample)
        self.residual = _bn_relu_conv(nb_filters, nb_filters, 3, 3)
        self.shortcut = _u_shortcut(in_filters, nb_filters, subsample=init_subsample)

    def forward(self, x):
        return self.shortcut(x, self.residual(self.conv1(x)))


class _residual_block(nn.Module):
    def __init__(self, in_filters, nb_filters, repetitions, is_first_layer=False):
        super().__init__()
        layers = []
        for i in range(repetitions):
            init_subsample = 2 if (i == repetitions - 1 and not is_first_layer) else 1
            in_ch = in_filters if i == 0 else nb_filters
            layers.append(basic_block(in_filters=in_ch, nb_filters=nb_filters, init_subsample=init_subsample))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class _upsampling_residual_block(nn.Module):
    def __init__(self, in_filters, nb_filters, repetitions):
        super().__init__()
        layers = []
        for i in range(repetitions):
            if i == 0:
                layers.append(_u_basic_block(in_filters=in_filters, nb_filters=nb_filters))
            else:
                layers.append(basic_block(in_filters=nb_filters, nb_filters=nb_filters))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class res_skip(nn.Module):
    def __init__(self):
        super().__init__()
        self.block0 = _residual_block(1, 24, 2, is_first_layer=True)
        self.block1 = _residual_block(24, 48, 3)
        self.block2 = _residual_block(48, 96, 5)
        self.block3 = _residual_block(96, 192, 7)
        self.block4 = _residual_block(192, 384, 12)

        self.block5 = _upsampling_residual_block(384, 192, 7)
        self.res1 = _shortcut(192, 192)
        self.block6 = _upsampling_residual_block(192, 96, 5)
        self.res2 = _shortcut(96, 96)
        self.block7 = _upsampling_residual_block(96, 48, 3)
        self.res3 = _shortcut(48, 48)
        self.block8 = _upsampling_residual_block(48, 24, 2)
        self.res4 = _shortcut(24, 24)

        self.block9 = _residual_block(24, 16, 2, is_first_layer=True)
        self.conv15 = _bn_relu_conv(16, 1, 1, 1, subsample=1)

    def forward(self, x):
        x0 = self.block0(x)
        x1 = self.block1(x0)
        x2 = self.block2(x1)
        x3 = self.block3(x2)
        x4 = self.block4(x3)

        res1 = self.res1(x3, self.block5(x4))
        res2 = self.res2(x2, self.block6(res1))
        res3 = self.res3(x1, self.block7(res2))
        res4 = self.res4(x0, self.block8(res3))

        return self.conv15(self.block9(res4))


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    w = conv.weight
    bias = torch.zeros(conv.out_channels, device=w.device) if conv.bias is None else conv.bias
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(w.device)
    fused.weight.data.copy_(w * scale.view(-1, 1, 1, 1))
    fused.bias.data.copy_((bias - bn.running_mean) * scale + bn.bias)
    return fused


def fold_batchnorm(model: nn.Module) -> int:
    fused_count = 0
    for module in model.modules():
        if isinstance(module, (basic_block, _u_basic_block)):
            conv = module.conv1.model[2]
            bn = module.residual.model[0]
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                module.conv1.model[2] = _fuse_conv_bn(conv, bn)
                module.residual.model[0] = nn.Identity()
                fused_count += 1
    return fused_count


def get_hann_window_2d(size: int, device: torch.device) -> torch.Tensor:
    w_1d = np.hanning(size).astype(np.float32)
    w_2d = np.maximum(np.outer(w_1d, w_1d), 1e-5)
    return torch.from_numpy(w_2d).to(device)


def auto_white_black_levels(
    arr_u8: np.ndarray,
    white_margin: float = 4.0,
    min_white: float = 210.0,
    max_black: float = 40.0,
    black_pct: float = 1.0,
) -> np.ndarray:
    hist = np.bincount(arr_u8.ravel(), minlength=256)
    bg_peak = 200 + int(np.argmax(hist[200:]))
    white_pt = max(min_white, float(bg_peak) - white_margin)
    black_pt = min(float(np.percentile(arr_u8, black_pct)), max_black)
    denom = max(white_pt - black_pt, 1.0)
    return np.clip((arr_u8.astype(np.float32) - black_pt) / denom * 255.0, 0.0, 255.0).round().astype(np.uint8)


class MangaLineExtractor:
    """Wrapper around res_skip (erika.pth) supporting direct or Hann-window stitched inference."""

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "cuda",
        patch_size: int = 512,
        stride: int = 384,
        batch_size: int = 8,
        use_amp: bool = True,
        fold_bn: bool = True,
        auto_levels: bool = True,
    ):
        if patch_size % 16 != 0 or stride % 16 != 0:
            raise ValueError("patch_size and stride must be divisible by 16")
        path = Path(weights_path) if weights_path is not None else DEFAULT_LINE_WEIGHTS
        if not path.is_file():
            raise FileNotFoundError(f"Line extraction weights not found: {path}")

        self.device = torch.device(device)
        self.patch_size = patch_size
        self.stride = stride
        self.batch_size = batch_size
        self.use_amp = use_amp and self.device.type == "cuda"
        self.auto_levels = auto_levels

        model = res_skip()
        state = torch.load(str(path), map_location=self.device, weights_only=True)
        model.load_state_dict(state)
        model.to(self.device).eval().requires_grad_(False)
        if fold_bn:
            fold_batchnorm(model)
        self.model = model
        self.w_2d = get_hann_window_2d(patch_size, self.device)

    @torch.inference_mode()
    def extract(self, gray_f32_0_255: torch.Tensor) -> np.ndarray:
        """Extract lineart from a (H, W) float32 tensor in [0, 255] on self.device.

        If H <= patch_size and W <= patch_size and both are divisible by 16, runs in
        a single forward pass. Otherwise tiles with overlapping patches and blends via
        a 2D Hann window normalized to 1.
        """
        H, W = gray_f32_0_255.shape
        P, S = self.patch_size, self.stride

        if H <= P and W <= P:
            H_pad = int(math.ceil(H / 16)) * 16
            W_pad = int(math.ceil(W / 16)) * 16
            if H_pad == H and W_pad == W:
                inp = gray_f32_0_255[None, None]
            else:
                inp = torch.full((1, 1, H_pad, W_pad), 255.0, dtype=torch.float32, device=self.device)
                inp[0, 0, :H, :W] = gray_f32_0_255
            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self.model(inp)
            else:
                out = self.model(inp)
            raw = out[0, 0, :H, :W].float().clamp_(0.0, 255.0).round_().to(torch.uint8).cpu().numpy()
        else:
            N_x = int(math.ceil((W - P) / S)) + 1 if W > P else 1
            N_y = int(math.ceil((H - P) / S)) + 1 if H > P else 1
            H_pad = (N_y - 1) * S + P
            W_pad = (N_x - 1) * S + P
            padded = torch.full((H_pad, W_pad), 255.0, dtype=torch.float32, device=self.device)
            padded[:H, :W] = gray_f32_0_255
            result_accum = torch.zeros((H_pad, W_pad), dtype=torch.float32, device=self.device)
            weight_accum = torch.zeros((H_pad, W_pad), dtype=torch.float32, device=self.device)
            coords = [(y * S, x * S) for y in range(N_y) for x in range(N_x)]
            for i in range(0, len(coords), self.batch_size):
                bc = coords[i : i + self.batch_size]
                patches = torch.stack([padded[y : y + P, x : x + P] for y, x in bc], dim=0).unsqueeze(1)
                if self.use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        outs = self.model(patches)
                else:
                    outs = self.model(patches)
                outs = outs.float()[:, 0]
                for idx, (y, x) in enumerate(bc):
                    result_accum[y : y + P, x : x + P] += outs[idx] * self.w_2d
                    weight_accum[y : y + P, x : x + P] += self.w_2d
            raw = (result_accum / weight_accum)[:H, :W].clamp_(0.0, 255.0).round_().to(torch.uint8).cpu().numpy()

        return auto_white_black_levels(raw) if self.auto_levels else raw
