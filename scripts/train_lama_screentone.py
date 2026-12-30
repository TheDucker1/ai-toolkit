"""LaMa-tiny (Pixel-Space FFC-ResNet) Screentone Extension & Fill Trainer.

3-channel input: [image_in, mask_neg, mask_pos]
  - image_in : grayscale manga crop in [0, 1] (with either blank white hole OR
               bare drafted lineart directly inside mask_neg!)
  - mask_neg : binary mask of region to fill in
  - mask_pos : optional donor screentone mask (all-zeros 50% of training steps so
               normal 1-mask usage works without drawing mask_pos!)

Training data mixes:
  - 60% on-the-fly synthetic stream (CSP + general analytic sheared lattices +
    multi-layer moire + Bayer dithering + scan blur/JPEG + distractors)
  - 40% auto-mined real manga stream (mined once from mangads_flat via DINOv3
    L3+L6 -> PCA(12D) -> DPGMM -> KM+GMM -> close/erode -> FFT SNR + draft_p,
    paired with real Erika lineart for drafted-line mode).

Usage:
  1. Mine real manga screentone cache (one-time, fast):
     python scripts/train_lama_screentone.py --mine-real 500
  2. Preview dataloader samples (verify what enters training):
     python scripts/train_lama_screentone.py --preview-data 8
  3. Train locally on RTX 5060 (8 GB VRAM):
     python scripts/train_lama_screentone.py --steps 30000 --batch-size 4 --grad-accum 2
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. Two-Path Architecture:
#    Path 1 (Tone): Strict 1x Phase-Preserving Polar-FFT FFC-ResNet -> Unit Hypersphere
#    Path 2 (Intensity + Ink): Lightweight Multi-Scale U-Net (1x -> 1/4x -> 1/16x -> 1x)
#    Merger / Decoder: FiLM-gated halftone fusion of (F_tone_unit, F_int) -> pixel
# ---------------------------------------------------------------------------
class PolarSpectralTransform(nn.Module):
    """Phase-preserving complex/polar FFT block (zero SiLU(real)/SiLU(imag) phase warping).
    Uses a local 3x3 FFT-neighborhood gate on magnitude |Z| so non-integer frequency clusters
    (e.g. 51.2 spread across bins 50,51,52) are preserved together instead of snapped to 51.0."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = out_ch // 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.GroupNorm(8, mid),
            nn.SiLU(inplace=True),
        )
        # Magnitude gate takes [mag_rel, log1p(mag_norm), |fy|*2, fx*2] -> (2*mid + 2) channels
        self.gate = nn.Sequential(
            nn.Conv2d(mid * 2 + 2, mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        # Local 3-layer FFT-bin neighborhood CNN (3x3 d=1 -> 3x3 d=1 -> 3x3 d=2 = 9x9 RF in FFT space; zero-init for warm-start!)
        self.gate_nb = nn.ModuleList([
            nn.Conv2d(mid * 2 + 2, mid, 3, padding=0),
            nn.Conv2d(mid, mid, 3, padding=0),
            nn.Conv2d(mid, mid, 3, padding=0, dilation=2),
        ])
        nn.init.zeros_(self.gate_nb[-1].weight)
        nn.init.zeros_(self.gate_nb[-1].bias)
        self.gate_act = nn.SiLU(inplace=True)

        self.tau = nn.Parameter(torch.full((1, mid, 1, 1), 0.25))
        self.sharp = nn.Parameter(torch.full((1, mid, 1, 1), 8.0))

        # True complex 1x1 linear mixing (100% phase-equivariant), initialized near identity
        self.wr = nn.Conv2d(mid, mid, 1, bias=False)
        self.wi = nn.Conv2d(mid, mid, 1, bias=False)
        nn.init.eye_(self.wr.weight.view(mid, mid))
        nn.init.zeros_(self.wi.weight)

        self.conv2 = nn.Conv2d(mid, out_ch, 1, bias=False)

    @staticmethod
    def _pad_fft(t: torch.Tensor, p: int = 1) -> torch.Tensor:
        # Circular pad along H (wrap-around across Nyquist), reflect pad along W (rfft half-plane)
        t = F.pad(t, (p, p, 0, 0), mode="reflect")
        t = F.pad(t, (0, 0, p, p), mode="circular")
        return t

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.conv1(x)
        dtype_in = x1.dtype
        x_f = x1.float()
        B, C, H, W = x_f.shape

        z = torch.fft.rfft2(x_f, norm="ortho")
        zr, zi = z.real, z.imag
        mag = torch.sqrt(zr * zr + zi * zi + 1e-8)
        mag_rel = mag / (mag.amax(dim=(2, 3), keepdim=True) + 1e-5)
        mag_norm = torch.log1p(mag / (mag.mean(dim=(2, 3), keepdim=True) + 1e-5))

        fy = torch.fft.fftfreq(H, device=x.device, dtype=torch.float32).abs() * 2.0
        fx = torch.fft.rfftfreq(W, device=x.device, dtype=torch.float32) * 2.0
        pe = torch.stack(torch.meshgrid(fy, fx, indexing="ij"), dim=0).unsqueeze(0).expand(B, -1, -1, -1)

        g_in = torch.cat([mag_rel, mag_norm, pe], dim=1).to(dtype_in)
        # 9x9 effective FFT neighborhood via 3 circular-padded 3x3 convs (d=1, 1, 2) on magnitude
        gn = self.gate_act(self.gate_nb[0](self._pad_fft(g_in, 1)))
        gn = self.gate_act(self.gate_nb[1](self._pad_fft(gn, 1)))
        gn = self.gate_nb[2](self._pad_fft(gn, 2))
        g_logits = (self.gate(g_in) + gn).float() + self.sharp.float() * (mag_rel - self.tau.float())
        g = torch.sigmoid(g_logits)

        # Multiply complex z by real gain g -> exact phase preservation (arg(z_out) == arg(z))
        gr, gi = (zr * g).to(dtype_in), (zi * g).to(dtype_in)
        or_ = (self.wr(gr) - self.wi(gi)).float()
        oi_ = (self.wr(gi) + self.wi(gr)).float()

        out = torch.fft.irfft2(torch.complex(or_, oi_), s=(H, W), norm="ortho").to(dtype_in)
        return self.conv2(x1 + out)


class FFCBlock(nn.Module):
    """Split dilated-local-conv + phase-preserving global Polar-FFT spectral block."""

    def __init__(self, ch: int, ratio_g: float = 0.5, dilation: int = 1):
        super().__init__()
        cg = int(ch * ratio_g)
        cl = ch - cg
        self.cl, self.cg = cl, cg
        self.l2l = nn.Conv2d(cl, cl, 3, padding=dilation, dilation=dilation, padding_mode="reflect", bias=False)
        self.l2g = nn.Conv2d(cl, cg, 3, padding=1, padding_mode="reflect", bias=False)
        self.g2l = nn.Conv2d(cg, cl, 3, padding=1, padding_mode="reflect", bias=False)
        self.g2g = PolarSpectralTransform(cg, cg)
        self.norm_l = nn.GroupNorm(8, cl)
        self.norm_g = nn.GroupNorm(8, cg)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xl, xg = x[:, : self.cl], x[:, self.cl :]
        out_l = self.act(self.norm_l(self.l2l(xl) + self.g2l(xg)))
        out_g = self.act(self.norm_g(self.l2g(xl) + self.g2g(xg)))
        return torch.cat([out_l, out_g], dim=1)


class FFCResBlock(nn.Module):
    def __init__(self, ch: int, cond_dim: int = 128, dilation: int = 1):
        super().__init__()
        self.b1 = FFCBlock(ch, ratio_g=0.5, dilation=dilation)
        self.b2 = FFCBlock(ch, ratio_g=0.5, dilation=1)
        self.film = nn.Linear(cond_dim, ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None, has_pos: torch.Tensor | None = None) -> torch.Tensor:
        h = self.b1(x)
        if cond is not None and has_pos is not None:
            gb = self.film(cond).unsqueeze(-1).unsqueeze(-1)
            gamma, beta = gb.chunk(2, dim=1)
            gate = has_pos.view(-1, 1, 1, 1).to(h.dtype)
            h = h * (1.0 + gate * gamma) + gate * beta
        return x + self.b2(h)


class MaskedStatsEncoder(nn.Module):
    """Pools [mean, std] over mask_pos onto a unit hypersphere for FiLM conditioning."""

    def __init__(self, feat_ch: int, cond_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_ch * 2, cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, feat: torch.Tensor, mask_pos_small: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = mask_pos_small.float()
        f = feat.float()
        area = m.sum(dim=(2, 3))
        has_pos = (area.squeeze(1) > 1.0).float()
        denom = area.clamp_min(1.0)
        mu = (f * m).sum(dim=(2, 3)) / denom
        var = (((f - mu.unsqueeze(-1).unsqueeze(-1)) ** 2) * m).sum(dim=(2, 3)) / denom
        sd = var.clamp_min(1e-6).sqrt()
        stats = torch.cat([mu, sd], dim=1).to(feat.dtype)
        emb = F.normalize(self.mlp(stats).float(), dim=-1).to(feat.dtype)
        return emb, has_pos


class SimpleResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, padding_mode="reflect", bias=False),
            nn.GroupNorm(8, ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, padding_mode="reflect", bias=False),
            nn.GroupNorm(8, ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class IntensityUNet(nn.Module):
    """Lightweight multi-scale U-Net (1x -> 1/4x -> 1/16x -> 1/4x -> 1x) for smooth
    intensity/gradient inpainting + 1x drafted ink line preservation."""

    def __init__(self, in_ch: int = 3, out_ch: int = 32):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1, padding_mode="reflect", bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            SimpleResBlock(32),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 48, 3, padding=1, padding_mode="reflect", bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            SimpleResBlock(48),
        )
        self.bot = nn.Sequential(
            nn.Conv2d(48, 64, 3, padding=1, padding_mode="reflect", bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            SimpleResBlock(64),
            SimpleResBlock(64),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(64 + 48, 48, 3, padding=1, padding_mode="reflect", bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            SimpleResBlock(48),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(48 + 32, out_ch, 3, padding=1, padding_mode="reflect", bias=False),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
            SimpleResBlock(out_ch),
        )
        self.aux_head = nn.Conv2d(out_ch, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s1 = self.enc1(x)
        h2 = F.interpolate(s1, size=(max(4, s1.shape[2] // 4), max(4, s1.shape[3] // 4)), mode="area")
        s2 = self.enc2(h2)
        h3 = F.interpolate(s2, size=(max(2, s2.shape[2] // 4), max(2, s2.shape[3] // 4)), mode="area")
        b = self.bot(h3)
        u2 = F.interpolate(b, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, s2], dim=1))
        u1 = F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        f_int = self.dec1(torch.cat([u1, s1], dim=1))
        pred_int = torch.sigmoid(self.aux_head(f_int))
        return f_int, pred_int


class LaMaTinyScreentoneNet(nn.Module):
    """Two-Path Factorized Screentone Network:
      - Path 1 (Tone): Strict 1x Phase-Preserving Polar-FFT FFC-ResNet -> Unit Hypersphere (S^{C-1})
      - Path 2 (Intensity + Ink): Multi-scale IntensityUNet (1x -> 1/4x -> 1/16x -> 1x)
      - Merger / Decoder: FiLM-gated halftone fusion of (F_tone_unit, F_int) -> pixel
    """

    def __init__(self, in_ch: int = 3, base: int = 64, int_ch: int = 32, dilations: tuple[int, ...] = (1, 2, 4, 1, 2, 4), cond_dim: int = 128):
        super().__init__()
        # Path 1: Tone / Carrier path takes raw [img_in, mask_neg, mask_pos]
        self.tone_stem = nn.Sequential(
            nn.Conv2d(in_ch, base, 5, padding=2, padding_mode="reflect", bias=False),
            nn.GroupNorm(8, base),
            nn.SiLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1, padding_mode="reflect", bias=False),
            nn.GroupNorm(8, base),
            nn.SiLU(inplace=True),
        )
        self.pos_enc = MaskedStatsEncoder(base, cond_dim=cond_dim)
        self.ffc = nn.ModuleList([FFCResBlock(base, cond_dim=cond_dim, dilation=d) for d in dilations])

        # Path 2: Intensity + Drafted Ink U-Net
        self.int_unet = IntensityUNet(in_ch=in_ch, out_ch=int_ch)

        # Halftone Merger / Decoder: F_int modulates hypersphere F_tone via FiLM
        self.tone_mod = nn.Conv2d(int_ch, base * 2, 1)
        self.decoder = nn.Sequential(
            nn.Conv2d(base + int_ch, base, 3, padding=1, padding_mode="reflect", bias=False),
            nn.GroupNorm(8, base),
            nn.SiLU(inplace=True),
            SimpleResBlock(base),
            SimpleResBlock(base),
            nn.Conv2d(base, 1, 3, padding=1, padding_mode="reflect"),
        )

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        # Path 1: 1x Phase-Preserving Polar-FFT Tone Stream -> Unit Hypersphere S^{base-1}
        h_tone = self.tone_stem(x)
        cond, has_pos = self.pos_enc(h_tone, x[:, 2:3])
        for blk in self.ffc:
            h_tone = blk(h_tone, cond=cond, has_pos=has_pos)
        f_tone = F.normalize(h_tone.float(), dim=1, eps=1e-4).to(h_tone.dtype)

        # Path 2: Multi-scale Intensity + Drafted Ink U-Net
        f_int, pred_int = self.int_unet(x)

        # Halftone Merger / Decoder
        gamma, beta = self.tone_mod(f_int).chunk(2, dim=1)
        h_mod = f_tone * (1.0 + gamma) + beta
        pred = torch.sigmoid(self.decoder(torch.cat([h_mod, f_int], dim=1)))

        if return_aux:
            return pred, pred_int
        return pred


# ---------------------------------------------------------------------------
# 2. Synthetic Screentone Generator (CSP + Analytic + Moire + Bayer)
# ---------------------------------------------------------------------------
def _make_bayer(n: int) -> np.ndarray:
    if n == 2:
        return np.array([[0, 2], [3, 1]], dtype=np.float32) / 4.0
    sub = _make_bayer(n // 2) * (n // 2) ** 2
    return np.block([[4 * sub, 4 * sub + 2], [4 * sub + 3, 4 * sub + 1]]) / float(n * n)


BAYER_4 = _make_bayer(4)
BAYER_8 = _make_bayer(8)
BAYER_16 = _make_bayer(16)


class SyntheticScreentoneField:
    """Generates infinite diverse periodic screentone fields (CSP + beyond-CSP)."""

    def __init__(self, csp_path: str | Path | None = None):
        self.csp_renderer = None
        self.ToneSettings = None
        self.csp_composite = None
        if csp_path and Path(csp_path).exists():
            if str(csp_path) not in sys.path:
                sys.path.insert(0, str(csp_path))
            from screentone import ToneRenderer, ToneSettings, composite
            self.csp_renderer = ToneRenderer()
            self.ToneSettings = ToneSettings
            self.csp_composite = composite

    def _density_field(self, h: int, w: int, rng: random.Random) -> np.ndarray:
        mode = rng.choices(["linear", "radial", "uniform", "wave"], weights=[0.40, 0.20, 0.25, 0.15])[0]
        if mode == "uniform":
            return np.full((h, w), rng.uniform(35.0, 230.0), dtype=np.float32)
        if mode == "linear":
            lo, hi = rng.uniform(25.0, 120.0), rng.uniform(165.0, 248.0)
            if rng.random() < 0.5:
                lo, hi = hi, lo
            th = rng.uniform(0, 2 * math.pi)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            proj = (xx / w - 0.5) * math.cos(th) + (yy / h - 0.5) * math.sin(th)
            proj = (proj - proj.min()) / max(proj.max() - proj.min(), 1e-5)
            return np.clip(lo + (hi - lo) * (proj ** rng.choice([0.7, 1.0, 1.0, 1.4])), 10.0, 250.0)
        if mode == "radial":
            cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            r /= max(r.max(), 1e-5)
            lo, hi = rng.uniform(30.0, 110.0), rng.uniform(175.0, 248.0)
            if rng.random() < 0.5:
                lo, hi = hi, lo
            return np.clip(lo + (hi - lo) * r, 10.0, 250.0)
        # Smooth low-freq wave shading
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        f1, f2 = rng.uniform(0.5, 2.0) * math.pi / w, rng.uniform(0.5, 2.0) * math.pi / h
        w_val = 0.5 + 0.5 * np.sin(xx * f1 + rng.uniform(0, 6.28)) * np.cos(yy * f2 + rng.uniform(0, 6.28))
        lo, hi = rng.uniform(40.0, 120.0), rng.uniform(170.0, 245.0)
        return np.clip(lo + (hi - lo) * w_val, 10.0, 250.0)

    def _render_analytic(self, dens_f32: np.ndarray, rng: random.Random) -> np.ndarray:
        """General non-CSP periodic halftone (arbitrary sheared lattice + dot/ellipse/line/diamond)."""
        h, w = dens_f32.shape
        # Render at 2x and INTER_AREA downsample for realistic anti-aliased dots
        sc = 2
        hh, ww = h * sc, w * sc
        d_hi = cv2.resize(dens_f32, (ww, hh), interpolation=cv2.INTER_LINEAR) / 255.0
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)

        px = rng.uniform(1.7, 11.0) * sc
        py = px * rng.uniform(0.85, 1.18)  # allows slight aspect/ellipse shear!
        th = math.radians(rng.uniform(0.0, 180.0))
        shear = rng.uniform(-0.15, 0.15) if rng.random() < 0.35 else 0.0
        ox, oy = rng.uniform(0, px), rng.uniform(0, py)

        u = ((xx * math.cos(th) + yy * math.sin(th) + ox) / px) % 1.0 - 0.5
        v = (((-xx * math.sin(th) + yy * math.cos(th)) + shear * xx + oy) / py) % 1.0 - 0.5

        shape = rng.choice(["circle", "diamond", "square", "line", "sin_dot", "cross"])
        if shape == "circle":
            spot = np.sqrt(u * u + v * v) * math.sqrt(2.0)
        elif shape == "diamond":
            spot = np.abs(u) + np.abs(v)
        elif shape == "square":
            spot = np.maximum(np.abs(u), np.abs(v)) * 2.0
        elif shape == "line":
            spot = np.abs(u) * 2.0
        elif shape == "cross":
            spot = np.minimum(np.abs(u), np.abs(v)) * 2.0
        else:
            spot = 0.5 * (1.0 - np.cos(2 * math.pi * u) * np.cos(2 * math.pi * v))

        # Threshold spot against density (darker density -> larger black dot)
        out_hi = np.where(spot > (1.0 - d_hi), 255.0, 0.0).astype(np.float32)
        return cv2.resize(out_hi, (w, h), interpolation=cv2.INTER_AREA)

    def _render_csp(self, dens_f32: np.ndarray, rng: random.Random) -> np.ndarray:
        h, w = dens_f32.shape
        d_u8 = np.clip(dens_f32, 0, 255).round().astype(np.uint8)
        pitch = rng.uniform(1.7, 11.5)
        ang = rng.choice([45, 45, 45, 0, 15, 30, 60, 75, rng.randint(0, 89)])
        pat = rng.choice([1, 1, 1, 2, 3, 4, 5, 6, 7])
        off = (rng.uniform(0, 16), rng.uniform(0, 16))
        if pitch >= 4.0 or pat == 7:
            s = self.ToneSettings(pattern=pat, density_mode="image", frequency=60.0, dpi=max(60.0, 60.0 * pitch), angle=ang, offset=off, zoom=1.0, style=1, encoding="gray", binary_output=False)
            try:
                planes = self.csp_renderer.render(s, (h, w), color=d_u8)
            except ValueError:
                s = self.ToneSettings(pattern=1, density_mode="image", frequency=60.0, dpi=max(60.0, 60.0 * pitch), angle=ang, offset=off, zoom=1.0, style=1, encoding="gray", binary_output=False)
                planes = self.csp_renderer.render(s, (h, w), color=d_u8)
            return self.csp_composite(planes, backdrop=255, mode="normal", opacity=256)[:, :, 0].astype(np.float32)

        # Continuous sub-4px render via 10px base pitch + area downsample
        sc = 10.0 / pitch
        hh, ww = max(16, int(round(h * sc))), max(16, int(round(w * sc)))
        d_hi = cv2.resize(d_u8, (ww, hh), interpolation=cv2.INTER_LINEAR)
        s = self.ToneSettings(pattern=pat, density_mode="image", frequency=60.0, dpi=600.0, angle=ang, offset=(off[0] * sc, off[1] * sc), zoom=1.0, style=1, encoding="gray", binary_output=False)
        try:
            planes = self.csp_renderer.render(s, (hh, ww), color=d_hi)
        except ValueError:
            s = self.ToneSettings(pattern=1, density_mode="image", frequency=60.0, dpi=600.0, angle=ang, offset=(off[0] * sc, off[1] * sc), zoom=1.0, style=1, encoding="gray", binary_output=False)
            planes = self.csp_renderer.render(s, (hh, ww), color=d_hi)
        hi = self.csp_composite(planes, backdrop=255, mode="normal", opacity=256)[:, :, 0].astype(np.float32)
        return cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA)

    def _render_bayer(self, dens_f32: np.ndarray, rng: random.Random) -> np.ndarray:
        h, w = dens_f32.shape
        mat = rng.choice([BAYER_4, BAYER_8, BAYER_16])
        n = mat.shape[0]
        ox, oy = rng.randint(0, n - 1), rng.randint(0, n - 1)
        tiled = np.tile(np.roll(np.roll(mat, oy, 0), ox, 1), (h // n + 2, w // n + 2))[:h, :w]
        return np.where((dens_f32 / 255.0) > tiled, 255.0, 0.0).astype(np.float32)

    def sample_field(self, h: int, w: int, rng: random.Random) -> np.ndarray:
        dens = self._density_field(h, w, rng)
        r = rng.random()
        if r < 0.45 and self.csp_renderer is not None:
            img = self._render_csp(dens, rng)
        elif r < 0.75:
            img = self._render_analytic(dens, rng)
        elif r < 0.90:
            # Multi-layer moire: multiply two independent periodic fields
            t1 = self._render_csp(self._density_field(h, w, rng), rng) if (self.csp_renderer and rng.random() < 0.5) else self._render_analytic(self._density_field(h, w, rng), rng)
            t2 = self._render_analytic(self._density_field(h, w, rng), rng)
            img = (t1 * t2) / 255.0
        else:
            img = self._render_bayer(dens, rng)

        # Optional random rotation + zoom/scale warp (creates realistic non-integer rotated/scaled tones!)
        if rng.random() < 0.35:
            pad = int(h * 1.45)
            # Re-render on padded canvas if needed via reflect pad + affine warp
            big = cv2.copyMakeBorder(img, (pad - h) // 2, pad - h - (pad - h) // 2, (pad - w) // 2, pad - w - (pad - w) // 2, cv2.BORDER_REFLECT)
            rot = rng.uniform(-35.0, 35.0)
            sc = rng.uniform(0.65, 1.35)
            M = cv2.getRotationMatrix2D((pad / 2.0, pad / 2.0), rot, sc)
            warped = cv2.warpAffine(big, M, (pad, pad), flags=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            y0, x0 = (pad - h) // 2, (pad - w) // 2
            img = warped[y0 : y0 + h, x0 : x0 + w]

        # Realistic scan degradation (blur + slight white/black level + optional JPEG)
        if rng.random() < 0.65:
            sig = rng.uniform(0.15, 0.65)
            img = cv2.GaussianBlur(img, (0, 0), sig)
        if rng.random() < 0.50:
            gain = rng.uniform(0.85, 1.05)
            bias = rng.uniform(-8.0, 20.0)
            img = np.clip(img * gain + bias, 0.0, 255.0)
        if rng.random() < 0.40:
            ok, buf = cv2.imencode(".jpg", img.round().astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(75, 96)])
            if ok:
                img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        return np.clip(img, 0.0, 255.0)


# ---------------------------------------------------------------------------
# 3. Real-Manga Screentone Miner (DINOv3 L3+L6 -> PCA12 -> DPGMM -> Close/Erode -> FFT SNR)
# ---------------------------------------------------------------------------
def fft_periodicity_score(gray_f32: np.ndarray, mask_u8: np.ndarray) -> float:
    if mask_u8.sum() < 1024:
        return 0.0
    m = mask_u8.astype(np.float32)
    num = cv2.GaussianBlur(gray_f32 * m, (0, 0), 5.0)
    den = cv2.GaussianBlur(m, (0, 0), 5.0) + 1e-5
    hp = (gray_f32 - num / den) * m
    hp_std = float(np.sqrt((hp * hp).sum() / max(m.sum(), 1.0)))
    if hp_std < 4.0:
        return 0.0
    mag = np.abs(np.fft.fftshift(np.fft.fft2(hp)))
    N = mag.shape[0]
    cy = cx = N // 2
    yy, xx = np.ogrid[:N, :N]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    hf = mag[r >= N / 16.0]
    return float(hf.max()) / (float(np.median(hf)) + 1e-5)


def mine_real_manga_tones(
    manga_dir: Path,
    out_cache_dir: Path,
    target_count: int = 500,
    crop_size: int = 512,
    device: str = "cuda",
    use_erika: bool = True,
    seed: int = 42,
):
    """Auto-mine clean real-manga screentone (orig, lineart, tone_mask) triplets."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
    from toolkit.manga_lineart_dataloader_pack.draft_filter import DINOv3DraftFilter
    from toolkit.manga_lineart_dataloader_pack.models import MangaLineExtractor, load_jpeg_denoiser

    out_cache_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_cache_dir.glob("*_orig.png"))
    if len(existing) >= target_count:
        print(f"Real manga cache already has {len(existing)} samples in {out_cache_dir}.", flush=True)
        return

    df = DINOv3DraftFilter(device=device)
    line_extractor = MangaLineExtractor(device=device) if use_erika else None
    denoiser = load_jpeg_denoiser(device=device) if use_erika else None

    manga_dirs = sorted([d for d in manga_dir.iterdir() if d.is_dir()])
    rng = random.Random(seed)
    idx_out = len(existing)
    scanned = 0
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    k_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))

    print(f"Mining up to {target_count} real manga screentone crops into {out_cache_dir}...", flush=True)
    t0 = time.time()
    while idx_out < target_count:
        rng.shuffle(manga_dirs)
        for md in manga_dirs:
            if idx_out >= target_count:
                break
            pages = sorted([p for p in md.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
            if len(pages) < 16:
                continue
            p = rng.choice(pages[6:-6])
            try:
                im_full = np.array(Image.open(p).convert("L"))
            except Exception:
                continue
            h, w = im_full.shape[:2]
            if min(h, w) < crop_size:
                continue
            y0 = rng.randint(0, h - crop_size)
            x0 = rng.randint(0, w - crop_size)
            gray_u8 = im_full[y0 : y0 + crop_size, x0 : x0 + crop_size]
            gray = gray_u8.astype(np.float32)
            scanned += 1

            dense_pred, mean_ch, _ = df.predict(torch.from_numpy(gray).to(device))
            if mean_ch < 0.08:
                continue
            tone_prob_32 = dense_pred[0].cpu().numpy()

            im_rgb = np.repeat(gray_u8[:, :, None], 3, axis=2)
            x = (torch.from_numpy(im_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0 - df.mean) / df.std
            gh = gw = crop_size // df.patch_size
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                out = df.backbone(pixel_values=x, output_hidden_states=True)
            fc = torch.cat(
                [
                    F.normalize(out.hidden_states[3][0, df.num_prefix :, :].float(), dim=-1),
                    F.normalize(out.hidden_states[6][0, df.num_prefix :, :].float(), dim=-1),
                ],
                dim=-1,
            ).cpu().numpy()

            Z = PCA(n_components=12, random_state=42).fit_transform(fc)
            dpgmm = BayesianGaussianMixture(
                n_components=10, covariance_type="diag",
                weight_concentration_prior_type="dirichlet_process",
                weight_concentration_prior=0.5, random_state=42, max_iter=150,
            ).fit(Z)
            k = max(2, int((dpgmm.weights_ >= 0.03).sum()))
            km = KMeans(n_clusters=k, n_init=3, random_state=42).fit(Z)
            labels = GaussianMixture(
                n_components=k, covariance_type="full", means_init=km.cluster_centers_, random_state=42
            ).fit_predict(Z).reshape(gh, gw)

            # Collect valid periodic screentone connected components (never mix unrelated disconnected regions!)
            valid_components = []
            for c_id in range(k):
                cm32 = (labels == c_id)
                if cm32.sum() < 16:
                    continue
                cm_full = cv2.resize(cm32.astype(np.uint8), (crop_size, crop_size), interpolation=cv2.INTER_NEAREST)
                # Smooth 16x16 blocky edges slightly, then close small internal line gaps
                cm_smooth = (cv2.GaussianBlur(cm_full.astype(np.float32), (17, 17), 0) > 0.5).astype(np.uint8)
                closed = cv2.morphologyEx(cm_smooth, cv2.MORPH_CLOSE, k_close)
                # Inspect each connected component independently so unrelated objects (e.g. fur + wall) never merge
                num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
                for cc_i in range(1, num_cc):
                    if cc_stats[cc_i, cv2.CC_STAT_AREA] < 2500:
                        continue
                    comp = (cc_labels == cc_i).astype(np.uint8)
                    eroded = cv2.erode(comp, k_erode)
                    if eroded.sum() < 400:
                        continue
                    # Measure stats strictly on the clean interior (eroded)
                    c_mean = float(gray[eroded > 0].mean())
                    if not (30.0 <= c_mean <= 240.0):
                        continue
                    # Check DINOv3 draft_p on this component's tokens
                    comp32 = cv2.resize(eroded, (gw, gh), interpolation=cv2.INTER_AREA) > 0.5
                    if not comp32.any():
                        continue
                    draft_p = float(tone_prob_32[comp32].mean())
                    if draft_p < 0.30:
                        continue
                    # Check high-freq dot contrast & periodic FFT peak SNR
                    m_f = comp.astype(np.float32)
                    hp = (gray - cv2.GaussianBlur(gray * m_f, (0, 0), 5.0) / (cv2.GaussianBlur(m_f, (0, 0), 5.0) + 1e-5)) * m_f
                    hp_std = float(np.sqrt((hp * hp).sum() / max(m_f.sum(), 1.0)))
                    if hp_std < 8.0:
                        continue
                    snr = fft_periodicity_score(gray, comp)
                    if snr >= 160.0:
                        valid_components.append((snr * float(comp.sum()), comp))

            if not valid_components:
                continue

            # Keep ONLY the single strongest connected periodic screentone component
            valid_components.sort(key=lambda t: t[0], reverse=True)
            best_mask = valid_components[0][1]

            # Extract real Erika lineart for drafted-line mode!
            if line_extractor is not None:
                with torch.inference_mode():
                    if denoiser is not None:
                        rgb_m11 = torch.from_numpy(im_rgb).permute(2, 0, 1).float().to(device) / 127.5 - 1.0
                        den_rgb = denoiser(rgb_m11)
                        g_t = ((den_rgb.mean(dim=0) + 1.0) * 127.5).clamp(0.0, 255.0)
                    else:
                        g_t = torch.from_numpy(gray).to(device)
                    line_u8 = line_extractor.extract(g_t)
            else:
                line_u8 = np.full_like(gray_u8, 255)

            stem = f"{idx_out:05d}"
            Image.fromarray(gray_u8).save(out_cache_dir / f"{stem}_orig.png")
            Image.fromarray(line_u8).save(out_cache_dir / f"{stem}_line.png")
            Image.fromarray(best_mask * 255).save(out_cache_dir / f"{stem}_mask.png")
            idx_out += 1
            if idx_out % 25 == 0 or idx_out == target_count:
                print(f"  Mined {idx_out}/{target_count} (scanned={scanned}, {time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# 4. Mask & Drafted-Line Synthesis + Mixed Dataset
# ---------------------------------------------------------------------------
def draw_random_ink_lines(h: int, w: int, rng: random.Random) -> np.ndarray:
    """Return white canvas (255) with black drafted manga ink strokes (0)."""
    canvas = np.full((h, w), 255, dtype=np.uint8)
    for _ in range(rng.randint(2, 6)):
        if rng.random() < 0.6:
            p1 = (rng.randint(0, w - 1), rng.randint(0, h - 1))
            p2 = (rng.randint(0, w - 1), rng.randint(0, h - 1))
            cv2.line(canvas, p1, p2, 0, rng.randint(1, 3), lineType=cv2.LINE_AA)
        else:
            cx, cy = rng.randint(0, w - 1), rng.randint(0, h - 1)
            rx, ry = rng.randint(15, w // 3), rng.randint(15, h // 3)
            cv2.ellipse(canvas, (cx, cy), (rx, ry), rng.randint(0, 180), rng.randint(0, 180), rng.randint(180, 360), 0, rng.randint(1, 3), lineType=cv2.LINE_AA)
    return canvas


def punch_hole_mask(region_mask: np.ndarray, rng: random.Random) -> np.ndarray:
    """Punch a speech-bubble / box / brush / aggressive-large mask_neg inside region_mask."""
    h, w = region_mask.shape
    ys, xs = np.where(region_mask > 0)
    if len(ys) < 64:
        m = np.zeros((h, w), dtype=np.uint8)
        m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1
        return m

    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    rh, rw = max(16, y1 - y0), max(16, x1 - x0)
    m = np.zeros((h, w), dtype=np.uint8)
    kind = rng.choices(["box", "ellipse", "polygon", "brush", "aggressive_center"], weights=[0.25, 0.20, 0.20, 0.20, 0.15])[0]

    if kind == "box":
        bh = int(rh * rng.uniform(0.25, 0.70))
        bw = int(rw * rng.uniform(0.20, 0.65))
        by = rng.randint(y0, max(y0, y1 - bh))
        bx = rng.randint(x0, max(x0, x1 - bw))
        m[by : by + bh, bx : bx + bw] = 1
    elif kind == "ellipse":
        cy = rng.randint(y0 + rh // 5, max(y0 + rh // 5, y1 - rh // 5))
        cx = rng.randint(x0 + rw // 5, max(x0 + rw // 5, x1 - rw // 5))
        ry, rx = max(10, int(rh * rng.uniform(0.15, 0.40))), max(10, int(rw * rng.uniform(0.15, 0.40)))
        cv2.ellipse(m, (cx, cy), (rx, ry), rng.randint(0, 180), 0, 360, 1, -1)
    elif kind == "polygon":
        cy = rng.randint(y0 + rh // 4, max(y0 + rh // 4, y1 - rh // 4))
        cx = rng.randint(x0 + rw // 4, max(x0 + rw // 4, x1 - rw // 4))
        n_v = rng.randint(4, 7)
        angles = sorted([rng.uniform(0, 2 * math.pi) for _ in range(n_v)])
        pts = np.array([
            [int(cx + math.cos(a) * rw * rng.uniform(0.15, 0.42)), int(cy + math.sin(a) * rh * rng.uniform(0.15, 0.42))]
            for a in angles
        ], dtype=np.int32)
        cv2.fillPoly(m, [pts], 1)
    elif kind == "brush":
        pts = [(rng.randint(x0, x1), rng.randint(y0, y1)) for _ in range(rng.randint(3, 6))]
        for i in range(len(pts) - 1):
            cv2.line(m, pts[i], pts[i + 1], 1, rng.randint(24, max(28, min(rh, rw) // 3)))
    else:
        # Aggressive hole leaving only a thin border/seam of screentone!
        pad_y = max(12, int(rh * rng.uniform(0.08, 0.16)))
        pad_x = max(12, int(rw * rng.uniform(0.08, 0.16)))
        m[y0 + pad_y : max(y0 + pad_y + 16, y1 - pad_y), x0 + pad_x : max(x0 + pad_x + 16, x1 - pad_x)] = 1

    # Constrain strictly to interior of region_mask (eroded slightly so we don't punch panel borders)
    interior = cv2.erode(region_mask, np.ones((9, 9), np.uint8))
    if interior.sum() < 256:
        interior = region_mask
    out = (m & (interior > 0)).astype(np.uint8)
    if out.sum() < 128:
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        out[max(0, cy - 24) : min(h, cy + 24), max(0, cx - 24) : min(w, cx + 24)] = 1
        out &= (region_mask > 0).astype(np.uint8)
    return out


class MixedScreentoneExtenderDataset(Dataset):
    def __init__(
        self,
        real_cache_dir: Path | None,
        csp_path: Path | None,
        crop_size: int = 256,
        real_prob: float = 0.40,
        length: int = 100_000,
    ):
        self.crop_size = crop_size
        self.real_prob = real_prob
        self.length = length
        self.csp_path = csp_path
        self._synth: SyntheticScreentoneField | None = None
        self.real_stems: list[Path] = []
        if real_cache_dir and real_cache_dir.exists():
            for p in sorted(real_cache_dir.glob("*_orig.png")):
                stem = p.name[:-9]
                if (real_cache_dir / f"{stem}_mask.png").exists():
                    self.real_stems.append(real_cache_dir / stem)

    def _get_synth(self) -> SyntheticScreentoneField:
        if self._synth is None:
            self._synth = SyntheticScreentoneField(self.csp_path)
        return self._synth

    def __len__(self) -> int:
        return self.length

    def _sample_synthetic(self, rng: random.Random) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        cs = self.crop_size
        s_gen = self._get_synth()
        tone_a = s_gen.sample_field(cs, cs, rng)
        target = tone_a.copy()
        region = np.ones((cs, cs), dtype=np.uint8)

        mode_roll = rng.random()
        # --- MODE 1 (45%): Complex 2-Tone / 3-Tone scenes (diagonal/curved/Voronoi/island) with mask_pos selecting Tone A ---
        if mode_roll < 0.45:
            tone_b = s_gen.sample_field(cs, cs, rng)
            tone_c = s_gen.sample_field(cs, cs, rng) if rng.random() < 0.40 else np.full((cs, cs), 255.0, dtype=np.float32)
            yy, xx = np.mgrid[0:cs, 0:cs].astype(np.float32)
            sub = rng.choice(["diag_3zone", "voronoi", "island_in_foreign"])
            mask_neg = np.zeros((cs, cs), dtype=np.uint8)
            mask_pos = np.zeros((cs, cs), dtype=np.uint8)

            if sub == "diag_3zone":
                # Arbitrary rotated 3-zone split: Zone A (donor) | Zone B (hole to fill with A!) | Zone C (foreign tone!)
                th = rng.uniform(0.0, math.pi)
                proj = (xx - cs / 2.0) * math.cos(th) + (yy - cs / 2.0) * math.sin(th)
                c1, c2 = rng.uniform(-cs * 0.25, -cs * 0.08), rng.uniform(cs * 0.08, cs * 0.25)
                div_w = rng.uniform(3.0, 10.0)
                reg_a = proj < (c1 - div_w)
                reg_mid = (proj >= (c1 + div_w)) & (proj <= (c2 - div_w))
                reg_c = proj > (c2 + div_w)
                div_line = (~reg_a) & (~reg_mid) & (~reg_c)
                if rng.random() < 0.5:
                    # Target inside middle hole is Tone A (left), right is foreign Tone B!
                    target = np.where(reg_c, tone_b, tone_a)
                    target[div_line] = 0.0 if rng.random() < 0.7 else 255.0
                    mask_pos[reg_a] = 1
                    mask_neg[reg_mid] = 1
                else:
                    # Target inside middle hole is Tone B (right), left is foreign Tone A!
                    target = np.where(reg_a, tone_a, tone_b)
                    target[div_line] = 0.0 if rng.random() < 0.7 else 255.0
                    mask_pos[reg_c] = 1
                    mask_neg[reg_mid] = 1
            elif sub == "voronoi":
                # Random 3-seed polygonal / Voronoi panel partition; pick 1 donor cell + 1 hole cell to copy donor!
                pts = [(rng.uniform(24, cs - 24), rng.uniform(24, cs - 24)) for _ in range(3)]
                dists = [((xx - px) ** 2 + (yy - py) ** 2) for px, py in pts]
                owner = np.argmin(np.stack(dists, axis=0), axis=0)
                # Cell 0 = Tone A (donor), Cell 1 = Hole (target is Tone A!), Cell 2 = foreign Tone B/C
                target = np.where(owner == 2, tone_b, tone_a)
                # Draw panel seams between cells
                edges = cv2.Canny((owner * 80).astype(np.uint8), 30, 100)
                seams = cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0
                target[seams] = 0.0
                mask_pos[(owner == 0) & (~seams)] = 1
                mask_neg[(owner == 1) & (~seams)] = 1
            else:
                # Island hole (ellipse/polygon) sitting INSIDE foreign Tone B, with donor mask_pos in a corner/strip of Tone A!
                target = tone_b.copy()
                # Donor region of Tone A on one side/corner
                dx0, dy0 = rng.randint(0, cs // 3), rng.randint(0, cs // 3)
                dw, dh = rng.randint(cs // 3, cs // 2), rng.randint(cs // 2, cs - dy0)
                donor_m = np.zeros((cs, cs), dtype=np.uint8)
                donor_m[dy0 : dy0 + dh, dx0 : dx0 + dw] = 1
                target[donor_m > 0] = tone_a[donor_m > 0]
                # Draw black border around donor
                cnts, _ = cv2.findContours(donor_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(target, cnts, -1, 0.0, 2)
                mask_pos = cv2.erode(donor_m, np.ones((5, 5), np.uint8))
                # Punch irregular polygon/ellipse hole in the OTHER region (Tone B), target inside hole = Tone A!
                avail = cv2.erode((1 - donor_m).astype(np.uint8), np.ones((11, 11), np.uint8))
                mask_neg = punch_hole_mask(avail, rng)
                target[mask_neg > 0] = tone_a[mask_neg > 0]
                # Optional 3rd foreign tone corner
                if rng.random() < 0.4:
                    c_m = np.zeros((cs, cs), dtype=np.uint8)
                    c_m[cs - 64 :, cs - 64 :] = 1
                    c_m &= ((mask_neg == 0) & (mask_pos == 0)).astype(np.uint8)
                    target[c_m > 0] = tone_c[c_m > 0]

            # Safety check if hole ended up tiny
            if mask_neg.sum() < 128 or mask_pos.sum() < 128:
                mask_neg = punch_hole_mask(region, rng)
                mask_pos = 1 - mask_neg
                target = tone_a.copy()
            tag = f"synth_multi_{sub}"

        # --- MODE 2 (55%): Single-tone adjacent fill (1-mask or 2-mask, irregular holes, optional foreign clutter) ---
        else:
            mask_neg = punch_hole_mask(region, rng)
            # 60% blank mask_pos (1-mask UX!), 40% explicit surrounding mask_pos
            mask_pos = np.zeros((cs, cs), dtype=np.uint8) if rng.random() < 0.60 else (1 - mask_neg)
            tag = "synth_1mask" if mask_pos.sum() == 0 else "synth_2mask"

            # 35% foreign panel clutter away from mask_neg
            if rng.random() < 0.35:
                ys_n, xs_n = np.where(mask_neg > 0)
                if len(ys_n) > 0:
                    y0n, y1n, x0n, x1n = int(ys_n.min()), int(ys_n.max()), int(xs_n.min()), int(xs_n.max())
                    margin = 20
                    other = s_gen.sample_field(cs, cs, rng) if rng.random() < 0.65 else np.full((cs, cs), 255.0, dtype=np.float32)
                    side = rng.choice(["top", "bottom", "left", "right"])
                    if side == "top" and y0n > margin + 24:
                        cut = rng.randint(20, y0n - margin)
                        target[:cut, :] = other[:cut, :]; cv2.line(target, (0, cut), (cs, cut), 0.0, 2); mask_pos[:cut, :] = 0
                    elif side == "bottom" and (cs - y1n) > margin + 24:
                        cut = rng.randint(y1n + margin, cs - 20)
                        target[cut:, :] = other[cut:, :]; cv2.line(target, (0, cut), (cs, cut), 0.0, 2); mask_pos[cut:, :] = 0
                    elif side == "left" and x0n > margin + 24:
                        cut = rng.randint(20, x0n - margin)
                        target[:, :cut] = other[:, :cut]; cv2.line(target, (cut, 0), (cut, cs), 0.0, 2); mask_pos[:, :cut] = 0
                    elif side == "right" and (cs - x1n) > margin + 24:
                        cut = rng.randint(x1n + margin, cs - 20)
                        target[:, cut:] = other[:, cut:]; cv2.line(target, (cut, 0), (cut, cs), 0.0, 2); mask_pos[:, cut:] = 0

        # Optional distractor white clouds ONLY OUTSIDE mask_neg
        if rng.random() < 0.40:
            cloud_mask = np.zeros((cs, cs), dtype=np.uint8)
            for _ in range(rng.randint(1, 3)):
                cx, cy = rng.randint(0, cs - 1), rng.randint(0, cs - 1)
                rx, ry = rng.randint(12, 48), rng.randint(8, 24)
                cv2.ellipse(cloud_mask, (cx, cy), (rx, ry), rng.randint(0, 180), 0, 360, 1, -1)
            cloud_mask &= (mask_neg == 0).astype(np.uint8)
            target[cloud_mask > 0] = 255.0

        # 50% Drafted-Line Mode vs 50% Blank-Hole Mode inside mask_neg
        img_in = target.copy()
        if rng.random() < 0.50:
            lines = draw_random_ink_lines(cs, cs, rng).astype(np.float32)
            # Lines exist in BOTH target (preserved!) and img_in (bare drafted lines on white!)
            target = np.minimum(target, lines)
            img_in = np.where(mask_neg > 0, lines, target)
            tag += "+lines"
        else:
            img_in = np.where(mask_neg > 0, 255.0, target)
            tag += "+blank"

        return img_in, mask_neg, mask_pos, target, tag

    def _sample_real(self, rng: random.Random) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        cs = self.crop_size
        stem = rng.choice(self.real_stems)
        orig = np.array(Image.open(f"{stem}_orig.png").convert("L")).astype(np.float32)
        mask = (np.array(Image.open(f"{stem}_mask.png").convert("L")) > 127).astype(np.uint8)
        line_p = Path(f"{stem}_line.png")
        line = np.array(Image.open(line_p).convert("L")).astype(np.float32) if line_p.exists() else np.full_like(orig, 255.0)

        h, w = orig.shape
        if h > cs and w > cs:
            # Crop centered around a random screentone pixel so crop is guaranteed rich in tone!
            ys, xs = np.where(mask > 0)
            if len(ys) > 0:
                k = rng.randint(0, len(ys) - 1)
                cy, cx = int(ys[k]), int(xs[k])
                y0 = max(0, min(h - cs, cy - cs // 2 + rng.randint(-40, 40)))
                x0 = max(0, min(w - cs, cx - cs // 2 + rng.randint(-40, 40)))
            else:
                y0, x0 = rng.randint(0, h - cs), rng.randint(0, w - cs)
            orig = orig[y0 : y0 + cs, x0 : x0 + cs]
            mask = mask[y0 : y0 + cs, x0 : x0 + cs]
            line = line[y0 : y0 + cs, x0 : x0 + cs]

        if rng.random() < 0.5:
            orig, mask, line = np.ascontiguousarray(orig[:, ::-1]), np.ascontiguousarray(mask[:, ::-1]), np.ascontiguousarray(line[:, ::-1])

        mask_neg = punch_hole_mask(mask, rng)
        # Keep mask_pos = 0 half the time (1-mask workflow), else rest of detected screentone cluster
        mask_pos = np.zeros((cs, cs), dtype=np.uint8) if rng.random() < 0.55 else ((mask > 0) & (mask_neg == 0)).astype(np.uint8)
        tag = "real_1mask" if mask_pos.sum() == 0 else "real_2mask"

        # 50% real Erika drafted lines vs 50% blank white hole inside mask_neg
        if rng.random() < 0.50:
            img_in = np.where(mask_neg > 0, line, orig)
            tag += "+erika"
        else:
            img_in = np.where(mask_neg > 0, 255.0, orig)
            tag += "+blank"

        return img_in, mask_neg, mask_pos, orig, tag

    def sample_raw(self, rng: random.Random):
        if self.real_stems and rng.random() < self.real_prob:
            return self._sample_real(rng)
        return self._sample_synthetic(rng)

    def __getitem__(self, idx: int):
        rng = random.Random()
        img_in, mask_neg, mask_pos, target, _ = self.sample_raw(rng)
        x = np.stack([img_in / 255.0, mask_neg.astype(np.float32), mask_pos.astype(np.float32)], axis=0)
        y = (target / 255.0)[None, :, :]
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))


# ---------------------------------------------------------------------------
# 5. Screentone Loss (L1 + Local Mean/Std + Sobel HF + 2D FFT Magnitude)
# ---------------------------------------------------------------------------
def local_mean_std(x: torch.Tensor, k: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    pad = k // 2
    mu = F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), k, stride=1)
    mu2 = F.avg_pool2d(F.pad(x * x, (pad, pad, pad, pad), mode="reflect"), k, stride=1)
    return mu, (mu2 - mu * mu).clamp_min(1e-6).sqrt()


class ScreentoneInpaintLoss(nn.Module):
    def __init__(self, crop_size: int = 256, device: str = "cuda"):
        super().__init__()
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 4.0
        sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32) / 4.0
        lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32) / 4.0
        self.register_buffer("hf_k", torch.stack([sx, sy, lap], dim=0).unsqueeze(1))  # (3, 1, 3, 3)
        w1 = torch.hann_window(crop_size)
        self.register_buffer("win_2d", (w1[:, None] * w1[None, :])[None, None])
        self.to(device)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask_neg: torch.Tensor):
        pred_f, targ_f = pred.float(), target.float()
        m_neg = mask_neg.float()
        # Focus loss on mask_neg + 16px seam ring (light weight outside so identity holds)
        seam = F.max_pool2d(m_neg, kernel_size=33, stride=1, padding=16)
        w_map = 0.1 + 0.9 * seam
        w_sum = w_map.sum().clamp_min(1.0)

        # 1. Pixel L1 (exact phase + local density)
        l_l1 = ((pred_f - targ_f).abs() * w_map).sum() / w_sum

        # 2. Multi-scale local mean (7x7 local density + 31x31 macro DC to kill brightness box seam)
        mu7_p = F.avg_pool2d(F.pad(pred_f, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
        mu7_t = F.avg_pool2d(F.pad(targ_f, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
        mu31_p = F.avg_pool2d(F.pad(pred_f, (15, 15, 15, 15), mode="reflect"), 31, stride=1)
        mu31_t = F.avg_pool2d(F.pad(targ_f, (15, 15, 15, 15), mode="reflect"), 31, stride=1)
        l_mean7 = ((mu7_p - mu7_t).abs() * w_map).sum() / w_sum
        l_mean31 = ((mu31_p - mu31_t).abs() * w_map).sum() / w_sum
        l_mean = 0.5 * l_mean7 + 0.5 * l_mean31

        # 3. Signed Sobel + Laplacian HF (directional: penalizes wrong stripe/dot orientation!)
        p_hf = F.conv2d(pred_f, self.hf_k, padding=1)
        t_hf = F.conv2d(targ_f, self.hf_k, padding=1)
        l_hf = ((p_hf - t_hf).abs() * w_map).sum() / (w_sum * 3.0)

        # 4. 2D FFT magnitude (linear + log1p) on BOTH composited full image AND masked hole region
        #    log1p(|FFT|*4) weights weak off-axis moire beats & low-contrast real tones instead of letting DC/peak dominate
        comp = targ_f * (1.0 - m_neg) + pred_f * m_neg
        mag_cf = torch.fft.rfft2(comp * self.win_2d, norm="ortho").abs()
        mag_tf = torch.fft.rfft2(targ_f * self.win_2d, norm="ortho").abs()
        mag_ch = torch.fft.rfft2(pred_f * m_neg, norm="ortho").abs()
        mag_th = torch.fft.rfft2(targ_f * m_neg, norm="ortho").abs()

        l_fft_lin = F.l1_loss(mag_cf, mag_tf) + F.l1_loss(mag_ch, mag_th)
        l_fft_log = F.l1_loss(torch.log1p(mag_cf * 4.0), torch.log1p(mag_tf * 4.0)) + F.l1_loss(
            torch.log1p(mag_ch * 4.0), torch.log1p(mag_th * 4.0)
        )
        l_fft = l_fft_lin + l_fft_log

        total = 1.0 * l_l1 + 1.0 * l_mean + 0.5 * l_hf + 2.0 * l_fft
        return total, {"l1": l_l1.item(), "stats": l_mean.item(), "hf": l_hf.item(), "fft": l_fft.item()}


# ---------------------------------------------------------------------------
# 6. Dataloader Preview & Training Entrypoint
# ---------------------------------------------------------------------------
def save_dataloader_preview(ds: MixedScreentoneExtenderDataset, out_path: Path, n: int = 8, seed: int = 77):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        # Alternate synthetic and real (when real cache exists) so user sees both streams!
        if ds.real_stems and (i % 2 == 1):
            img_in, m_neg, m_pos, target, tag = ds._sample_real(rng)
        else:
            img_in, m_neg, m_pos, target, tag = ds._sample_synthetic(rng)

        cs = img_in.shape[0]
        in_rgb = np.repeat(np.clip(img_in, 0, 255).round().astype(np.uint8)[:, :, None], 3, axis=2)
        tg_rgb = np.repeat(np.clip(target, 0, 255).round().astype(np.uint8)[:, :, None], 3, axis=2)
        # Mask overlay on target: red = mask_neg (fill here), green = mask_pos (donor hint)
        ov = tg_rgb.copy()
        ov[m_pos > 0] = (ov[m_pos > 0] * 0.65 + np.array([40, 210, 80]) * 0.35).astype(np.uint8)
        ov[m_neg > 0] = (tg_rgb[m_neg > 0] * 0.55 + np.array([255, 50, 50]) * 0.45).astype(np.uint8)

        card = Image.new("RGB", (cs * 3 + 12, cs + 24), (24, 24, 24))
        card.paste(Image.fromarray(in_rgb), (0, 24))
        card.paste(Image.fromarray(ov), (cs + 6, 24))
        card.paste(Image.fromarray(tg_rgb), (cs * 2 + 12, 24))
        ImageDraw.Draw(card).text(
            (6, 5),
            f"#{i+1} [{tag}] | INPUT (img_in) | MASKS (red=neg, green=pos) | GROUND TRUTH",
            fill=(240, 240, 240),
        )
        rows.append(card)

    cw, ch = rows[0].size
    cols = 2
    n_rows = (len(rows) + cols - 1) // cols
    grid = Image.new("RGB", (cw * cols + 10, ch * n_rows + (n_rows - 1) * 8), (12, 12, 12))
    for i, c in enumerate(rows):
        r, col = divmod(i, cols)
        grid.paste(c, (col * (cw + 10), r * (ch + 8)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)
    print(f"Saved {n}-sample dataloader preview -> {out_path}", flush=True)


@torch.no_grad()
def build_val_cases(
    ds: MixedScreentoneExtenderDataset,
    mountain_img: str = "",
    dense_img: str = "",
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]]:
    """Build fixed validation cases including the exact hard cases that fail on stock FLUX.3."""
    cases = []
    rng = random.Random(999)

    # 1. Real mountain speech-bubble removal (512x512 -> tests 256->512 generalization!)
    if mountain_img and Path(mountain_img).exists():
        m_orig = np.array(Image.open(mountain_img).convert("L")).astype(np.float32)
        h, w = m_orig.shape
        m_neg = np.zeros((h, w), dtype=np.uint8)
        m_neg[100:248, 299:364] = 1
        m_in = np.where(m_neg > 0, 255.0, m_orig)
        cases.append(("Mountain 512 (1-mask)", m_in, m_neg, np.zeros_like(m_neg), None))

    # 2. Real dense-gradient manga page (removing upper-left speech bubble over steep 3.5px gradient!)
    if dense_img and Path(dense_img).exists():
        d_orig = np.array(Image.open(dense_img).convert("L").resize((512, 512), Image.Resampling.LANCZOS)).astype(np.float32)
        d_neg = np.zeros((512, 512), dtype=np.uint8)
        cv2.ellipse(d_neg, (150, 240), (75, 110), 0, 0, 360, 1, -1)
        d_in = np.where(d_neg > 0, 255.0, d_orig)
        cases.append(("DenseGrad 512 (1-mask)", d_in, d_neg, np.zeros_like(d_neg), None))

    # 3-6. The exact FLUX.3 / flux2-vae hard harmonics + tight lines + rotated 30d!
    cs = ds.crop_size
    s_gen = ds._get_synth()
    if s_gen.csp_renderer is not None:
        yy = np.linspace(12, 255, cs, dtype=np.float32)[:, None]
        grad_cs = np.broadcast_to(yy, (cs, cs)).round().astype(np.uint8)
        for label_h, pitch_h, ang_h, pat_h in [
            ("CSP 3.0px 45d (FLUX fail)", 3.0, 45, 1),
            ("CSP 5.0px 45d (FLUX fail)", 5.0, 45, 1),
            ("CSP 2.0px 45d (Ultra-Tight)", 2.0, 45, 1),
            ("CSP 4.0px Lines 0d", 4.0, 0, 4),
            ("CSP 5.0px 30d (Rotated)", 5.0, 30, 1),
        ]:
            rad = math.radians(ang_h % 90)
            u0 = int(math.trunc(math.cos(rad) * 10.0 + math.copysign(0.5, math.cos(rad))))
            v0 = int(math.trunc(math.sin(rad) * 10.0 + math.copysign(0.5, math.sin(rad))))
            hi_per = max(1.0, math.sqrt(u0 * u0 + v0 * v0))
            sc = hi_per / pitch_h
            hh, ww = max(16, int(round(cs * sc))), max(16, int(round(cs * sc)))
            d_hi = cv2.resize(grad_cs, (ww, hh), interpolation=cv2.INTER_LINEAR)
            st = s_gen.ToneSettings(pattern=pat_h, density_mode="image", frequency=60.0, dpi=600.0, angle=ang_h, zoom=1.0, style=1, encoding="gray", binary_output=False)
            hi = s_gen.csp_composite(s_gen.csp_renderer.render(st, (hh, ww), color=d_hi), backdrop=255, mode="normal", opacity=256)[:, :, 0].astype(np.float32)
            gt_h = cv2.resize(hi, (cs, cs), interpolation=cv2.INTER_AREA)
            m_neg_h = np.zeros((cs, cs), dtype=np.uint8)
            m_neg_h[cs // 5 : 4 * cs // 5, cs // 4 : 3 * cs // 4] = 1
            in_h = np.where(m_neg_h > 0, 255.0, gt_h)
            cases.append((label_h, in_h, m_neg_h, np.zeros_like(m_neg_h), gt_h))

    # 7. Synthetic Double-Layer Moire (beyond single CSP!)
    t_m1 = s_gen._render_analytic(s_gen._density_field(cs, cs, rng), rng)
    t_m2 = s_gen._render_analytic(s_gen._density_field(cs, cs, rng), rng)
    gt_moire = (t_m1 * t_m2) / 255.0
    m_neg_m = np.zeros((cs, cs), dtype=np.uint8)
    m_neg_m[cs // 4 : 3 * cs // 4, cs // 4 : 3 * cs // 4] = 1
    cases.append(("Synth Double Moire", np.where(m_neg_m > 0, 255.0, gt_moire), m_neg_m, np.zeros_like(m_neg_m), gt_moire))

    # 8. 2-Tone Mixed Panel A/B test (mask_pos selects Tone B = 0d lines while Tone A = 45d dots is on the left!)
    if s_gen.csp_renderer is not None:
        d130 = np.full((cs, cs), 130, dtype=np.uint8)
        st_a = s_gen.ToneSettings(pattern=1, density_mode="image", frequency=60.0, dpi=600.0, angle=45, zoom=1.0, style=1, encoding="gray", binary_output=False)
        st_b = s_gen.ToneSettings(pattern=4, density_mode="image", frequency=60.0, dpi=600.0, angle=0, zoom=1.0, style=1, encoding="gray", binary_output=False)
        hi_a = s_gen.csp_composite(s_gen.csp_renderer.render(st_a, (int(round(cs * 9.9 / 5.0)), int(round(cs * 9.9 / 5.0))), color=cv2.resize(d130, (int(round(cs * 9.9 / 5.0)), int(round(cs * 9.9 / 5.0))))), backdrop=255, mode="normal", opacity=256)[:, :, 0].astype(np.float32)
        hi_b = s_gen.csp_composite(s_gen.csp_renderer.render(st_b, (int(round(cs * 10.0 / 4.0)), int(round(cs * 10.0 / 4.0))), color=cv2.resize(d130, (int(round(cs * 10.0 / 4.0)), int(round(cs * 10.0 / 4.0))))), backdrop=255, mode="normal", opacity=256)[:, :, 0].astype(np.float32)
        ta_2 = cv2.resize(hi_a, (cs, cs), interpolation=cv2.INTER_AREA)
        tb_2 = cv2.resize(hi_b, (cs, cs), interpolation=cv2.INTER_AREA)
        gt_ab = tb_2.copy()
        gt_ab[:, :82] = ta_2[:, :82]
        gt_ab[:, 82:86] = 0.0
        gt_ab[:, 170:174] = 0.0
        m_neg_ab = np.zeros((cs, cs), dtype=np.uint8); m_neg_ab[:, 88:168] = 1
        m_pos_ab = np.zeros((cs, cs), dtype=np.uint8); m_pos_ab[:, 176:] = 1  # select RIGHT (0d lines!)
        cases.append(("2-Tone Select RIGHT (Lines)", np.where(m_neg_ab > 0, 255.0, gt_ab), m_neg_ab, m_pos_ab, gt_ab))

    # 9. Synthetic drafted-lines fill
    f2 = s_gen.sample_field(cs, cs, rng)
    m_neg2 = np.zeros((cs, cs), dtype=np.uint8)
    cv2.ellipse(m_neg2, (cs // 2, cs // 2), (cs // 3, cs // 4), 20, 0, 360, 1, -1)
    lines2 = draw_random_ink_lines(cs, cs, rng).astype(np.float32)
    gt2 = np.minimum(f2, lines2)
    in2 = np.where(m_neg2 > 0, lines2, gt2)
    cases.append(("Synth Drafted Lines", in2, m_neg2, np.zeros_like(m_neg2), gt2))

    # 10. Synthetic aggressive thin-border hole (80% obscured)
    f3 = s_gen.sample_field(cs, cs, rng)
    m_neg3 = np.zeros((cs, cs), dtype=np.uint8)
    m_neg3[24 : cs - 24, 24 : cs - 24] = 1
    in3 = np.where(m_neg3 > 0, 255.0, f3)
    cases.append(("Synth Thin Border", in3, m_neg3, np.zeros_like(m_neg3), f3))

    # 11 & 12. Real mined manga crops (held-out from cache if available)
    if len(ds.real_stems) >= 2:
        for r_i in range(2):
            img_in_r, m_neg_r, m_pos_r, gt_r, tag_r = ds._sample_real(rng)
            cases.append((f"Real #{r_i+1} ({tag_r})", img_in_r, m_neg_r, m_pos_r, gt_r))
    return cases


@torch.no_grad()
def run_validation(
    ema_net: nn.Module,
    val_cases: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
    step: int,
    out_dir: Path,
    device: str = "cuda",
):
    ema_net.eval()
    rows = []
    logs = []
    for name, img_in, m_neg, m_pos, gt in val_cases:
        h, w = img_in.shape
        x = np.stack([img_in / 255.0, m_neg.astype(np.float32), m_pos.astype(np.float32)], axis=0)
        xt = torch.from_numpy(x[None].astype(np.float32)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            pred = ema_net(xt)[0, 0].float().clamp(0.0, 1.0).cpu().numpy() * 255.0
        comp = np.where(m_neg > 0, pred, img_in)

        psnr_str = ""
        if gt is not None:
            m_b = m_neg > 0
            mse = float(np.mean((comp[m_b] - gt[m_b]) ** 2))
            psnr = 99.0 if mse < 1e-6 else float(10.0 * math.log10((255.0 ** 2) / mse))
            psnr_str = f" PSNR={psnr:.1f}dB"
            logs.append(f"{name}={psnr:.1f}dB")

        sz = 256
        in_im = Image.fromarray(np.clip(img_in, 0, 255).round().astype(np.uint8)).convert("RGB").resize((sz, sz), Image.Resampling.LANCZOS)
        cp_im = Image.fromarray(np.clip(comp, 0, 255).round().astype(np.uint8)).convert("RGB").resize((sz, sz), Image.Resampling.LANCZOS)
        if gt is not None:
            gt_im = Image.fromarray(np.clip(gt, 0, 255).round().astype(np.uint8)).convert("RGB").resize((sz, sz), Image.Resampling.LANCZOS)
        else:
            # For real pages without GT, auto-center 2x zoom around mask_neg!
            ys, xs = np.where(m_neg > 0)
            cy, cx = int(ys.mean()), int(xs.mean())
            y0z, x0z = max(0, min(h - 200, cy - 100)), max(0, min(w - 200, cx - 100))
            gt_im = Image.fromarray(np.clip(comp[y0z : y0z + 200, x0z : x0z + 200], 0, 255).round().astype(np.uint8)).convert("RGB").resize((sz, sz), Image.Resampling.NEAREST)

        card = Image.new("RGB", (sz * 3 + 12, sz + 24), (24, 24, 24))
        card.paste(in_im, (0, 24))
        card.paste(cp_im, (sz + 6, 24))
        card.paste(gt_im, (sz * 2 + 12, 24))
        ImageDraw.Draw(card).text((6, 5), f"step {step} | {name}{psnr_str} | IN | PRED | {'GT' if gt is not None else '2x ZOOM'}", fill=(240, 240, 240))
        rows.append(card)

    cw, ch = rows[0].size
    cols = 2
    n_rows = (len(rows) + cols - 1) // cols
    grid = Image.new("RGB", (cw * cols + 10, ch * n_rows + (n_rows - 1) * 6), (12, 12, 12))
    for i, c in enumerate(rows):
        r, col = divmod(i, cols)
        grid.paste(c, (col * (cw + 10), r * (ch + 6)))
    grid.save(out_dir / f"val_step_{step:06d}.png")
    print(f"[VAL step {step:6d}] " + (" | ".join(logs) if logs else "saved"), flush=True)


@torch.no_grad()
def save_train_preview(x: torch.Tensor, pred: torch.Tensor, y: torch.Tensor, step: int, out_dir: Path):
    """Save live training batch preview (INPUT | PRED_COMP | GT)."""
    b = min(x.shape[0], 4)
    cards = []
    for i in range(b):
        im_in = (x[i, 0].detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        m_neg = (x[i, 1].detach().float().cpu().numpy() > 0.5)
        pr = (pred[i, 0].detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        gt = (y[i, 0].detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        cp = np.where(m_neg, pr, im_in)
        sz = im_in.shape[0]
        card = Image.new("RGB", (sz * 3 + 12, sz + 22), (24, 24, 24))
        card.paste(Image.fromarray(im_in).convert("RGB"), (0, 22))
        card.paste(Image.fromarray(cp).convert("RGB"), (sz + 6, 22))
        card.paste(Image.fromarray(gt).convert("RGB"), (sz * 2 + 12, 22))
        ImageDraw.Draw(card).text((6, 4), f"TRAIN step {step} #{i} | INPUT | PRED | GT", fill=(240, 240, 240))
        cards.append(card)
    cw, ch = cards[0].size
    grid = Image.new("RGB", (cw, len(cards) * ch + (len(cards) - 1) * 6), (12, 12, 12))
    for i, c in enumerate(cards):
        grid.paste(c, (0, i * (ch + 6)))
    grid.save(out_dir / f"train_step_{step:06d}.png")


def parse_args():
    ap = argparse.ArgumentParser(description="Train Two-Path Polar-FFT + Intensity U-Net screentone extender")
    ap.add_argument("--manga-dir", type=str, default="", help="Optional manga pages dir for --mine-real")
    ap.add_argument("--real-cache", type=str, default="", help="Optional mined real manga screentone cache dir")
    ap.add_argument("--csp-path", type=str, default="", help="Optional external screentone renderer path (loaded dynamically)")
    ap.add_argument("--out-dir", type=str, default="output/lama_screentone")
    ap.add_argument("--resume", type=str, default="", help="Optional .pt checkpoint to resume from (strict=False)")
    ap.add_argument("--val-mountain", type=str, default="", help="Optional real manga validation image #1")
    ap.add_argument("--val-dense", type=str, default="", help="Optional real manga validation image #2")
    ap.add_argument("--mine-real", type=int, default=0, help="Mine N real manga screentone crops into --real-cache and exit")
    ap.add_argument("--preview-data", type=int, default=0, help="Save N dataloader preview samples and exit")
    ap.add_argument("--preview-out", type=str, default="")
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--real-prob", type=float, default=0.40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.mine_real > 0:
        mine_real_manga_tones(Path(args.manga_dir), Path(args.real_cache), target_count=args.mine_real, seed=args.seed)
        if args.preview_data == 0:
            return

    ds = MixedScreentoneExtenderDataset(
        real_cache_dir=Path(args.real_cache) if args.real_cache else None,
        csp_path=Path(args.csp_path) if args.csp_path else None,
        crop_size=args.crop_size,
        real_prob=args.real_prob,
        length=args.steps * args.batch_size * args.grad_accum + 1000,
    )

    if args.preview_data > 0:
        out_p = Path(args.preview_out) if args.preview_out else Path(args.out_dir) / "dataloader_preview.png"
        save_dataloader_preview(ds, out_p, n=args.preview_data, seed=args.seed)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    net = LaMaTinyScreentoneNet(in_ch=3, base=64, dilations=(1, 2, 4, 1, 2, 4)).to(device)
    if args.resume:
        incompat = net.load_state_dict(torch.load(args.resume, map_location=device, weights_only=True), strict=False)
        print(f"Resumed weights from {args.resume} (missing={incompat.missing_keys}, unexpected={incompat.unexpected_keys})", flush=True)
    ema_net = copy.deepcopy(net).eval().requires_grad_(False)
    print(f"LaMaTinyScreentoneNet params: {sum(p.numel() for p in net.parameters()):,} | real cache: {len(ds.real_stems)}", flush=True)

    val_cases = build_val_cases(ds, mountain_img=args.val_mountain, dense_img=args.val_dense)
    run_validation(ema_net, val_cases, step=0, out_dir=out_dir, device=device)

    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers > 0))
    dl_iter = iter(dl)
    crit = ScreentoneInpaintLoss(crop_size=args.crop_size, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.min_lr)

    running = {"loss": 0.0, "l1": 0.0, "stats": 0.0, "hf": 0.0, "fft": 0.0}
    t0 = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            try:
                x, y = next(dl_iter)
            except StopIteration:
                dl_iter = iter(dl)
                x, y = next(dl_iter)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                pred, pred_int = net(x, return_aux=True)
            loss, st = crit(pred, y, x[:, 1:2])
            # Light auxiliary supervision keeps Path 2 anchored to the smooth intensity subspace
            y_lp = F.avg_pool2d(F.pad(y.float(), (3, 3, 3, 3), mode="reflect"), 7, stride=1)
            loss = loss + 0.15 * F.l1_loss(pred_int.float(), y_lp)
            (loss / args.grad_accum).backward()
            running["loss"] += loss.item() / args.grad_accum
            for k, v in st.items():
                running[k] += v / args.grad_accum

        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            d = min(0.995, (1.0 + step) / (10.0 + step))
            for pe, p in zip(ema_net.parameters(), net.parameters()):
                pe.mul_(d).add_(p, alpha=1.0 - d)

        if step % 100 == 0:
            it_s = 100.0 / max(time.time() - t0, 1e-5)
            print(
                f"step {step:6d}/{args.steps} | lr={sched.get_last_lr()[0]:.2e} | {it_s:.2f} step/s | "
                f"loss={running['loss']/100:.4f} (l1={running['l1']/100:.4f} st={running['stats']/100:.4f} "
                f"hf={running['hf']/100:.4f} fft={running['fft']/100:.4f})",
                flush=True,
            )
            running = {k: 0.0 for k in running}
            t0 = time.time()

        if step % args.val_every == 0 or step == args.steps:
            save_train_preview(x, pred, y, step=step, out_dir=out_dir)
            run_validation(ema_net, val_cases, step=step, out_dir=out_dir, device=device)

        if step % args.save_every == 0 or step == args.steps:
            torch.save(ema_net.state_dict(), out_dir / f"lama_screentone_step{step:06d}.pt")
            torch.save(ema_net.state_dict(), out_dir / "lama_screentone_latest.pt")


if __name__ == "__main__":
    main()
