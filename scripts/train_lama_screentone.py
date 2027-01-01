"""MangaTone (Two-Path Axial-FFT + Intensity-ViT) Screentone Inpainting Trainer.

Architecture (single source of truth in `mangatone/model.py`):
  - Path 1 (Intensity): Patch-16 2D-RoPE QK-Norm SwiGLU ViT (128d x 6) + 4-stage progressive decoder
  - Path 2 (Tone):      6x Axial FFC-ResNet (1x rfft2 + 1D Axial Complex Freq Attention + mask_pos FiLM)
  - Merger:             GroupNorm(h_tone) + 3-layer Conv3x3-SiLU head (no GroupNorm after concat)

Losses (final):
  - Masked Pixel L1 (1.0) + Complex 2D FFT (2.0)
  - Hole-weighted L2 intensity probe (--int-weight 15.0, strictly on exact synthetic gt_dens, 0 on real)
  - Optional DINOv3 4x zoomed-out patch-token perceptual chord distance (--dino-weight 0.35, synthetic + real)

3-channel input: [image_in, mask_neg, mask_pos] in [0, 1].
External screentone renderer (--csp-path) is loaded dynamically by path reference only.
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
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None

# Prevent OpenCV thread-pool deadlocks when Linux DataLoader forks worker processes
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# 1. Final Model Architecture (imported from standalone `mangatone` package)
# ---------------------------------------------------------------------------
from mangatone import MangaToneConfig, MangaToneNet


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
    """Generates infinite diverse periodic screentone fields (CSP + exact area-preserving analytic + Moire + Bayer).
    V15: full [0, 255] density range with exact fade-to-255 white plateaus, fade-to-0 black plateaus,
    dual inverted circle/diamond/hex lattices, exact quantile-LUT sin_dot, padded-canvas warps (zero mirror kinks),
    and exact clipped-expectation gt_dens."""

    def __init__(self, csp_path: str | Path | None = None, hard_mode: bool = False):
        self.hard_mode = hard_mode
        self.csp_renderer = None
        self.ToneSettings = None
        self.csp_composite = None
        # Precompute exact 256-entry empirical quantile LUT for sin_dot so gt_dens is exact to <0.2/255!
        g = np.linspace(-0.5, 0.5, 256, endpoint=False, dtype=np.float32)
        ug, vg = np.meshgrid(g, g)
        spot_grid = (0.5 * (1.0 - np.cos(2.0 * math.pi * ug) * np.cos(2.0 * math.pi * vg))).ravel()
        self._sin_lut = np.quantile(spot_grid, np.linspace(0.0, 1.0, 256)).astype(np.float32)
        if csp_path and Path(csp_path).exists():
            if str(csp_path) not in sys.path:
                sys.path.insert(0, str(csp_path))
            from screentone import ToneRenderer, ToneSettings, composite
            self.csp_renderer = ToneRenderer()
            self.ToneSettings = ToneSettings
            self.csp_composite = composite

    def _density_field(self, h: int, w: int, rng: random.Random, simple_only: bool = False) -> np.ndarray:
        """Full [0, 255] continuous density field balanced across flat/gentle real manga tones (~40%)
        AND steep fade-to-white/black, spotlights, bands, waves, and airbrush erasures (~60%)."""
        if simple_only:
            mode = rng.choices(["uniform", "gentle_ramp"], weights=[0.78, 0.22])[0]
        else:
            mode = rng.choices(
                ["uniform", "gentle_ramp", "fade_white", "fade_black", "double_band", "radial_fade", "decoupled_lin", "wave_clip", "airbrush_fade"],
                weights=[0.26, 0.14, 0.18, 0.06, 0.06, 0.10, 0.10, 0.04, 0.06],
            )[0]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        if mode == "uniform":
            r_u = rng.random()
            if r_u < 0.30:
                v = rng.uniform(205.0, 252.0)  # light / ultra-light flat halftone
            elif r_u < 0.45:
                v = rng.uniform(8.0, 60.0)     # dark / inverted white-on-black
            else:
                v = rng.uniform(60.0, 205.0)   # core mid-gray flat tone
            return np.full((h, w), v, dtype=np.float32)

        if mode in ("gentle_ramp", "fade_white", "fade_black", "double_band", "decoupled_lin"):
            # Bias toward vertical & horizontal manga gradients (55%) + arbitrary angles (45%)
            if rng.random() < 0.55:
                th = rng.choice([0.0, math.pi / 2.0, math.pi, 1.5 * math.pi]) + math.radians(rng.uniform(-8.0, 8.0))
            else:
                th = rng.uniform(0.0, 2.0 * math.pi)
            proj = (xx / max(1, w) - 0.5) * math.cos(th) + (yy / max(1, h) - 0.5) * math.sin(th)
            proj = (proj - proj.min()) / max(proj.max() - proj.min(), 1e-5)

            if mode == "gentle_ramp":
                # Subtle real-manga shading ramp (lp_rng in [8, 48] — matches real mined_gold median!)
                span = rng.uniform(8.0, 48.0)
                lo = rng.uniform(15.0, 255.0 - span)
                hi = lo + span
                if rng.random() < 0.5:
                    lo, hi = hi, lo
                return np.clip(lo + (hi - lo) * proj, 0.0, 255.0).astype(np.float32)

            if mode == "fade_white":
                # Smooth ramp hitting EXACT 255.0 pure white plateau over 15%-60% of the canvas!
                t0 = rng.uniform(-0.15, 0.42)
                t1 = rng.uniform(max(0.28, t0 + 0.20), 0.88)
                s = np.clip((proj - t0) / max(t1 - t0, 1e-4), 0.0, 1.0) ** rng.uniform(0.55, 2.2)
                lo = rng.uniform(0.0, 205.0)
                return np.clip(lo + (255.0 - lo) * s, 0.0, 255.0).astype(np.float32)
            if mode == "fade_black":
                # Smooth ramp hitting EXACT 0.0 pure black plateau (with inverted white dots transitioning to solid black!)
                t0 = rng.uniform(-0.15, 0.42)
                t1 = rng.uniform(max(0.28, t0 + 0.20), 0.88)
                s = np.clip((proj - t0) / max(t1 - t0, 1e-4), 0.0, 1.0) ** rng.uniform(0.55, 2.2)
                hi = rng.uniform(65.0, 255.0)
                return np.clip(hi * (1.0 - s), 0.0, 255.0).astype(np.float32)
            if mode == "double_band":
                # Valley/band: dark->255->dark OR 255->dark->255
                c = rng.uniform(0.30, 0.70)
                hw = rng.uniform(0.16, 0.42)
                s = np.clip(np.abs(proj - c) / hw, 0.0, 1.0) ** rng.uniform(0.7, 1.8)
                lo = rng.uniform(10.0, 185.0)
                if rng.random() < 0.5:
                    return np.clip(lo + (255.0 - lo) * s, 0.0, 255.0).astype(np.float32)
                return np.clip(255.0 - (255.0 - lo) * s, 0.0, 255.0).astype(np.float32)
            # decoupled_lin: includes light->white (175->255), dark->mid (0->110), and shallow partial-panel ramps
            lo = rng.uniform(0.0, 230.0)
            hi = rng.uniform(min(255.0, lo + 18.0), 255.0)
            if rng.random() < 0.5:
                lo, hi = hi, lo
            return np.clip(lo + (hi - lo) * (proj ** rng.choice([0.65, 1.0, 1.0, 1.5])), 0.0, 255.0).astype(np.float32)

        if mode == "radial_fade":
            cx, cy = rng.uniform(0.05, 0.95) * w, rng.uniform(0.05, 0.95) * h
            r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            r /= max(r.max(), 1e-5)
            r0 = rng.uniform(0.0, 0.35)
            r1 = rng.uniform(max(0.28, r0 + 0.18), 0.90)
            t = np.clip((r - r0) / max(r1 - r0, 1e-4), 0.0, 1.0)
            s = t * t * (3.0 - 2.0 * t)  # smoothstep -> exact plateaus at r <= r0 and r >= r1!
            if rng.random() < 0.72:
                # Pure-white spotlight (inside or outside)
                lo = rng.uniform(10.0, 195.0)
                return np.clip((255.0 - (255.0 - lo) * s) if rng.random() < 0.55 else (lo + (255.0 - lo) * s), 0.0, 255.0).astype(np.float32)
            # Pure-black vignette
            hi = rng.uniform(80.0, 255.0)
            return np.clip((hi * s) if rng.random() < 0.5 else (hi * (1.0 - s)), 0.0, 255.0).astype(np.float32)

        if mode == "wave_clip":
            f1, f2 = rng.uniform(0.5, 2.0) * math.pi / max(1, w), rng.uniform(0.5, 2.0) * math.pi / max(1, h)
            w_val = 0.5 + 0.5 * np.sin(xx * f1 + rng.uniform(0, 6.28)) * np.cos(yy * f2 + rng.uniform(0, 6.28))
            lo = rng.uniform(15.0, 170.0)
            hi = rng.uniform(225.0, 310.0)  # >255 clips smoothly into pure-white 255 cloud pools!
            return np.clip(lo + (hi - lo) * w_val, 0.0, 255.0).astype(np.float32)

        # airbrush_fade: base tone smoothly airbrush-erased to exact 255.0 in 1-3 soft blobs!
        base = np.full((h, w), rng.uniform(30.0, 195.0), dtype=np.float32)
        if rng.random() < 0.5:
            base = np.clip(base + rng.uniform(-70.0, 70.0) * (yy / max(1, h) - 0.5), 10.0, 235.0)
        am = np.zeros((h, w), dtype=np.float32)
        for _ in range(rng.randint(1, 3)):
            cx, cy = rng.uniform(0.0, w), rng.uniform(0.0, h)
            rad = rng.uniform(min(h, w) * 0.14, min(h, w) * 0.42)
            d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            t = np.clip((d - rad * 0.45) / max(1.0, rad * 0.65), 0.0, 1.0)
            am = np.maximum(am, 1.0 - (t * t * (3.0 - 2.0 * t)))
        return np.clip(base * (1.0 - am) + 255.0 * am, 0.0, 255.0).astype(np.float32)

    def _sample_pitch(self, rng: random.Random) -> float:
        r = rng.random()
        if r < 0.14:
            return rng.uniform(1.35, 1.95)  # ultra-fine web-scan
        if r < 0.60:
            return rng.uniform(1.95, 3.60)  # core real manga sweet spot (matches mined_gold q10..q90!)
        if r < 0.84:
            return rng.uniform(3.60, 6.80)  # medium manga screentones
        if r < 0.95:
            return rng.uniform(6.80, 12.0)  # coarse
        return rng.uniform(12.0, 19.0)      # zoomed-in / very coarse tones

    def _render_analytic(self, dens_f32: np.ndarray, rng: random.Random, allow_noise: bool = False) -> np.ndarray:
        """General non-CSP screentone with exact area-preserving dual circle/diamond/hex/sin_dot.
        When `allow_noise=True` (strictly for FOREIGN/distractor zones outside mask_neg!), may emit
        broadband sand/stipple so the FFT attention learns to filter out noisy clutter in other regions."""
        h, w = dens_f32.shape
        if allow_noise and rng.random() < 0.10:
            np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
            sc_n = rng.choice([1, 2])
            gh, gw = max(8, h // sc_n), max(8, w // sc_n)
            noise = np_rng.random((gh, gw), dtype=np.float32)
            if sc_n > 1:
                noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_NEAREST)
            return np.where((dens_f32 / 255.0) > noise, 255.0, 0.0).astype(np.float32)

        shape = rng.choices(
            ["circle", "hex_circle", "diamond", "square", "line", "sin_dot", "cross", "ornamental"],
            weights=[0.26, 0.14, 0.12, 0.09, 0.13, 0.11, 0.07, 0.08],
        )[0]

        sc = rng.choices([1, 2, 4], weights=[0.22, 0.38, 0.40])[0]
        hh, ww = h * sc, w * sc
        d_hi = (dens_f32 if sc == 1 else cv2.resize(dens_f32, (ww, hh), interpolation=cv2.INTER_LINEAR)) / 255.0
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)

        px = self._sample_pitch(rng) * sc
        py = px * (0.8660254 if shape == "hex_circle" else rng.uniform(0.86, 1.16))
        th = math.radians(rng.uniform(0.0, 180.0))
        ox, oy = rng.uniform(0, px), rng.uniform(0, py)

        xr = xx * math.cos(th) + yy * math.sin(th) + ox
        yr = -xx * math.sin(th) + yy * math.cos(th) + oy
        if shape == "hex_circle":
            row_idx = np.floor(yr / py)
            u = ((xr / px + 0.5 * (row_idx % 2.0)) % 1.0) - 0.5
            v = ((yr / py) % 1.0) - 0.5
        else:
            shear = rng.uniform(-0.15, 0.15) if rng.random() < 0.30 else 0.0
            u = (xr / px) % 1.0 - 0.5
            v = ((yr + shear * xr) / py) % 1.0 - 0.5

        cov = np.clip(1.0 - d_hi, 0.0, 1.0)
        if shape in ("circle", "hex_circle"):
            # Exact dual dot screening: cov <= 0.5 -> black dots on white; cov > 0.5 -> INVERTED white dots on solid black!
            r_blk = np.sqrt(np.clip(cov / math.pi, 0.0, 0.25))
            r_wht = np.sqrt(np.clip((1.0 - cov) / math.pi, 0.0, 0.25))
            u2 = ((u + 1.0) % 1.0) - 0.5
            v2 = ((v + 1.0) % 1.0) - 0.5
            is_blk = np.where(cov <= 0.5, (u * u + v * v) < (r_blk * r_blk), (u2 * u2 + v2 * v2) >= (r_wht * r_wht))
            out_hi = np.where(is_blk, 0.0, 255.0).astype(np.float32)
        elif shape == "square":
            out_hi = np.where(np.maximum(np.abs(u), np.abs(v)) * 2.0 < np.sqrt(cov), 0.0, 255.0).astype(np.float32)
        elif shape == "diamond":
            # Exact dual diamond: exact coverage across entire [0, 1]!
            u2 = ((u + 1.0) % 1.0) - 0.5
            v2 = ((v + 1.0) % 1.0) - 0.5
            is_blk = np.where(
                cov <= 0.5,
                (np.abs(u) + np.abs(v)) < np.sqrt(np.clip(0.5 * cov, 0.0, 0.25)),
                (np.abs(u2) + np.abs(v2)) >= np.sqrt(np.clip(0.5 * (1.0 - cov), 0.0, 0.25)),
            )
            out_hi = np.where(is_blk, 0.0, 255.0).astype(np.float32)
        elif shape == "line":
            out_hi = np.where(np.abs(u) * 2.0 < cov, 0.0, 255.0).astype(np.float32)
        elif shape == "cross":
            out_hi = np.where(np.minimum(np.abs(u), np.abs(v)) * 2.0 < (1.0 - np.sqrt(np.clip(d_hi, 0.0, 1.0))), 0.0, 255.0).astype(np.float32)
        elif shape == "ornamental":
            # Multi-harmonic periodic fabric / houndstooth / tartan / checker weave with exact empirical quantile LUT!
            sub_o = rng.choice(["houndstooth", "tartan", "weave"])
            u01 = u + 0.5
            v01 = v + 0.5
            if sub_o == "houndstooth":
                # Classic 2-harmonic diagonal-stepped houndstooth spot function
                spot = (
                    0.45 * np.cos(2.0 * math.pi * u01) * np.cos(2.0 * math.pi * v01)
                    + 0.35 * np.sin(2.0 * math.pi * (u01 + v01))
                    + 0.20 * np.cos(4.0 * math.pi * (u01 - v01))
                )
            elif sub_o == "tartan":
                spot = (
                    0.40 * np.cos(2.0 * math.pi * u01)
                    + 0.40 * np.cos(2.0 * math.pi * v01)
                    + 0.25 * np.cos(4.0 * math.pi * u01) * np.cos(4.0 * math.pi * v01)
                )
            else:
                spot = (
                    0.50 * np.cos(2.0 * math.pi * (u01 + v01))
                    + 0.30 * np.cos(4.0 * math.pi * u01)
                    - 0.30 * np.cos(4.0 * math.pi * v01)
                )
            # Fast 256-entry exact quantile LUT on a 32x32 unit cell so gt_dens is exact to <0.3/255!
            g = np.linspace(0.0, 1.0, 32, endpoint=False, dtype=np.float32)
            ug, vg = np.meshgrid(g, g)
            if sub_o == "houndstooth":
                sg = 0.45 * np.cos(2.0 * math.pi * ug) * np.cos(2.0 * math.pi * vg) + 0.35 * np.sin(2.0 * math.pi * (ug + vg)) + 0.20 * np.cos(4.0 * math.pi * (ug - vg))
            elif sub_o == "tartan":
                sg = 0.40 * np.cos(2.0 * math.pi * ug) + 0.40 * np.cos(2.0 * math.pi * vg) + 0.25 * np.cos(4.0 * math.pi * ug) * np.cos(4.0 * math.pi * vg)
            else:
                sg = 0.50 * np.cos(2.0 * math.pi * (ug + vg)) + 0.30 * np.cos(4.0 * math.pi * ug) - 0.30 * np.cos(4.0 * math.pi * vg)
            lut_o = np.quantile(sg.ravel(), np.linspace(0.0, 1.0, 256)).astype(np.float32)
            thr = lut_o[np.clip((cov * 255.0).round().astype(np.int32), 0, 255)]
            out_hi = np.where(spot < thr, 0.0, 255.0).astype(np.float32)
        else:
            # Exact quantile-LUT sin_dot -> gt_dens exact to <0.2/255 across [0, 255]!
            spot = 0.5 * (1.0 - np.cos(2.0 * math.pi * u) * np.cos(2.0 * math.pi * v))
            lut_idx = np.clip((cov * 255.0).round().astype(np.int32), 0, 255)
            thr = self._sin_lut[lut_idx]
            out_hi = np.where(spot < thr, 0.0, 255.0).astype(np.float32)
        # Enforce exact pure white (255) / pure black (0) at exact density endpoints
        out_hi = np.where(d_hi >= 0.999, 255.0, np.where(d_hi <= 0.001, 0.0, out_hi))
        return out_hi if sc == 1 else cv2.resize(out_hi, (w, h), interpolation=cv2.INTER_AREA)

    def _render_csp(self, dens_f32: np.ndarray, rng: random.Random, allow_noise: bool = False) -> np.ndarray:
        h, w = dens_f32.shape
        d_u8 = np.clip(dens_f32, 0, 255).round().astype(np.uint8)
        pitch = self._sample_pitch(rng)
        ang = rng.choice([45, 45, 45, 0, 15, 30, 60, 75, rng.randint(0, 89)])
        if allow_noise and rng.random() < 0.16:
            pat = 7  # CSP noise/sand pattern strictly as foreign FFT distractor!
        elif self.hard_mode:
            pat = rng.choices([1, 2, 3, 4, 5, 6], weights=[0.36, 0.15, 0.15, 0.19, 0.08, 0.07])[0]
        else:
            pat = rng.choice([1, 1, 1, 2, 3, 4, 5, 6])
        off = (rng.uniform(0, 16), rng.uniform(0, 16))
        # Decouple supersampling from pitch=4.0 cutoff while keeping CSP dpi <= 1200.0!
        if pat == 7 or pitch >= 10.0:
            sc_super = 1.0
        elif pitch < 4.0:
            sc_super = 10.0 / max(pitch, 1.3)
        else:
            sc_super = 1.0 if rng.random() < 0.55 else min(2.0, 18.0 / pitch)
        if sc_super <= 1.01:
            eff_dpi = min(1200.0, max(60.0, 60.0 * pitch))
            s = self.ToneSettings(pattern=pat, density_mode="image", frequency=60.0, dpi=eff_dpi, angle=ang, offset=off, zoom=1.0, style=1, encoding="gray", binary_output=False)
            try:
                planes = self.csp_renderer.render(s, (h, w), color=d_u8)
            except ValueError:
                try:
                    s = self.ToneSettings(pattern=1, density_mode="image", frequency=60.0, dpi=min(900.0, eff_dpi), angle=ang, offset=off, zoom=1.0, style=1, encoding="gray", binary_output=False)
                    planes = self.csp_renderer.render(s, (h, w), color=d_u8)
                except ValueError:
                    return self._render_analytic(dens_f32, rng)
            return self.csp_composite(planes, backdrop=255, mode="normal", opacity=256)[:, :, 0].astype(np.float32)

        hh, ww = max(16, int(round(h * sc_super))), max(16, int(round(w * sc_super)))
        d_hi = cv2.resize(d_u8, (ww, hh), interpolation=cv2.INTER_LINEAR)
        eff_dpi = min(1200.0, max(60.0, 60.0 * pitch * sc_super))
        s = self.ToneSettings(pattern=pat, density_mode="image", frequency=60.0, dpi=eff_dpi, angle=ang, offset=(off[0] * sc_super, off[1] * sc_super), zoom=1.0, style=1, encoding="gray", binary_output=False)
        try:
            planes = self.csp_renderer.render(s, (hh, ww), color=d_hi)
        except ValueError:
            try:
                s = self.ToneSettings(pattern=1, density_mode="image", frequency=60.0, dpi=min(900.0, eff_dpi), angle=ang, offset=(off[0] * sc_super, off[1] * sc_super), zoom=1.0, style=1, encoding="gray", binary_output=False)
                planes = self.csp_renderer.render(s, (hh, ww), color=d_hi)
            except ValueError:
                return self._render_analytic(dens_f32, rng)
        hi = self.csp_composite(planes, backdrop=255, mode="normal", opacity=256)[:, :, 0].astype(np.float32)
        return cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA)

    def _render_bayer(self, dens_f32: np.ndarray, rng: random.Random) -> np.ndarray:
        h, w = dens_f32.shape
        mat = rng.choice([BAYER_4, BAYER_8, BAYER_16])
        n = mat.shape[0]
        ox, oy = rng.randint(0, n - 1), rng.randint(0, n - 1)
        tiled = np.tile(np.roll(np.roll(mat, oy, 0), ox, 1), (h // n + 2, w // n + 2))[:h, :w]
        out = np.where((dens_f32 / 255.0) > tiled, 255.0, 0.0).astype(np.float32)
        return np.where(dens_f32 >= 254.7, 255.0, np.where(dens_f32 <= 0.3, 0.0, out))

    def _render_one(self, h: int, w: int, rng: random.Random, allow_noise: bool = False, simple_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
        dens = self._density_field(h, w, rng, simple_only=simple_only)
        r = rng.random()
        p_csp, p_an, p_moi = (0.50, 0.80, 0.95) if self.hard_mode else (0.45, 0.78, 0.92)
        if r < p_csp and self.csp_renderer is not None:
            img = self._render_csp(dens, rng, allow_noise=allow_noise)
        elif r < p_an:
            img = self._render_analytic(dens, rng, allow_noise=allow_noise)
        elif r < p_moi:
            d1 = self._density_field(h, w, rng, simple_only=simple_only)
            d2 = self._density_field(h, w, rng, simple_only=simple_only)
            t1 = self._render_csp(d1, rng, allow_noise=False) if (self.csp_renderer and rng.random() < 0.5) else self._render_analytic(d1, rng, allow_noise=False)
            t2 = self._render_analytic(d2, rng, allow_noise=False)
            img = (t1 * t2) / 255.0
            dens = (d1 * d2) / 255.0
        else:
            img = self._render_bayer(dens, rng)
        return img, dens

    def sample_field_with_density(
        self, h: int, w: int, rng: random.Random, allow_noise: bool = False, apply_scan: bool = True, simple_only: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns (halftone_img, exact_gt_density) in [0, 255] with zero-mirror-kink warps & exact clipped expectation.
        Set `allow_noise=True` ONLY for foreign/distractor regions outside mask_neg (CSP pat=7 / sand clutter).
        Set `apply_scan=False` when the scene composer applies empirical degradation once at scene level."""
        do_warp = rng.random() < (0.40 if self.hard_mode else 0.32)
        if do_warp:
            rot = rng.uniform(-35.0, 35.0)
            sc = rng.uniform(0.75, 1.35)
            pad = int(math.ceil(max(h, w) * 1.45 / min(sc, 1.0)))
            pad = min(pad, max(h, w) * 2)
            big, big_d = self._render_one(pad, pad, rng, allow_noise=allow_noise, simple_only=simple_only)
            M = cv2.getRotationMatrix2D((pad / 2.0, pad / 2.0), rot, sc)
            flags = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
            warped = cv2.warpAffine(big, M, (pad, pad), flags=flags, borderMode=cv2.BORDER_REPLICATE)
            warped_d = cv2.warpAffine(big_d, M, (pad, pad), flags=flags, borderMode=cv2.BORDER_REPLICATE)
            pt, pl = (pad - h) // 2, (pad - w) // 2
            img = warped[pt : pt + h, pl : pl + w]
            dens = warped_d[pt : pt + h, pl : pl + w]
        else:
            img, dens = self._render_one(h, w, rng, allow_noise=allow_noise, simple_only=simple_only)

        # Exact Clip Studio Paint tone-layer opacity & shaded-paper compositing (runs ALWAYS, independent of scan blur!).
        # Matches real mined_gold contrast distribution while keeping gt_dens MATHEMATICALLY EXACT!
        if rng.random() < 0.56:
            if rng.random() < 0.62:
                # Reduced-opacity gray dots on white/near-white paper (e.g. [159..255] or [211..244]!)
                hi = 255.0 if rng.random() < 0.58 else rng.uniform(232.0, 254.0)
                lo = rng.uniform(145.0, min(215.0, hi - 22.0)) if rng.random() < 0.30 else rng.uniform(28.0, 160.0)
            else:
                # Tone over shaded/gray paper (p95 < 235)
                hi = rng.uniform(172.0, 236.0)
                lo = rng.uniform(0.0, max(10.0, hi - 42.0))
            scale = (hi - lo) / 255.0
            img = lo + img * scale
            dens = lo + dens * scale

        if not apply_scan:
            return np.clip(img, 0.0, 255.0), np.clip(dens, 0.0, 255.0)

        # Realistic scan degradation (keeps pure-white 255 / pure-black 0 exact unless affine gain/bias shifts!)
        p_blur = 0.28 if self.hard_mode else 0.55
        p_gain = 0.28 if self.hard_mode else 0.45
        p_jpg = 0.25 if self.hard_mode else 0.40
        if rng.random() < p_blur:
            sig = rng.uniform(0.18, 0.85)
            img = cv2.GaussianBlur(img, (0, 0), sig)
        if rng.random() < p_gain:
            if rng.random() < 0.25:
                gain = rng.uniform(0.30, 0.75)
                bias = rng.uniform(40.0, 160.0)
            else:
                gain = rng.uniform(0.85, 1.06)
                bias = rng.uniform(-8.0, 20.0)
            img = np.clip(img * gain + bias, 0.0, 255.0)
            # Exact expected value of clipped binary halftone: (d/255)*clip(255*g+b) + (1-d/255)*clip(b)!
            v_w = max(0.0, min(255.0, 255.0 * gain + bias))
            v_b = max(0.0, min(255.0, bias))
            p_w = np.clip(dens / 255.0, 0.0, 1.0)
            dens = p_w * v_w + (1.0 - p_w) * v_b
        if rng.random() < p_jpg:
            ok, buf = cv2.imencode(".jpg", img.round().astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(52, 95)])
            if ok:
                img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        return np.clip(img, 0.0, 255.0), np.clip(dens, 0.0, 255.0)

    def sample_field(self, h: int, w: int, rng: random.Random) -> np.ndarray:
        img, _ = self.sample_field_with_density(h, w, rng)
        return img


# ---------------------------------------------------------------------------
# 3. Real-Manga Screentone Miner (DINOv3 L3+L6 -> PCA12 -> DPGMM -> Close/Erode -> FFT SNR)
# ---------------------------------------------------------------------------
def fft_periodicity_score(gray_f32: np.ndarray, mask_u8: np.ndarray) -> float:
    """Border-immune, radial-ridge-rejecting 2D isolated Dirac-spike periodicity score.
    Rejects black-white panel borders, straight gutters, solid black hair, and lineart by:
      1. Enforcing 16x16 interior tile stationarity (>=80% of full tiles have micro-texture & non-solid gray).
      2. Soft-feathering the mask interior so mask edges never create FFT sinc ridges.
      3. Requiring an ISOLATED 2D Dirac spike (both annular-ring SNR >= 35 AND radial-ray SNR >= 12,
         so continuous 1/f ridges from straight panel frames/gutters score 0)."""
    if int(mask_u8.sum()) < 4096:
        return 0.0
    H, W = gray_f32.shape[:2]
    m_bin = (mask_u8 > 0).astype(np.uint8)

    # 1. Tile-level spatial stationarity inside mask (kills black+white panel borders & gutters immediately!)
    lp_loc = cv2.GaussianBlur(gray_f32, (0, 0), 3.0)
    hp_loc = gray_f32 - lp_loc
    gh, gw = H // 16, W // 16
    if gh < 4 or gw < 4:
        return 0.0
    m_tiles = m_bin[: gh * 16, : gw * 16].reshape(gh, 16, gw, 16).mean(axis=(1, 3))
    hp_tiles = hp_loc[: gh * 16, : gw * 16].reshape(gh, 16, gw, 16).std(axis=(1, 3))
    mu_tiles = lp_loc[: gh * 16, : gw * 16].reshape(gh, 16, gw, 16).mean(axis=(1, 3))
    interior_t = m_tiles >= 0.70
    if int(interior_t.sum()) < 14:
        return 0.0
    t_hp = hp_tiles[interior_t]
    t_mu = mu_tiles[interior_t]
    good_t = (t_hp >= 6.5) & (t_mu >= 28.0) & (t_mu <= 242.0)
    if float(good_t.mean()) < 0.80:
        return 0.0
    if float(t_hp.std() / max(float(t_hp.mean()), 1e-4)) > 0.58:
        return 0.0

    # 2. Crop to dense mask interior & apply soft-feathered window (zero mask-edge FFT ringing!)
    ys, xs = np.where(m_bin > 0)
    bh, bw = int(ys.max()) - int(ys.min()) + 1, int(xs.max()) - int(xs.min()) + 1
    if min(bh, bw) < 64:
        return 0.0
    side = min(256, max(96, min(bh, bw)))
    cy_m, cx_m = int(np.median(ys)), int(np.median(xs))
    ry0 = max(0, min(H - side, cy_m - side // 2))
    rx0 = max(0, min(W - side, cx_m - side // 2))
    sub_m = m_bin[ry0 : ry0 + side, rx0 : rx0 + side]
    if int(sub_m.sum()) < int(side * side * 0.25):
        return 0.0
    sub_hp = hp_loc[ry0 : ry0 + side, rx0 : rx0 + side]
    m_er = cv2.erode(sub_m, np.ones((5, 5), np.uint8)).astype(np.float32)
    w_m = cv2.GaussianBlur(m_er, (9, 9), 2.5)
    hann = np.hanning(side).astype(np.float32)
    win = w_m * (hann[:, None] * hann[None, :])
    if float(win.sum()) < 256.0:
        return 0.0

    F = np.fft.fftshift(np.fft.fft2(sub_hp * win))
    P = F.real ** 2 + F.imag ** 2
    cy = cx = side // 2
    yy, xx = np.mgrid[0:side, 0:side]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    r_min = max(6.0, float(side) / 14.0)
    r_max = float(side) * 0.48
    P_half = np.where((rr >= r_min) & (rr <= r_max), P, 0.0)
    P_half[cy + 1 :, :] = 0.0
    P_half[cy, : cx + 1] = 0.0

    P_work = P_half.copy()
    best_score = 0.0
    for _ in range(4):
        idx = int(np.argmax(P_work))
        py, px = divmod(idx, side)
        val = float(P_work[py, px])
        if val <= 0.0:
            break
        P_work[max(0, py - 4) : min(side, py + 5), max(0, px - 4) : min(side, px + 5)] = 0.0
        dy, dx = float(py - cy), float(px - cx)
        r_pk = math.hypot(dx, dy)
        if r_pk < r_min:
            continue

        ring = (
            (np.abs(rr - r_pk) <= 2.5)
            & ((np.abs(xx - px) > 4) | (np.abs(yy - py) > 4))
            & ((np.abs(xx - (side - 1 - px)) > 4) | (np.abs(yy - (side - 1 - py)) > 4))
        )
        if not ring.any():
            continue
        ring_snr = val / (float(np.median(P[ring])) + 1e-8)

        ux, uy = dx / r_pk, dy / r_pk
        ray_vals = []
        for dr in (-10, -8, -6, 6, 8, 10):
            r2 = r_pk + dr
            if r_min <= r2 <= r_max:
                qx, qy = int(round(cx + ux * r2)), int(round(cy + uy * r2))
                if 0 <= qx < side and 0 <= qy < side:
                    ray_vals.append(float(P[qy, qx]))
        if len(ray_vals) < 2:
            continue
        ray_snr = val / (float(np.median(ray_vals)) + 1e-8)

        if ring_snr >= 55.0 and ray_snr >= 18.0:
            best_score = max(best_score, min(ring_snr, ray_snr * 3.0))
    return best_score


def _verify_homog_spectral(gray: np.ndarray, comp: np.ndarray, comp_in: np.ndarray) -> bool:
    """Verify spectral concentration (kills broadband sand/watercolor) AND multi-patch spatial homogeneity
    (kills converging radial speedlines & multi-texture merges)."""
    H, W = gray.shape[:2]
    hp3 = gray - cv2.GaussianBlur(gray, (0, 0), 3.0)
    ys, xs = np.where(comp_in)
    if len(ys) < 1000:
        return False
    side = 96

    def _pk(cy: int, cx: int):
        y0, x0 = max(0, min(H - side, cy - side // 2)), max(0, min(W - side, cx - side // 2))
        sm = comp[y0 : y0 + side, x0 : x0 + side].astype(np.float32)
        if float(sm.mean()) < 0.40:
            return None
        win = cv2.GaussianBlur(sm, (9, 9), 2.5) * (np.hanning(side)[:, None] * np.hanning(side)[None, :])
        if float(win.sum()) < 400.0:
            return None
        F = np.fft.fftshift(np.fft.fft2(hp3[y0 : y0 + side, x0 : x0 + side] * win))
        P = F.real ** 2 + F.imag ** 2
        c = side // 2
        yy, xx = np.mgrid[0:side, 0:side]
        rr = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
        band = (rr >= max(6.0, side / 14.0)) & (rr <= side * 0.48)
        P_b = np.where(band, P, 0.0)
        tot_e = float(P_b.sum()) + 1e-8
        P_w = P_b.copy()
        P_w[c + 1 :, :] = 0.0
        P_w[c, : c + 1] = 0.0
        pk_e, fx0, fy0 = 0.0, 0.0, 0.0
        for pi in range(6):
            idx = int(np.argmax(P_w))
            py, px = divmod(idx, side)
            if float(P_w[py, px]) <= 0.0:
                break
            ya, yb, xa, xb = max(0, py - 2), min(side, py + 3), max(0, px - 2), min(side, px + 3)
            sub = P_b[ya:yb, xa:xb]
            pk_e += float(sub.sum()) * 2.0
            if pi == 0:
                sy, sx = np.mgrid[ya:yb, xa:xb]
                ss = float(sub.sum()) + 1e-8
                fy0, fx0 = float((sy * sub).sum() / ss) - c, float((sx * sub).sum() / ss) - c
            P_w[max(0, py - 4) : min(side, py + 5), max(0, px - 4) : min(side, px + 5)] = 0.0
        bv = P[band]
        flat = math.exp(float(np.mean(np.log(bv + 1e-6)))) / (float(np.mean(bv)) + 1e-6)
        return fx0, fy0, pk_e / tot_e, flat

    cy0, cx0 = int(np.median(ys)), int(np.median(xs))
    p0 = _pk(cy0, cx0)
    if p0 is None or p0[2] < 0.30 or p0[3] > 0.11:
        return False
    d2 = (ys - cy0) ** 2 + (xs - cx0) ** 2
    p_idx = np.argsort(d2)[int(len(d2) * 0.80)]
    cy1, cx1 = int(ys[p_idx]), int(xs[p_idx])
    if math.hypot(cy1 - cy0, cx1 - cx0) >= 36.0:
        p1 = _pk(cy1, cx1)
        if p1 is not None:
            if p1[2] < 0.24 or p1[3] > 0.13:
                return False
            d_same = min(math.hypot(p0[0] - p1[0], p0[1] - p1[1]), math.hypot(p0[0] + p1[0], p0[1] + p1[1]))
            d_rot = min(math.hypot(p0[0] + p1[1], p0[1] - p1[0]), math.hypot(p0[0] - p1[1], p0[1] + p1[0]))
            if min(d_same, d_rot) > 2.6:
                return False
    return True


def mine_real_manga_tones(
    manga_dir: Path,
    out_cache_dir: Path,
    target_count: int = 2000,
    crop_size: int = 640,
    device: str = "cuda",
    use_erika: bool = True,
    seed: int = 42,
):
    """Auto-mine clean, multi-series real-manga screentone (orig, lineart, tone_mask) triplets.
    Upgraded V15.5 miner:
      - Default 640x640 crops (supports 512x512, 512x384, 384x512, 640x384 multi-res training!)
      - Stratified round-robin across ALL series for balanced style/mangaka coverage
      - Captures both crisp binary AND soft-gray / gradient-fading / dark-inverted real tones (SNR >= 65)
      - Unions nearby components of the same tone cluster for larger, cleaner tone regions."""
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
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_blk = np.ones((5, 5), np.uint8)
    k_wht = np.ones((7, 7), np.uint8)

    print(f"Mining up to {target_count} CLEAN real manga screentone crops ({crop_size}x{crop_size}) across {len(manga_dirs)} series -> {out_cache_dir}...", flush=True)
    t0 = time.time()
    while idx_out < target_count:
        rng.shuffle(manga_dirs)
        for md in manga_dirs:
            if idx_out >= target_count:
                break
            pages = sorted([p for p in md.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
            if len(pages) < 8:
                continue
            pool = pages[3:-3] if len(pages) > 10 else pages
            p = rng.choice(pool)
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

            # Fast pixel-level pre-gate: exclude solid black hair/frames AND solid white gutters/bubbles!
            solid_blk = cv2.erode((gray < 28.0).astype(np.uint8), k_blk) > 0
            solid_wht = cv2.erode((gray > 245.0).astype(np.uint8), k_wht) > 0
            hp5 = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 2.0))
            hp_loc = cv2.GaussianBlur(hp5, (11, 11), 0)
            pix_tone = ((hp_loc > 5.8) & (~solid_blk) & (~solid_wht)).astype(np.uint8)
            if float(pix_tone.mean()) < 0.04:
                continue

            dense_pred, mean_ch, _ = df.predict(torch.from_numpy(gray).to(device))
            if mean_ch < 0.06:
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
                n_components=k, covariance_type="full", reg_covar=1e-3, means_init=km.cluster_centers_, random_state=42
            ).fit_predict(Z).reshape(gh, gw)

            # Evaluate each CONNECTED component strictly clipped to pixel-level `pix_tone` (never jumps panel borders/gutters!)
            valid_components = []
            min_cc_area = max(12000, int(crop_size * crop_size * 0.035))
            for c_id in range(k):
                cm32 = (labels == c_id)
                if cm32.sum() < 16:
                    continue
                cm_full = cv2.resize(cm32.astype(np.uint8), (crop_size, crop_size), interpolation=cv2.INTER_NEAREST)
                cm_clean = (cm_full & pix_tone).astype(np.uint8)
                cm_clean = cv2.morphologyEx(cm_clean, cv2.MORPH_OPEN, k_open)
                cm_clean = cv2.morphologyEx(cm_clean, cv2.MORPH_CLOSE, k_close_small)
                cm_clean[solid_blk | solid_wht] = 0
                num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(cm_clean, connectivity=8)
                for cc_i in range(1, num_cc):
                    area_i = int(cc_stats[cc_i, cv2.CC_STAT_AREA])
                    if area_i < min_cc_area or area_i > int(crop_size * crop_size * 0.72):
                        continue
                    comp = (cc_labels == cc_i).astype(np.uint8)
                    comp32 = cv2.resize(comp, (gw, gh), interpolation=cv2.INTER_AREA) > 0.5
                    if not comp32.any():
                        continue
                    if float(tone_prob_32[comp32].mean()) < 0.35:
                        continue
                    score = fft_periodicity_score(gray, comp)
                    if score >= 60.0:
                        valid_components.append((score * float(area_i), comp))

            if not valid_components:
                continue

            # Keep ONLY the SINGLE cleanest connected periodic screentone component (never merge across panels!)
            valid_components.sort(key=lambda t: t[0], reverse=True)
            best_mask = valid_components[0][1]

            # Extract real Erika lineart BEFORE final acceptance so heavy character faces / lineart never pollute cache!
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

            # Gate 2-4 strict post-verification on best_mask: low Erika ink (<=5.5%), smooth interior LP,
            # high spectral concentration (top6 >= 0.30, flatness <= 0.11), and multi-patch FFT homogeneity!
            if float((line_u8[best_mask > 0] < 200).mean()) > 0.055:
                continue
            lp5 = cv2.GaussianBlur(gray, (0, 0), 5.0)
            gmag = np.sqrt(cv2.Sobel(lp5, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(lp5, cv2.CV_32F, 0, 1, ksize=3) ** 2)
            step_cut = cv2.dilate((gmag > 26.0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            bm_clean = (best_mask > 0) & (~step_cut)
            bm_u8 = cv2.morphologyEx(bm_clean.astype(np.uint8), cv2.MORPH_OPEN, k_open)
            num_c2, cl2, cs2, _ = cv2.connectedComponentsWithStats(bm_u8, connectivity=8)
            if num_c2 <= 1:
                continue
            bi2 = 1 + int(np.argmax(cs2[1:, cv2.CC_STAT_AREA]))
            if int(cs2[bi2, cv2.CC_STAT_AREA]) < min_cc_area:
                continue
            best_mask = (cl2 == bi2).astype(np.uint8)
            bm_in = cv2.erode(best_mask, np.ones((15, 15), np.uint8)) > 0
            if int(bm_in.sum()) < 2500 or float(np.percentile(gmag[bm_in], 90)) > 19.0 or float(np.percentile(gmag[bm_in], 98)) > 42.0:
                continue
            if not _verify_homog_spectral(gray, best_mask, bm_in):
                continue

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
    """Return white canvas (255) with black drafted manga ink strokes (0) — straight, curved, and hair-like contours."""
    canvas = np.full((h, w), 255, dtype=np.uint8)
    for _ in range(rng.randint(2, 7)):
        r = rng.random()
        lw = rng.randint(1, 3)
        if r < 0.35:
            p1 = (rng.randint(0, w - 1), rng.randint(0, h - 1))
            p2 = (rng.randint(0, w - 1), rng.randint(0, h - 1))
            cv2.line(canvas, p1, p2, 0, lw, lineType=cv2.LINE_AA)
        elif r < 0.70:
            cx, cy = rng.randint(0, w - 1), rng.randint(0, h - 1)
            rx, ry = rng.randint(15, w // 2), rng.randint(15, h // 2)
            a0 = rng.randint(0, 220)
            cv2.ellipse(canvas, (cx, cy), (rx, ry), rng.randint(0, 180), a0, a0 + rng.randint(70, 220), 0, lw, lineType=cv2.LINE_AA)
        else:
            # Smooth multi-segment curved ink contour (hair strand / clothing fold)
            x, y = float(rng.randint(0, w - 1)), float(rng.randint(0, h - 1))
            ang = rng.uniform(0.0, 2.0 * math.pi)
            pts = [(int(x), int(y))]
            for _ in range(rng.randint(3, 6)):
                ang += rng.uniform(-0.85, 0.85)
                step = rng.uniform(min(h, w) * 0.08, min(h, w) * 0.22)
                x = max(0.0, min(w - 1.0, x + math.cos(ang) * step))
                y = max(0.0, min(h - 1.0, y + math.sin(ang) * step))
                pts.append((int(x), int(y)))
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, 0, lw, lineType=cv2.LINE_AA)
    return canvas


def _human_brush_mask(
    h: int,
    w: int,
    rng: random.Random,
    target_cov: float,
    max_cov: float,
    seed_mask: np.ndarray | None = None,
    min_w: int = 16,
    max_w: int | None = None,
    max_strokes: int = 14,
) -> np.ndarray:
    """Freeform artist brush strokes with curved joints & rounded caps (adapted from manga_lineart pipeline)."""
    canvas = Image.new("L", (w, h), 0)
    seed_ys, seed_xs = (np.where(seed_mask > 0) if seed_mask is not None else (None, None))
    has_seed = seed_ys is not None and len(seed_ys) > 0
    area_denom = float(max(1, int(seed_mask.sum()))) if seed_mask is not None else float(h * w)
    mw = max_w if max_w is not None else max(min_w + 8, min(h, w) // 4)

    for _ in range(max_strokes):
        cand = canvas.copy()
        draw = ImageDraw.Draw(cand)
        n_pts = rng.randint(2, 6)
        brush_w = rng.randint(min_w, max(min_w, mw))
        rad = brush_w // 2
        if has_seed:
            k = rng.randint(0, len(seed_ys) - 1)
            x, y = int(seed_xs[k]), int(seed_ys[k])
        else:
            x, y = rng.randint(0, w - 1), rng.randint(0, h - 1)
        pts = [(x, y)]
        ang = rng.uniform(0.0, 2.0 * math.pi)
        for _ in range(n_pts - 1):
            ang += rng.uniform(-1.15, 1.15)
            step = rng.uniform(min(h, w) * 0.05, min(h, w) * 0.22)
            x = int(max(0, min(w - 1, x + math.cos(ang) * step)))
            y = int(max(0, min(h - 1, y + math.sin(ang) * step)))
            pts.append((x, y))
        if len(pts) >= 2:
            draw.line(pts, fill=255, width=brush_w, joint="curve")
        for px, py in pts:
            draw.ellipse((px - rad, py - rad, px + rad, py + rad), fill=255)
        arr = np.asarray(cand, dtype=np.uint8) > 127
        if seed_mask is not None:
            arr = arr & (seed_mask > 0)
        cov = float(arr.sum()) / area_denom
        if cov > max_cov:
            cur_arr = np.asarray(canvas, dtype=np.uint8) > 127
            if seed_mask is not None:
                cur_arr = cur_arr & (seed_mask > 0)
            if float(cur_arr.sum()) / area_denom >= target_cov * 0.75:
                break
            continue
        canvas = cand
        if cov >= target_cov:
            break
    out = (np.asarray(canvas, dtype=np.uint8) > 127).astype(np.uint8)
    if seed_mask is not None:
        out &= (seed_mask > 0).astype(np.uint8)
    return out


def _organic_blob_mask(h: int, w: int, rng: random.Random, ratio: float) -> np.ndarray:
    """Smoothly deformed organic hand-drawn blob (coarse noise + blur + low-freq boundary wobble)."""
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    gh, gw = max(4, h // 16), max(4, w // 16)
    coarse = np_rng.random((max(2, gh // 2), max(2, gw // 2)), dtype=np.float32)
    field = cv2.resize(coarse, (gw, gh), interpolation=cv2.INTER_CUBIC)
    score = 0.70 * field + 0.30 * np_rng.random((gh, gw), dtype=np.float32)
    pm = (score >= float(np.quantile(score, max(0.02, min(0.98, 1.0 - ratio))))).astype(np.float32)
    raw = cv2.resize(pm, (w, h), interpolation=cv2.INTER_NEAREST)
    blurred = cv2.GaussianBlur(raw, (0, 0), rng.uniform(5.0, 12.0))
    wobble_c = np_rng.normal(0.0, 0.16, size=(max(4, h // 32), max(4, w // 32))).astype(np.float32)
    wobble = cv2.resize(wobble_c, (w, h), interpolation=cv2.INTER_CUBIC)
    comb = blurred + wobble
    q = float(np.quantile(comb, max(0.02, min(0.98, 1.0 - ratio))))
    return (comb >= q).astype(np.uint8)


def sample_human_pos_mask(
    avail_tone_mask: np.ndarray,
    mask_neg: np.ndarray,
    rng: random.Random,
    force_active: bool = False,
    allow_zero_prob: float = 0.35,
) -> np.ndarray:
    """Sample a realistic human-drawn mask_pos inside avail_tone_mask.
    Crucially mixes small/medium rough brush dabs (5%-45%) with larger/full masks (50%-100%)
    so the model treats mask_pos as a representative tone hint, NEVER as a hard segmentation boundary."""
    h, w = avail_tone_mask.shape
    avail = ((avail_tone_mask > 0) & (mask_neg == 0)).astype(np.uint8)
    avail_area = int(avail.sum())
    if avail_area < 64:
        return np.zeros((h, w), dtype=np.uint8)
    if (not force_active) and rng.random() < allow_zero_prob:
        return np.zeros((h, w), dtype=np.uint8)

    roll = rng.random()
    if roll < 0.55:
        # Rough human brush dab / 1-2 representative blobs (5% - 45% of available tone)
        sub_roll = rng.random()
        if sub_roll < 0.55:
            tgt = rng.uniform(0.06, 0.42)
            mp = _human_brush_mask(
                h, w, rng, target_cov=tgt, max_cov=min(0.60, tgt + 0.18),
                seed_mask=avail, min_w=14, max_w=max(24, min(h, w) // 4), max_strokes=rng.randint(1, 5),
            )
        elif sub_roll < 0.85:
            # 1-2 rough painted ovals/dabs inside avail_tone_mask (just like a quick user brush dab)
            ys, xs = np.where(avail > 0)
            mp = np.zeros((h, w), dtype=np.uint8)
            for _ in range(rng.randint(1, 2)):
                k = rng.randint(0, len(ys) - 1)
                cy, cx = int(ys[k]), int(xs[k])
                rx = rng.randint(12, max(16, w // 4))
                ry = rng.randint(12, max(16, h // 4))
                cv2.ellipse(mp, (cx, cy), (rx, ry), rng.randint(0, 180), 0, 360, 1, -1)
            mp &= avail
        else:
            mp = _organic_blob_mask(h, w, rng, ratio=rng.uniform(0.12, 0.45)) & avail
    elif roll < 0.80:
        # Medium partial brush fill (45% - 82% of available tone)
        tgt = rng.uniform(0.45, 0.80)
        mp = _human_brush_mask(
            h, w, rng, target_cov=tgt, max_cov=0.92,
            seed_mask=avail, min_w=20, max_w=max(32, min(h, w) // 3), max_strokes=12,
        )
    else:
        # Full / near-full donor tone region (keeps full-segmentation UX sharp too)
        mp = avail.copy()

    # Fallback if random dab missed/too tiny (allow 15% tiny/skinny dabs >= 140px; otherwise >= 320px!)
    min_pos_px = min(140 if rng.random() < 0.15 else 320, max(64, avail_area // 3))
    if int(mp.sum()) < min_pos_px:
        ys, xs = np.where(avail > 0)
        k = rng.randint(0, len(ys) - 1)
        cy, cx = int(ys[k]), int(xs[k])
        cv2.circle(mp, (cx, cy), rng.randint(12, 26), 1, -1)
        mp &= avail
        if int(mp.sum()) < min_pos_px:
            mp = avail.copy()

    # 25% realistic small sloppy human brush spill (3-7px onto adjacent white/border/edge, capped to <15% spill so it never grabs half another tone!)
    if rng.random() < 0.25:
        ks = rng.choice([3, 5, 7])
        dil = cv2.dilate(mp, np.ones((ks, ks), np.uint8)) & (1 - (mask_neg > 0).astype(np.uint8))
        spill_frac = float(((dil > 0) & (avail == 0)).sum()) / float(max(1, int(dil.sum())))
        if spill_frac <= 0.15:
            mp = dil
    return mp.astype(np.uint8)


def punch_hole_mask(
    region_mask: np.ndarray,
    rng: random.Random,
    hard_mode: bool = False,
    gt_dens: np.ndarray | None = None,
    cutoff_line: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Punch realistic manga speech-bubble / compound 2-3 lobe / corner-trapped / corridor / large / brush mask_neg.
    Giant holes (up to 78% of region_mask!) are WELCOMED on single coherent tones; rejects only truly
    unrecoverable holes (>48% pure white, hidden extremum inside mask_neg, OR straddling a straight
    cutoff without >=24px visible flanking line segments on BOTH sides!)."""
    h, w = region_mask.shape
    ys, xs = np.where(region_mask > 0)
    if len(ys) < 64:
        m = np.zeros((h, w), dtype=np.uint8)
        m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1
        return m

    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    rh, rw = max(16, y1 - y0), max(16, x1 - x0)
    reg_area = max(1, int(region_mask.sum()))
    min_hole = max(160, int(h * w * 0.0025))
    min_vis = max(350, int(h * w * 0.012))
    max_hole = max(min_hole, min(int(reg_area * 0.78), reg_area - min_vis) if reg_area > min_vis * 2 else int(reg_area * 0.75))

    def _is_ok(cand: np.ndarray) -> bool:
        a = int(cand.sum())
        if a < min_hole or a > max_hole:
            return False
        is_straddle = False
        if cutoff_line is not None:
            mn = cand > 0
            dist, t_along = cutoff_line
            d_in = dist[mn]
            if float((d_in > 0.0).mean()) > 0.05 and float((d_in <= 0.0).mean()) > 0.05:
                is_straddle = True
                on_in = mn & (np.abs(dist) <= 5.0)
                if not on_in.any():
                    return False
                t_in = t_along[on_in]
                t_lo, t_hi = float(t_in.min()), float(t_in.max())
                vis_line = (~mn) & (region_mask > 0) & (np.abs(dist) <= 4.0)
                if not vis_line.any():
                    return False
                t_vis = t_along[vis_line]
                left_f = t_vis[t_vis < t_lo - 4.0]
                right_f = t_vis[t_vis > t_hi + 4.0]
                if len(left_f) < 12 or len(right_f) < 12:
                    return False
                if (t_lo - float(left_f.min())) < 24.0 or (float(right_f.max()) - t_hi) < 24.0:
                    return False
        if gt_dens is not None:
            mn = cand > 0
            gd_in = gt_dens[mn]
            if float((gd_in > 250.0).mean()) > (0.62 if is_straddle else 0.48) or float((gd_in < 5.0).mean()) > (0.62 if is_straddle else 0.48):
                return False
            vis_dot = ((region_mask > 0) & (~mn) & (gt_dens >= 8.0) & (gt_dens <= 245.0))
            if int(vis_dot.sum()) < min_vis:
                return False
            ring = (cv2.dilate(cand, np.ones((21, 21), np.uint8)) > 0) & (~mn) & (region_mask > 0)
            if int(ring.sum()) < 48:
                return False
            rv = gt_dens[ring]
            if float(gd_in.min()) < float(rv.min()) - 22.0 or float(gd_in.max()) > float(rv.max()) + 22.0:
                return False
        return True

    weights = (
        [0.20, 0.18, 0.16, 0.16, 0.12, 0.10, 0.08]
        if hard_mode
        else [0.18, 0.18, 0.18, 0.16, 0.10, 0.10, 0.10]
    )
    kinds = ["corner_trapped", "edge_touch", "compound_bubble", "human_brush", "corridor_squeeze", "aggressive_large", "multi_hole"]
    best_out = None

    for _attempt in range(5):
        m = np.zeros((h, w), dtype=np.uint8)
        kind = rng.choices(kinds, weights=weights)[0]

        if kind == "corner_trapped":
            corner = rng.choices(["tr", "tl", "br", "bl"], weights=[0.36, 0.34, 0.16, 0.14])[0]
            bh = max(24, int(rh * rng.uniform(0.32, 0.78)))
            bw = max(20, int(rw * rng.uniform(0.24, 0.58)))
            cy = y0 + bh // 2 if "t" in corner else y1 - bh // 2
            cx = x1 - bw // 2 if "r" in corner else x0 + bw // 2
            if rng.random() < 0.50:
                cv2.ellipse(m, (cx, cy), (bw // 2, bh // 2), rng.randint(-12, 12), 0, 360, 1, -1)
                if rng.random() < 0.60:
                    cy2 = max(y0, min(y1, cy + rng.randint(-bh // 3, bh // 3)))
                    cx2 = max(x0, min(x1, cx + rng.randint(-bw // 4, bw // 4)))
                    cv2.ellipse(m, (cx2, cy2), (max(12, int(bw * 0.42)), max(12, int(bh * 0.42))), 0, 0, 360, 1, -1)
                if "t" in corner:
                    m[y0 : min(y1 + 1, cy), max(x0, cx - bw // 2) : min(x1 + 1, cx + bw // 2)] = 1
                else:
                    m[max(y0, cy) : y1 + 1, max(x0, cx - bw // 2) : min(x1 + 1, cx + bw // 2)] = 1
                if "r" in corner:
                    m[max(y0, cy - bh // 2) : min(y1 + 1, cy + bh // 2), max(x0, cx) : x1 + 1] = 1
                else:
                    m[max(y0, cy - bh // 2) : min(y1 + 1, cy + bh // 2), x0 : min(x1 + 1, cx)] = 1
            else:
                by0 = y0 if "t" in corner else max(y0, y1 - bh)
                bx0 = max(x0, x1 - bw) if "r" in corner else x0
                m[by0 : min(h, by0 + bh), bx0 : min(w, bx0 + bw)] = 1
                if rng.random() < 0.6:
                    m = (cv2.GaussianBlur(m.astype(np.float32), (17, 17), 0) > 0.42).astype(np.uint8)
        elif kind == "edge_touch":
            side = rng.choices(["top", "right", "left", "bottom"], weights=[0.40, 0.27, 0.22, 0.11])[0]
            bh = max(24, int(rh * rng.uniform(0.30, 0.72)))
            bw = max(20, int(rw * rng.uniform(0.22, 0.56)))
            use_oval = rng.random() < 0.55
            if side == "top":
                bx = rng.randint(x0, max(x0, x1 - bw))
                if use_oval:
                    cv2.ellipse(m, (bx + bw // 2, y0 + bh // 3), (bw // 2, max(16, int(bh * 0.67))), 0, 0, 360, 1, -1)
                else:
                    m[y0 : min(h, y0 + bh), bx : min(w, bx + bw)] = 1
            elif side == "bottom":
                bx = rng.randint(x0, max(x0, x1 - bw))
                if use_oval:
                    cv2.ellipse(m, (bx + bw // 2, y1 - bh // 3), (bw // 2, max(16, int(bh * 0.67))), 0, 0, 360, 1, -1)
                else:
                    m[max(y0, y1 - bh) : y1 + 1, bx : min(w, bx + bw)] = 1
            elif side == "left":
                by = rng.randint(y0, max(y0, y1 - bh))
                if use_oval:
                    cv2.ellipse(m, (x0 + bw // 3, by + bh // 2), (max(16, int(bw * 0.67)), bh // 2), 0, 0, 360, 1, -1)
                else:
                    m[by : min(h, by + bh), x0 : min(w, x0 + bw)] = 1
            else:
                by = rng.randint(y0, max(y0, y1 - bh))
                if use_oval:
                    cv2.ellipse(m, (x1 - bw // 3, by + bh // 2), (max(16, int(bw * 0.67)), bh // 2), 0, 0, 360, 1, -1)
                else:
                    m[by : min(h, by + bh), max(x0, x1 - bw) : x1 + 1] = 1
        elif kind == "compound_bubble":
            cx = rng.randint(x0 + rw // 4, max(x0 + rw // 4, x1 - rw // 4))
            cy = rng.randint(y0 + rh // 4, max(y0 + rh // 4, y1 - rh // 4))
            n_lobes = rng.choice([2, 2, 3])
            rx0 = max(14, int(rw * rng.uniform(0.14, 0.28)))
            ry0 = max(18, int(rh * rng.uniform(0.18, 0.34)))
            ang = rng.uniform(-0.7, 0.7)
            for li in range(n_lobes):
                off = (li - (n_lobes - 1) * 0.5)
                lx = int(cx + off * rx0 * 1.15 * math.sin(ang) + rng.randint(-6, 6))
                ly = int(cy + off * ry0 * 1.10 * math.cos(ang) + rng.randint(-6, 6))
                rx = max(12, int(rx0 * rng.uniform(0.75, 1.25)))
                ry = max(14, int(ry0 * rng.uniform(0.75, 1.25)))
                cv2.ellipse(m, (lx, ly), (rx, ry), rng.randint(-18, 18), 0, 360, 1, -1)
            if rng.random() < 0.75:
                tx_d = rng.choice([-1, 1])
                tip = (max(0, min(w - 1, cx + tx_d * (rx0 + rng.randint(14, 34)))), min(h - 1, cy + ry0 + rng.randint(10, 28)))
                pts_t = np.array([[cx, cy + ry0 // 2], [cx + tx_d * rx0 // 2, cy + ry0 // 3], tip], dtype=np.int32)
                cv2.fillPoly(m, [pts_t], 1)
        elif kind == "corridor_squeeze":
            c_dir = rng.choice(["vert", "horiz"])
            if c_dir == "vert":
                gap_x = rng.randint(x0 + int(rw * 0.35), max(x0 + int(rw * 0.35), x0 + int(rw * 0.65)))
                gap_w = rng.randint(14, max(18, rw // 5))
                cv2.ellipse(m, (x0 + (gap_x - x0) // 2, (y0 + y1) // 2 + rng.randint(-rh // 6, rh // 6)), (max(14, (gap_x - x0 - gap_w // 2) // 2 + 12), int(rh * rng.uniform(0.36, 0.52))), 0, 0, 360, 1, -1)
                cv2.ellipse(m, (gap_x + (x1 - gap_x) // 2, (y0 + y1) // 2 + rng.randint(-rh // 6, rh // 6)), (max(14, (x1 - gap_x - gap_w // 2) // 2 + 12), int(rh * rng.uniform(0.36, 0.52))), 0, 0, 360, 1, -1)
            else:
                gap_y = rng.randint(y0 + int(rh * 0.35), max(y0 + int(rh * 0.35), y0 + int(rh * 0.65)))
                gap_h = rng.randint(14, max(18, rh // 5))
                cv2.ellipse(m, ((x0 + x1) // 2 + rng.randint(-rw // 6, rw // 6), y0 + (gap_y - y0) // 2), (int(rw * rng.uniform(0.36, 0.52)), max(14, (gap_y - y0 - gap_h // 2) // 2 + 12)), 0, 0, 360, 1, -1)
                cv2.ellipse(m, ((x0 + x1) // 2 + rng.randint(-rw // 6, rw // 6), gap_y + (y1 - gap_y) // 2), (int(rw * rng.uniform(0.36, 0.52)), max(14, (y1 - gap_y - gap_h // 2) // 2 + 12)), 0, 0, 360, 1, -1)
        elif kind == "human_brush":
            if rng.random() < 0.65:
                tgt = rng.uniform(0.14, 0.44)
                m = _human_brush_mask(
                    h, w, rng, target_cov=tgt, max_cov=min(0.65, tgt + 0.16),
                    seed_mask=region_mask, min_w=18, max_w=max(28, min(rh, rw) // 3), max_strokes=rng.randint(2, 8),
                )
            else:
                m = _organic_blob_mask(h, w, rng, ratio=rng.uniform(0.18, 0.46))
        elif kind == "multi_hole":
            for _ in range(rng.randint(2, 3)):
                cy = rng.randint(y0 + rh // 7, max(y0 + rh // 7, y1 - rh // 7))
                cx = rng.randint(x0 + rw // 7, max(x0 + rw // 7, x1 - rw // 7))
                ry = max(12, int(rh * rng.uniform(0.12, 0.28)))
                rx = max(10, int(rw * rng.uniform(0.10, 0.25)))
                cv2.ellipse(m, (cx, cy), (rx, ry), rng.randint(0, 180), 0, 360, 1, -1)
        else:
            if rng.random() < 0.50:
                pad_y = max(10, int(rh * rng.uniform(0.08, 0.16)))
                pad_x = max(10, int(rw * rng.uniform(0.08, 0.16)))
                m[y0 + pad_y : max(y0 + pad_y + 16, y1 - pad_y), x0 + pad_x : max(x0 + pad_x + 16, x1 - pad_x)] = 1
            else:
                side = rng.choice(["left", "right", "top", "bottom"])
                frac = rng.uniform(0.42, 0.64)
                if side == "right":
                    m[y0 : y1 + 1, x0 + int(rw * (1.0 - frac)) : x1 + 1] = 1
                elif side == "left":
                    m[y0 : y1 + 1, x0 : x0 + int(rw * frac)] = 1
                elif side == "top":
                    m[y0 : y0 + int(rh * frac), x0 : x1 + 1] = 1
                else:
                    m[y0 + int(rh * (1.0 - frac)) : y1 + 1, x0 : x1 + 1] = 1

        if kind in ("corner_trapped", "edge_touch", "corridor_squeeze", "aggressive_large") or rng.random() < 0.75:
            interior = region_mask
        else:
            interior = cv2.erode(region_mask, np.ones((5, 5), np.uint8))
            if interior.sum() < 256:
                interior = region_mask
        cand = (m & (interior > 0)).astype(np.uint8)
        if int(cand.sum()) > max_hole:
            er = (cv2.erode(cand, np.ones((15, 15), np.uint8)) > 0).astype(np.uint8)
            if int(er.sum()) >= min_hole:
                cand = er
        if _is_ok(cand):
            return cand
        if best_out is None or (min_hole <= int(cand.sum()) <= max_hole):
            best_out = cand

    # Clean recoverable fallback: compact oval centered on a dotted pixel inside region_mask!
    out = np.zeros((h, w), dtype=np.uint8)
    if gt_dens is not None:
        dot_ok = (region_mask > 0) & (gt_dens >= 8.0) & (gt_dens <= 245.0)
        ys_r, xs_r = np.where(dot_ok)
    else:
        ys_r, xs_r = np.where(region_mask > 0)
    if len(ys_r) == 0:
        ys_r, xs_r = np.where(region_mask > 0)
    if len(ys_r) > 0:
        k = rng.randint(0, len(ys_r) - 1)
        cy, cx = int(ys_r[k]), int(xs_r[k])
    else:
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    rad_fb = max(18, int(round(math.sqrt(h * w) * 0.11)))
    cv2.ellipse(out, (cx, cy), (rad_fb, int(rad_fb * rng.uniform(0.85, 1.25))), rng.randint(-15, 15), 0, 360, 1, -1)
    out &= (region_mask > 0).astype(np.uint8)
    if int(out.sum()) < min_hole:
        cv2.circle(out, (cx, cy), rad_fb, 1, -1)
        out &= (region_mask > 0).astype(np.uint8)
    return out if int(out.sum()) >= min_hole else (best_out if best_out is not None else out)


# --- Realistic Manga Clutter / Scene Composition Helpers (pure relative H, W) ---
def _draw_panel_frame_and_gutters(
    target: np.ndarray,
    gt_dens: np.ndarray,
    tone_mask: np.ndarray,
    s_gen: SyntheticScreentoneField,
    rng: random.Random,
) -> None:
    """Add manga black panel frame + white outer page gutters + optional peeking adjacent panels at arbitrary (h, w)."""
    h, w = target.shape[:2]
    s_ref = math.sqrt(float(h * w))
    sc_l = max(0.85, s_ref / 256.0)
    bw = max(2, int(round(rng.uniform(2.0, 5.5) * sc_l)))
    sides = [s for s in ("top", "bottom", "left", "right") if rng.random() < 0.65]
    if not sides:
        sides = [rng.choice(["top", "right", "left", "bottom"])]

    gutters = {
        "top": int(round(h * rng.uniform(0.03, 0.13))) if "top" in sides else 0,
        "bottom": int(round(h * rng.uniform(0.03, 0.13))) if "bottom" in sides else 0,
        "left": int(round(w * rng.uniform(0.03, 0.13))) if "left" in sides else 0,
        "right": int(round(w * rng.uniform(0.03, 0.13))) if "right" in sides else 0,
    }
    t, b, l, r = gutters["top"], gutters["bottom"], gutters["left"], gutters["right"]
    if h - t - b < int(h * 0.58):
        b = 0
    if w - l - r < int(w * 0.58):
        r = 0

    inner = np.ones((h, w), dtype=np.uint8)
    if t > 0:
        inner[:t, :] = 0
    if b > 0:
        inner[h - b :, :] = 0
    if l > 0:
        inner[:, :l] = 0
    if r > 0:
        inner[:, w - r :] = 0
    if rng.random() < 0.20:
        side_t = rng.choice(["left", "right", "top"])
        pts = np.array([[l, t], [w - r, t], [w - r, h - b], [l, h - b]], dtype=np.int32)
        if side_t == "left":
            pts[0, 0] += int(round(w * rng.uniform(0.04, 0.13)))
        elif side_t == "right":
            pts[1, 0] -= int(round(w * rng.uniform(0.04, 0.13)))
        else:
            pts[0, 1] += int(round(h * rng.uniform(0.04, 0.13)))
        inner[:] = 0
        cv2.fillPoly(inner, [pts], 1)

    outer = (inner == 0)
    target[outer] = 255.0
    gt_dens[outer] = 255.0
    tone_mask[outer] = 0

    if rng.random() < 0.55:
        gap = max(4, int(round(s_ref * rng.uniform(0.022, 0.055))))
        peeking = cv2.erode(outer.astype(np.uint8), np.ones((gap * 2 + 1, gap * 2 + 1), np.uint8)) > 0
        if int(peeking.sum()) > int(h * w * 0.002):
            p_roll = rng.random()
            if p_roll < 0.55:
                other, other_d = s_gen.sample_field_with_density(h, w, rng, allow_noise=True)
            elif p_roll < 0.80:
                other = np.zeros((h, w), dtype=np.float32)
                other_d = np.zeros((h, w), dtype=np.float32)
            else:
                other = np.full((h, w), 235.0, dtype=np.float32)
                other_d = np.full((h, w), 235.0, dtype=np.float32)
            target[peeking] = other[peeking]
            gt_dens[peeking] = other_d[peeking]
            cnts_p, _ = cv2.findContours(peeking.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(target, cnts_p, -1, 0.0, max(2, bw - 1))
            cv2.drawContours(gt_dens, cnts_p, -1, 0.0, max(2, bw - 1))

    cnts, _ = cv2.findContours(inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    border_m = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(border_m, cnts, -1, 1, bw)
    border_m &= (cv2.dilate(outer.astype(np.uint8), np.ones((bw * 2 + 1, bw * 2 + 1), np.uint8)) > 0).astype(np.uint8)
    target[border_m > 0] = 0.0
    gt_dens[border_m > 0] = 0.0
    tone_mask[border_m > 0] = 0


def _draw_character_with_white_rim(
    target: np.ndarray,
    gt_dens: np.ndarray,
    tone_mask: np.ndarray,
    s_gen: SyntheticScreentoneField,
    rng: random.Random,
) -> None:
    """Draw foreground manga character / spiky hair / silhouette with optional bright white rim at arbitrary (h, w)."""
    h, w = target.shape[:2]
    s_ref = math.sqrt(float(h * w))
    sc_l = max(0.85, s_ref / 256.0)
    shape_m = np.zeros((h, w), dtype=np.uint8)
    kind = rng.choice(["spiky_hair", "head_shoulder", "side_silhouette", "jagged_burst"])
    if kind == "spiky_hair":
        edge = rng.choices(["bottom", "left", "right", "top"], weights=[0.55, 0.18, 0.18, 0.09])[0]
        n_spikes = rng.randint(6, 13)
        if edge == "bottom":
            x_start, x_end = rng.randint(0, w // 3), rng.randint(w // 2, w)
            base_y = rng.randint(int(h * 0.52), int(h * 0.80))
            pts = [[x_start, h]]
            for k in range(n_spikes):
                t_f = k / max(1, n_spikes - 1)
                px = int(x_start + (x_end - x_start) * t_f)
                py = base_y + (rng.randint(-int(h * 0.15), -int(h * 0.03)) if k % 2 == 1 else rng.randint(int(h * 0.01), int(h * 0.09)))
                pts.append([px, max(int(h * 0.06), min(h - 4, py))])
            pts.append([x_end, h])
        elif edge == "left":
            y_start, y_end = rng.randint(0, h // 3), rng.randint(h // 2, h)
            base_x = rng.randint(int(w * 0.22), int(w * 0.48))
            pts = [[0, y_start]]
            for k in range(n_spikes):
                t_f = k / max(1, n_spikes - 1)
                py = int(y_start + (y_end - y_start) * t_f)
                px = base_x + (rng.randint(int(w * 0.03), int(w * 0.14)) if k % 2 == 1 else rng.randint(-int(w * 0.07), -int(w * 0.01)))
                pts.append([max(4, min(w - int(w * 0.06), px)), py])
            pts.append([0, y_end])
        elif edge == "right":
            y_start, y_end = rng.randint(0, h // 3), rng.randint(h // 2, h)
            base_x = rng.randint(int(w * 0.52), int(w * 0.78))
            pts = [[w, y_start]]
            for k in range(n_spikes):
                t_f = k / max(1, n_spikes - 1)
                py = int(y_start + (y_end - y_start) * t_f)
                px = base_x + (rng.randint(-int(w * 0.14), -int(w * 0.03)) if k % 2 == 1 else rng.randint(int(w * 0.01), int(w * 0.07)))
                pts.append([max(int(w * 0.06), min(w - 4, px)), py])
            pts.append([w, y_end])
        else:
            x_start, x_end = rng.randint(0, w // 3), rng.randint(w // 2, w)
            base_y = rng.randint(int(h * 0.20), int(h * 0.42))
            pts = [[x_start, 0]]
            for k in range(n_spikes):
                t_f = k / max(1, n_spikes - 1)
                px = int(x_start + (x_end - x_start) * t_f)
                py = base_y + (rng.randint(int(h * 0.03), int(h * 0.13)) if k % 2 == 1 else rng.randint(-int(h * 0.06), -int(h * 0.01)))
                pts.append([px, max(4, min(h - int(h * 0.06), py))])
            pts.append([x_end, 0])
        cv2.fillPoly(shape_m, [np.array(pts, dtype=np.int32)], 1)
    elif kind == "head_shoulder":
        cx = rng.randint(w // 5, 4 * w // 5)
        cy = rng.randint(int(h * 0.45), int(h * 0.78))
        r_head = max(14, int(round(s_ref * rng.uniform(0.10, 0.21))))
        cv2.ellipse(shape_m, (cx, cy), (r_head, int(r_head * rng.uniform(1.0, 1.3))), rng.randint(-15, 15), 0, 360, 1, -1)
        cv2.ellipse(shape_m, (cx, min(h - 1, cy + r_head + int(r_head * 0.4))), (int(r_head * 1.9), int(r_head * 1.1)), 0, 0, 360, 1, -1)
    elif kind == "side_silhouette":
        n_v = rng.randint(5, 9)
        cx, cy = rng.randint(0, w - 1), rng.randint(0, h - 1)
        angs = sorted([rng.uniform(0.0, 2.0 * math.pi) for _ in range(n_v)])
        r_lo, r_hi = max(14, int(s_ref * 0.09)), max(28, int(s_ref * 0.48))
        pts = np.array([[int(cx + math.cos(a) * rng.randint(r_lo, r_hi)), int(cy + math.sin(a) * rng.randint(r_lo, r_hi))] for a in angs], dtype=np.int32)
        cv2.fillPoly(shape_m, [pts], 1)
    else:
        cx, cy = rng.randint(w // 4, 3 * w // 4), rng.randint(h // 4, 3 * h // 4)
        n_v = rng.randint(10, 18)
        pts = []
        for k in range(n_v):
            a = 2.0 * math.pi * k / n_v
            rad = int(s_ref * (rng.uniform(0.14, 0.28) if k % 2 == 0 else rng.uniform(0.05, 0.13)))
            pts.append([int(cx + math.cos(a) * rad), int(cy + math.sin(a) * rad)])
        cv2.fillPoly(shape_m, [np.array(pts, dtype=np.int32)], 1)

    if int((tone_mask & (1 - shape_m)).sum()) < int(h * w * 0.22):
        return

    rim_w = max(2, int(round(s_ref * rng.uniform(0.012, 0.038)))) if rng.random() < 0.65 else 0
    if rim_w > 0:
        dil = cv2.dilate(shape_m, np.ones((rim_w * 2 + 1, rim_w * 2 + 1), np.uint8))
        rim = (dil > 0) & (shape_m == 0)
        target[rim] = 255.0
        gt_dens[rim] = 255.0
        tone_mask[rim] = 0

    fill_roll = rng.random()
    fg = shape_m > 0
    ow = max(2, int(round(rng.uniform(2.0, 3.8) * sc_l)))
    if fill_roll < 0.45:
        target[fg] = 0.0
        gt_dens[fg] = 0.0
        if kind == "spiky_hair" and rng.random() < 0.55:
            ek = max(9, int(round(s_ref * 0.06)) | 1)
            er = cv2.erode(shape_m, np.ones((ek, ek), np.uint8))
            ys_e, xs_e = np.where(er > 0)
            if len(ys_e) > max(50, int(h * w * 0.0008)):
                face_m = np.zeros((h, w), dtype=np.uint8)
                cv2.ellipse(face_m, (int(xs_e.mean()), int(ys_e.max())), (int(s_ref * rng.uniform(0.07, 0.16)), int(s_ref * rng.uniform(0.06, 0.14))), 0, 0, 360, 1, -1)
                face_m &= er
                target[face_m > 0] = 255.0
                gt_dens[face_m > 0] = 255.0
    elif fill_roll < 0.80:
        target[fg] = 255.0
        gt_dens[fg] = 255.0
        cnts, _ = cv2.findContours(shape_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(target, cnts, -1, 0.0, ow)
        cv2.drawContours(gt_dens, cnts, -1, 0.0, ow)
        if rng.random() < 0.6:
            lines_fg = draw_random_ink_lines(h, w, rng).astype(np.float32)
            target[fg] = np.minimum(target[fg], lines_fg[fg])
    else:
        ft, fd = s_gen.sample_field_with_density(h, w, rng, allow_noise=True)
        target[fg] = ft[fg]
        gt_dens[fg] = fd[fg]
        cnts, _ = cv2.findContours(shape_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(target, cnts, -1, 0.0, ow)
        cv2.drawContours(gt_dens, cnts, -1, 0.0, ow)
    tone_mask[fg] = 0


def _draw_untouched_speech_bubbles(
    target: np.ndarray,
    gt_dens: np.ndarray,
    tone_mask: np.ndarray,
    rng: random.Random,
) -> None:
    """Draw 1-2 untouched manga speech bubbles with fake vertical text strokes at arbitrary (h, w)."""
    h, w = target.shape[:2]
    s_ref = math.sqrt(float(h * w))
    sc_l = max(0.85, s_ref / 256.0)
    for _ in range(rng.randint(1, 2)):
        bm = np.zeros((h, w), dtype=np.uint8)
        ry = max(14, int(round(h * rng.uniform(0.09, 0.22))))
        rx = max(10, int(ry * rng.uniform(0.35, 0.80)))
        cy = rng.randint(ry // 2, max(ry // 2, h - ry // 2))
        cx = rng.randint(rx // 2, max(rx // 2, w - rx // 2))
        if rng.random() < 0.72:
            cv2.ellipse(bm, (cx, cy), (rx, ry), rng.randint(-8, 8), 0, 360, 1, -1)
        else:
            cv2.rectangle(bm, (max(0, cx - rx), max(0, cy - ry)), (min(w - 1, cx + rx), min(h - 1, cy + ry)), 1, -1)
        if int((tone_mask & (1 - bm)).sum()) < int(h * w * 0.25):
            continue
        b_bool = bm > 0
        target[b_bool] = 255.0
        gt_dens[b_bool] = 255.0
        cnts, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if rng.random() < 0.82:
            bw = max(1, int(round(rng.uniform(1.8, 3.0) * sc_l)))
            cv2.drawContours(target, cnts, -1, 0.0, bw)
            cv2.drawContours(gt_dens, cnts, -1, 0.0, bw)
        step_x = max(7, int(round(10 * sc_l)))
        n_cols = max(1, min(5, rx // max(6, int(round(9 * sc_l)))))
        for ci in range(n_cols):
            tx = cx - ((n_cols - 1) * step_x) // 2 + ci * step_x + rng.randint(-2, 2)
            ty0 = max(4, cy - int(ry * 0.65))
            ty1 = min(h - 4, cy + int(ry * 0.65))
            y_cur = ty0
            while y_cur < ty1 - int(6 * sc_l):
                if bm[min(h - 1, y_cur), max(0, min(w - 1, tx))] > 0:
                    cv2.line(target, (tx - max(1, int(2 * sc_l)), y_cur), (tx + max(1, int(2 * sc_l)), y_cur + max(2, int(4 * sc_l))), 0.0, max(1, int(round(sc_l))))
                y_cur += max(4, int(round(rng.uniform(5.0, 9.0) * sc_l)))
        tone_mask[b_bool] = 0


def _draw_manga_effects(
    target: np.ndarray,
    gt_dens: np.ndarray,
    tone_mask: np.ndarray,
    rng: random.Random,
) -> None:
    """Add real manga visual effects outside hole at arbitrary (h, w)."""
    h, w = target.shape[:2]
    s_ref = math.sqrt(float(h * w))
    sc_l = max(0.85, s_ref / 256.0)
    eff = rng.choice(["speedlines", "parallel_hatch", "white_flare"])
    if eff == "white_flare":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        rad = s_ref * rng.uniform(0.18, 0.45)
        alpha = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad))) * rng.uniform(0.45, 0.92)
        target[:] = target * (1.0 - alpha) + 255.0 * alpha
        gt_dens[:] = gt_dens * (1.0 - alpha) + 255.0 * alpha
    elif eff == "speedlines":
        cx, cy = rng.uniform(w * 0.15, w * 0.85), rng.uniform(h * 0.15, h * 0.85)
        col = 0.0 if rng.random() < 0.70 else 255.0
        n_rays = rng.randint(14, 34)
        em = np.zeros((h, w), dtype=np.uint8)
        for _ in range(n_rays):
            a = rng.uniform(0.0, 2.0 * math.pi)
            r0 = s_ref * rng.uniform(0.30, 0.65)
            r1 = math.hypot(h, w) * 1.2
            p0 = (int(cx + math.cos(a) * r0), int(cy + math.sin(a) * r0))
            p1 = (int(cx + math.cos(a) * r1), int(cy + math.sin(a) * r1))
            cv2.line(em, p0, p1, 1, max(1, int(round(rng.uniform(1.0, 2.8) * sc_l))), lineType=cv2.LINE_AA)
        target[em > 0] = col
        gt_dens[em > 0] = col
    else:
        ang = rng.uniform(0.0, math.pi)
        col = 0.0 if rng.random() < 0.65 else 255.0
        em = np.zeros((h, w), dtype=np.uint8)
        for _ in range(rng.randint(10, 24)):
            ox, oy = rng.uniform(0, w), rng.uniform(0, h)
            L = s_ref * rng.uniform(0.25, 0.85)
            p0 = (int(ox - math.cos(ang) * L * 0.5), int(oy - math.sin(ang) * L * 0.5))
            p1 = (int(ox + math.cos(ang) * L * 0.5), int(oy + math.sin(ang) * L * 0.5))
            cv2.line(em, p0, p1, 1, max(1, int(round(rng.uniform(1.0, 2.0) * sc_l))), lineType=cv2.LINE_AA)
        target[em > 0] = col
        gt_dens[em > 0] = col


def _apply_scan_realism(img: np.ndarray, gt_dens: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Subtle print/scan realism updating BOTH target AND gt_dens identically (zero supervision contradiction!)."""
    out = img.copy()
    dens = gt_dens.copy()
    if rng.random() < 0.45:
        lo = rng.uniform(0.0, 18.0)
        hi = rng.uniform(246.0, 255.0)
        out = lo + (out / 255.0) * (hi - lo)
        dens = lo + (dens / 255.0) * (hi - lo)
    if rng.random() < 0.45:
        out = cv2.GaussianBlur(out.astype(np.float32), (3, 3), rng.uniform(0.30, 0.85))
    elif rng.random() < 0.45:
        ok, enc = cv2.imencode(".jpg", np.clip(out, 0, 255).round().astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(55, 95)])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
            if dec is not None:
                out = dec.astype(np.float32)
    return np.clip(out, 0.0, 255.0), np.clip(dens, 0.0, 255.0)


class MultiResBucketBatchSampler:
    """Multi-resolution & rectangular aspect-ratio bucket batch sampler (all dims multiples of 16).
    Each yielded batch is a list of `(idx, h, w)` tuples sharing identical `(h, w)`, so DataLoader
    collates variable-size batches cleanly with zero padding waste and per-bucket VRAM-safe BS."""

    def __init__(self, buckets: list[tuple[int, int, int, float]], num_batches: int, seed: int = 42):
        # Each bucket: (h, w, batch_size, weight)
        self.buckets = buckets
        self.weights = [b[3] for b in buckets]
        self.num_batches = num_batches
        self.seed = seed
        self._epoch = 0

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch * 9973)
        self._epoch += 1
        idx = 0
        for _ in range(self.num_batches):
            h, w, bs, _ = rng.choices(self.buckets, weights=self.weights)[0]
            batch = []
            for _ in range(bs):
                batch.append((idx, h, w))
                idx += 1
            yield batch


def parse_res_buckets(spec: str) -> list[tuple[int, int, int, float]]:
    """Parse 'HxW:BS:WEIGHT,...' bucket string (e.g. '256x256:2:0.28,384x256:2:0.12,...')."""
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        parts = tok.split(":")
        hw = parts[0].lower().split("x")
        h, w = int(hw[0]), int(hw[1])
        bs = int(parts[1]) if len(parts) > 1 else 2
        wt = float(parts[2]) if len(parts) > 2 else 1.0
        if h % 16 != 0 or w % 16 != 0:
            raise ValueError(f"Bucket {h}x{w} must be divisible by 16.")
        out.append((h, w, bs, wt))
    if not out:
        raise ValueError("Empty --res-buckets specification.")
    return out


class MixedScreentoneExtenderDataset(Dataset):
    def __init__(
        self,
        real_cache_dir: str | Path | list[Path] | None,
        csp_path: Path | None,
        asset_bank_dir: Path | None = None,
        crop_size: int = 256,
        real_prob: float = 0.35,
        length: int = 100_000,
        hard_mode: bool = False,
    ):
        self.crop_size = crop_size
        self.real_prob = real_prob
        self.length = length
        self.csp_path = csp_path
        self.asset_bank_dir = asset_bank_dir if (asset_bank_dir and (asset_bank_dir / "stats_model.json").exists()) else None
        self.hard_mode = hard_mode
        self._synth: SyntheticScreentoneField | None = None
        self._composer = None
        self.real_stems: list[Path] = []
        self.real_sizes: list[tuple[int, int]] = []  # (h, w) per stem for multi-res filtering!

        cache_dirs: list[Path] = []
        if isinstance(real_cache_dir, list):
            cache_dirs = [Path(d) for d in real_cache_dir if d]
        elif real_cache_dir:
            for part in str(real_cache_dir).split(","):
                part = part.strip()
                if part:
                    cache_dirs.append(Path(part))

        for cdir in cache_dirs:
            if not cdir.exists():
                continue
            for p in sorted(cdir.glob("*_orig.png")):
                stem = p.name[:-9]
                if (cdir / f"{stem}_mask.png").exists():
                    try:
                        with Image.open(p) as im_h:
                            iw, ih = im_h.size
                    except Exception:
                        continue
                    self.real_stems.append(cdir / stem)
                    self.real_sizes.append((ih, iw))

    def _get_synth(self) -> SyntheticScreentoneField:
        if self._synth is None:
            self._synth = SyntheticScreentoneField(self.csp_path, hard_mode=self.hard_mode)
        return self._synth

    def _get_composer(self):
        if self._composer is None and self.asset_bank_dir is not None:
            from manga_scene_composer import StatisticalMangaSceneComposer
            self._composer = StatisticalMangaSceneComposer(self.asset_bank_dir)
        return self._composer

    def __len__(self) -> int:
        return self.length

    def _sample_synthetic(
        self, rng: random.Random, h: int | None = None, w: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str]:
        h = self.crop_size if h is None else int(h)
        w = self.crop_size if w is None else int(w)
        s_ref = math.sqrt(float(h * w))
        sc_l = max(0.85, s_ref / 256.0)
        s_gen = self._get_synth()
        composer = self._get_composer()
        mode_roll = rng.random()

        # --- ON-THE-FLY CONTINUOUS HIGH-K MANIFOLD MODES (relative H, W; interpolation + extrapolation!) ---
        if composer is not None and mode_roll < 0.72:
            if mode_roll < 0.46:
                img_in, mask_neg, mask_pos, target, gt_dens, tag = composer.compose_style_panel(
                    h, w, s_gen, rng, self.hard_mode,
                    punch_hole_fn=punch_hole_mask,
                    sample_pos_fn=sample_human_pos_mask,
                    frame_fn=_draw_panel_frame_and_gutters,
                    draw_lines_fn=draw_random_ink_lines,
                )
            else:
                img_in, mask_neg, mask_pos, target, gt_dens, tag = composer.compose_dynamic_multipanel(
                    h, w, s_gen, rng, self.hard_mode,
                    punch_hole_fn=punch_hole_mask,
                    sample_pos_fn=sample_human_pos_mask,
                    draw_lines_fn=draw_random_ink_lines,
                )
            return img_in, mask_neg, mask_pos, target, gt_dens, 1.0, tag

        tone_a, dens_a = s_gen.sample_field_with_density(h, w, rng, apply_scan=(composer is None))
        target = tone_a.copy()
        gt_dens = dens_a.copy()
        tone_a_mask = np.ones((h, w), dtype=np.uint8)

        # If manifold is loaded, remaining 28% splits into 10% Multi-Tone Conflict + 18% Pure Tone/Fade Stress!
        if composer is not None:
            mode_roll = 0.50 if mode_roll < 0.82 else 0.92
        # --- MODE 1 (fallback): Procedural Cluttered Manga Panel ---
        if mode_roll < 0.35:
            if rng.random() < 0.70:
                _draw_panel_frame_and_gutters(target, gt_dens, tone_a_mask, s_gen, rng)
            if rng.random() < 0.75:
                for _ in range(rng.randint(1, 2)):
                    _draw_character_with_white_rim(target, gt_dens, tone_a_mask, s_gen, rng)
            if rng.random() < 0.45:
                _draw_untouched_speech_bubbles(target, gt_dens, tone_a_mask, rng)
            if rng.random() < 0.35:
                _draw_manga_effects(target, gt_dens, tone_a_mask, rng)

            mask_neg = punch_hole_mask(tone_a_mask, rng, hard_mode=self.hard_mode)
            mask_pos = sample_human_pos_mask(tone_a_mask, mask_neg, rng, force_active=False, allow_zero_prob=0.40)
            tag = "v2_panel_1m" if mask_pos.sum() == 0 else "v2_panel_2m"

        # --- MODE 2: Hard Multi-Tone Conflict Scene (relative H, W; strictly uniform tone_a on disjoint zones!) ---
        elif mode_roll < 0.65:
            tone_b, dens_b = s_gen.sample_field_with_density(h, w, rng, allow_noise=True, apply_scan=(composer is None))
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            sub = rng.choice(["diag_3zone", "voronoi", "s_curve"])
            mask_neg = np.zeros((h, w), dtype=np.uint8)
            donor_full = np.zeros((h, w), dtype=np.uint8)

            if sub == "s_curve":
                amp = s_ref * rng.uniform(0.055, 0.14)
                freq = rng.uniform(5.0, 13.0) / max(1.0, s_ref)
                ph = rng.uniform(0.0, 6.28)
                if rng.random() < 0.5:
                    reg_a = xx < (w * rng.uniform(0.45, 0.65) + amp * np.sin(yy * freq + ph))
                else:
                    reg_a = yy < (h * rng.uniform(0.45, 0.65) + amp * np.sin(xx * freq + ph))
                target = np.where(reg_a, tone_a, tone_b)
                gt_dens = np.where(reg_a, dens_a, dens_b)
                reg_u8 = reg_a.astype(np.uint8)
                if rng.random() < 0.45:
                    _draw_panel_frame_and_gutters(target, gt_dens, reg_u8, s_gen, rng)
                if rng.random() < 0.45:
                    _draw_character_with_white_rim(target, gt_dens, reg_u8, s_gen, rng)
                mask_neg = punch_hole_mask(reg_u8, rng, hard_mode=self.hard_mode, gt_dens=gt_dens)
                donor_full = (reg_u8 & (mask_neg == 0)).astype(np.uint8)
            elif sub == "diag_3zone":
                # Disjoint zones separated by divider lines -> ALWAYS use clean uniform tone_a (allow_noise=False)
                # for BOTH mask_neg (reg_mid) AND donor_full, and tone_b (allow_noise=True) strictly as distractor!
                tone_a, dens_a = s_gen.sample_field_with_density(h, w, rng, allow_noise=False, apply_scan=(composer is None), simple_only=True)
                th = rng.uniform(0.0, math.pi)
                proj = (xx - w / 2.0) * math.cos(th) + (yy - h / 2.0) * math.sin(th)
                c1, c2 = rng.uniform(-s_ref * 0.22, -s_ref * 0.08), rng.uniform(s_ref * 0.08, s_ref * 0.22)
                div_w = rng.uniform(2.5, 7.0) * sc_l
                reg_a = proj < (c1 - div_w)
                reg_mid = (proj >= (c1 + div_w)) & (proj <= (c2 - div_w))
                reg_c = proj > (c2 + div_w)
                div_line = (~reg_a) & (~reg_mid) & (~reg_c)
                if rng.random() < 0.5:
                    target = np.where(reg_c, tone_b, tone_a)
                    gt_dens = np.where(reg_c, dens_b, dens_a)
                    donor_full[reg_a] = 1
                else:
                    target = np.where(reg_a, tone_b, tone_a)
                    gt_dens = np.where(reg_a, dens_b, dens_a)
                    donor_full[reg_c] = 1
                div_col = 0.0 if rng.random() < 0.7 else 255.0
                target[div_line] = div_col
                gt_dens[div_line] = div_col
                mask_neg[reg_mid] = 1
            else:
                # Voronoi separated by black seams -> tone_a MUST be uniform/gentle so mask_pos uniquely determines it!
                tone_a, dens_a = s_gen.sample_field_with_density(h, w, rng, apply_scan=(composer is None), simple_only=True)
                pts = [(rng.uniform(w * 0.15, w * 0.85), rng.uniform(h * 0.15, h * 0.85)) for _ in range(3)]
                dists = [((xx - px) ** 2 + (yy - py) ** 2) for px, py in pts]
                owner = np.argmin(np.stack(dists, axis=0), axis=0)
                target = np.where(owner == 2, tone_b, tone_a)
                gt_dens = np.where(owner == 2, dens_b, dens_a)
                edges = cv2.Canny((owner * 80).astype(np.uint8), 30, 100)
                sk = max(3, int(round(4 * sc_l)) | 1)
                seams = cv2.dilate(edges, np.ones((sk, sk), np.uint8)) > 0
                target[seams] = 0.0
                gt_dens[seams] = 0.0
                donor_full[(owner == 0) & (~seams)] = 1
                mask_neg[(owner == 1) & (~seams)] = 1

            if int(mask_neg.sum()) < 160 or int(donor_full.sum()) < 256 or float(mask_neg.mean()) > 0.42:
                mask_neg = punch_hole_mask(np.ones((h, w), dtype=np.uint8), rng, hard_mode=self.hard_mode, gt_dens=dens_a)
                donor_full = (1 - mask_neg).astype(np.uint8)
                target = tone_a.copy()
                gt_dens = dens_a.copy()
            mask_pos = sample_human_pos_mask(donor_full, mask_neg, rng, force_active=True)
            tone_a_mask = (donor_full | mask_neg).astype(np.uint8)
            tag = f"v2_multi_{sub}"

        # --- MODE 3 (fallback): Multi-Panel Page Crop (relative H, W) ---
        elif mode_roll < 0.85:
            bw = max(2, int(round(rng.uniform(2.0, 5.0) * sc_l)))
            gut = max(6, int(round(s_ref * rng.uniform(0.03, 0.08))))
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            split_kind = rng.choice(["vert", "horiz", "diag", "grid_3"])
            if split_kind == "vert":
                cx = rng.randint(int(w * 0.42), int(w * 0.65))
                p1, p2 = (xx < (cx - gut // 2), xx > (cx + gut // 2)) if rng.random() < 0.5 else (xx > (cx + gut // 2), xx < (cx - gut // 2))
                panels_other = [p2]
            elif split_kind == "horiz":
                cy = rng.randint(int(h * 0.42), int(h * 0.65))
                p1, p2 = (yy < (cy - gut // 2), yy > (cy + gut // 2)) if rng.random() < 0.5 else (yy > (cy + gut // 2), yy < (cy - gut // 2))
                panels_other = [p2]
            elif split_kind == "diag":
                th = rng.uniform(-0.35, 0.35) + rng.choice([0.0, math.pi / 2.0])
                proj = (xx - w * rng.uniform(0.42, 0.58)) * math.cos(th) + (yy - h * rng.uniform(0.42, 0.58)) * math.sin(th)
                p1, p2 = proj < (-gut * 0.5), proj > (gut * 0.5)
                panels_other = [p2]
            else:
                cx = rng.randint(int(w * 0.45), int(w * 0.62))
                cy = rng.randint(int(h * 0.42), int(h * 0.60))
                p1 = xx < (cx - gut // 2)
                p2 = (xx > (cx + gut // 2)) & (yy < (cy - gut // 2))
                p3 = (xx > (cx + gut // 2)) & (yy > (cy + gut // 2))
                panels_other = [p2, p3]

            target[:] = 255.0
            gt_dens[:] = 255.0
            target[p1] = tone_a[p1]
            gt_dens[p1] = dens_a[p1]
            tone_a_mask = p1.astype(np.uint8)

            for po in panels_other:
                r_o = rng.random()
                if r_o < 0.55:
                    ot, od = s_gen.sample_field_with_density(h, w, rng, allow_noise=True)
                elif r_o < 0.80:
                    ot = np.full((h, w), 255.0, dtype=np.float32)
                    od = np.full((h, w), 255.0, dtype=np.float32)
                else:
                    ot = np.zeros((h, w), dtype=np.float32)
                    od = np.zeros((h, w), dtype=np.float32)
                target[po] = ot[po]
                gt_dens[po] = od[po]
                cnts_o, _ = cv2.findContours(po.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(target, cnts_o, -1, 0.0, bw)
                cv2.drawContours(gt_dens, cnts_o, -1, 0.0, bw)

            if rng.random() < 0.55:
                _draw_character_with_white_rim(target, gt_dens, tone_a_mask, s_gen, rng)
            if rng.random() < 0.35:
                _draw_untouched_speech_bubbles(target, gt_dens, tone_a_mask, rng)

            cnts_1, _ = cv2.findContours(p1.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            bm1 = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(bm1, cnts_1, -1, 1, bw)
            target[bm1 > 0] = 0.0
            gt_dens[bm1 > 0] = 0.0
            tone_a_mask[bm1 > 0] = 0

            mask_neg = punch_hole_mask(tone_a_mask, rng, hard_mode=self.hard_mode)
            mask_pos = sample_human_pos_mask(tone_a_mask, mask_neg, rng, force_active=False, allow_zero_prob=0.45)
            tag = f"v2_mpanel_{split_kind}"

        # --- MODE 4: Pure Tone / Fade-to-White / Recoverable Straight-Cutoff / Gradient-Decoupling Stress ---
        else:
            cutoff_line = None
            if rng.random() < 0.30:
                yy_c, xx_c = np.mgrid[0:h, 0:w].astype(np.float32)
                th_c = math.radians(rng.uniform(0.0, 180.0))
                off_c = rng.uniform(-s_ref * 0.14, s_ref * 0.14)
                dist_c = (xx_c - w * 0.5) * math.cos(th_c) + (yy_c - h * 0.5) * math.sin(th_c) - off_c
                t_c = -(xx_c - w * 0.5) * math.sin(th_c) + (yy_c - h * 0.5) * math.cos(th_c)
                cut_m = dist_c > 0.0
                c_val = 255.0 if rng.random() < 0.85 else 0.0
                target[cut_m] = c_val
                gt_dens[cut_m] = c_val
                # Keep straight cutoff straddleable — punch_hole_mask enforces >=24px visible flanks on BOTH sides!
                cutoff_line = (dist_c, t_c)
                # Center a clean bubble directly across the middle of the straight line 65% of the time!
                if rng.random() < 0.65:
                    on_mid = (np.abs(dist_c) <= 3.0) & (xx_c > w * 0.22) & (xx_c < w * 0.78) & (yy_c > h * 0.22) & (yy_c < h * 0.78)
                    ys_m, xs_m = np.where(on_mid)
                    if len(ys_m) > 0:
                        k_m = rng.randint(0, len(ys_m) - 1)
                        cy_m, cx_m = int(ys_m[k_m]), int(xs_m[k_m])
                        cand_m = np.zeros((h, w), dtype=np.uint8)
                        rx_m = max(16, int(w * rng.uniform(0.11, 0.20)))
                        ry_m = max(18, int(h * rng.uniform(0.12, 0.22)))
                        cv2.ellipse(cand_m, (cx_m, cy_m), (rx_m, ry_m), rng.randint(-15, 15), 0, 360, 1, -1)
                        if rng.random() < 0.55:
                            cv2.ellipse(cand_m, (cx_m + rng.randint(-rx_m // 2, rx_m // 2), cy_m + rng.randint(-ry_m // 2, ry_m // 2)), (max(12, int(rx_m * 0.75)), max(14, int(ry_m * 0.75))), rng.randint(-15, 15), 0, 360, 1, -1)
                        cand_m &= tone_a_mask
                    else:
                        cand_m = np.zeros((h, w), dtype=np.uint8)
                else:
                    cand_m = np.zeros((h, w), dtype=np.uint8)
                # Verify two-sided flanking visibility on cand_m; otherwise fall back to punch_hole_mask!
                if int(cand_m.sum()) >= max(200, int(h * w * 0.005)) and float((gt_dens[cand_m > 0] > 250.0).mean()) <= 0.62:
                    on_in = (cand_m > 0) & (np.abs(dist_c) <= 5.0)
                    vis_l = (cand_m == 0) & (np.abs(dist_c) <= 4.0)
                    if on_in.any() and vis_l.any():
                        t_lo, t_hi = float(t_c[on_in].min()), float(t_c[on_in].max())
                        t_v = t_c[vis_l]
                        lf, rf = t_v[t_v < t_lo - 4.0], t_v[t_v > t_hi + 4.0]
                        if len(lf) >= 12 and len(rf) >= 12 and (t_lo - float(lf.min())) >= 24.0 and (float(rf.max()) - t_hi) >= 24.0:
                            mask_neg = cand_m
                        else:
                            mask_neg = punch_hole_mask(tone_a_mask, rng, hard_mode=True, gt_dens=gt_dens, cutoff_line=cutoff_line)
                    else:
                        mask_neg = punch_hole_mask(tone_a_mask, rng, hard_mode=True, gt_dens=gt_dens, cutoff_line=cutoff_line)
                else:
                    mask_neg = punch_hole_mask(tone_a_mask, rng, hard_mode=True, gt_dens=gt_dens, cutoff_line=cutoff_line)
            else:
                mask_neg = punch_hole_mask(tone_a_mask, rng, hard_mode=True, gt_dens=gt_dens)
            min_dot = max(140, int(h * w * 0.003))
            dot_m = ((tone_a_mask > 0) & (mask_neg == 0) & (gt_dens < 248.0) & (gt_dens > 7.0)).astype(np.uint8)
            if int(dot_m.sum()) < min_dot:
                dot_m = ((tone_a_mask > 0) & (mask_neg == 0)).astype(np.uint8)
            if int(dot_m.sum()) >= min_dot and float(gt_dens[dot_m > 0].std()) > 20.0 and rng.random() < 0.40:
                thr = float(np.percentile(gt_dens[dot_m > 0], 30 if rng.random() < 0.65 else 70))
                band = ((dot_m > 0) & ((gt_dens <= thr) if thr < 160 else (gt_dens >= thr))).astype(np.uint8)
                mask_pos = sample_human_pos_mask(band if int(band.sum()) >= min_dot else dot_m, mask_neg, rng, force_active=True, allow_zero_prob=0.0)
            else:
                mask_pos = sample_human_pos_mask(dot_m, mask_neg, rng, force_active=False, allow_zero_prob=0.45)
            tag = "v2_pure_1m" if mask_pos.sum() == 0 else "v2_pure_2m"

        # Empirical real-manga scan/web degradation (or fallback scan realism)
        if composer is not None:
            target, gt_dens = composer.apply_empirical_degradation(target, gt_dens, rng)
        elif rng.random() < 0.45:
            target, gt_dens = _apply_scan_realism(target, gt_dens, rng)

        if rng.random() < 0.40:
            lines = draw_random_ink_lines(h, w, rng).astype(np.float32)
            panel_clip = (tone_a_mask > 0) | (mask_neg > 0)
            lines = np.where(panel_clip, lines, 255.0)
            target = np.minimum(target, lines)
            img_in = np.where(mask_neg > 0, lines, target)
            tag += "+lines"
        else:
            img_in = np.where(mask_neg > 0, 255.0, target)
            tag += "+blank"

        return img_in, mask_neg, mask_pos, target, gt_dens, 1.0, tag

    def _sample_real(
        self, rng: random.Random, h_tgt: int | None = None, w_tgt: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str]:
        ht = self.crop_size if h_tgt is None else int(h_tgt)
        wt = self.crop_size if w_tgt is None else int(w_tgt)

        # Pick a real crop whose native dimensions support (ht, wt) cleanly (allowing slight <=1.15x upscale if needed)
        elig = [i for i, (sh, sw) in enumerate(self.real_sizes) if max(sh, sw) >= max(ht, wt) and min(sh, sw) >= min(ht, wt)]
        if not elig:
            elig = [i for i, (sh, sw) in enumerate(self.real_sizes) if sh * 1.15 >= ht and sw * 1.15 >= wt]
        if not elig:
            return self._sample_synthetic(rng, ht, wt)

        stem = self.real_stems[rng.choice(elig)]
        orig = np.array(Image.open(f"{stem}_orig.png").convert("L")).astype(np.float32)
        mask = (np.array(Image.open(f"{stem}_mask.png").convert("L")) > 127).astype(np.uint8)
        line_p = Path(f"{stem}_line.png")
        line = np.array(Image.open(line_p).convert("L")).astype(np.float32) if line_p.exists() else np.full_like(orig, 255.0)

        # Full D4 dihedral augmentation BEFORE rectangular crop (so portrait/landscape orientations match!)
        k_rot = rng.randint(0, 3)
        if k_rot > 0:
            orig = np.ascontiguousarray(np.rot90(orig, k_rot))
            mask = np.ascontiguousarray(np.rot90(mask, k_rot))
            line = np.ascontiguousarray(np.rot90(line, k_rot))
        if rng.random() < 0.5:
            orig, mask, line = np.ascontiguousarray(orig[:, ::-1]), np.ascontiguousarray(mask[:, ::-1]), np.ascontiguousarray(line[:, ::-1])

        h, w = orig.shape
        # Random scale augmentation (0.80x - 1.25x) or gentle fit if slightly smaller than (ht, wt)
        min_req = max(ht / max(1, h), wt / max(1, w))
        if min_req > 1.0:
            sc_r = min_req * rng.uniform(1.0, 1.06)
            nh, nw = max(ht, int(round(h * sc_r))), max(wt, int(round(w * sc_r)))
            orig = cv2.resize(orig, (nw, nh), interpolation=cv2.INTER_CUBIC)
            line = cv2.resize(line, (nw, nh), interpolation=cv2.INTER_CUBIC)
            mask = (cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
            h, w = orig.shape
        elif h >= int(ht * 1.25) and w >= int(wt * 1.25) and rng.random() < 0.45:
            sc_r = rng.uniform(max(0.80, min_req), 1.25)
            nh, nw = max(ht, int(round(h * sc_r))), max(wt, int(round(w * sc_r)))
            interp = cv2.INTER_AREA if sc_r < 1.0 else cv2.INTER_CUBIC
            orig = cv2.resize(orig, (nw, nh), interpolation=interp)
            line = cv2.resize(line, (nw, nh), interpolation=interp)
            mask = (cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
            h, w = orig.shape

        if h > ht or w > wt:
            ys, xs = np.where(mask > 0)
            if len(ys) > 0:
                k = rng.randint(0, len(ys) - 1)
                cy, cx = int(ys[k]), int(xs[k])
                jy, jx = max(24, ht // 5), max(24, wt // 5)
                y0 = max(0, min(h - ht, cy - ht // 2 + rng.randint(-jy, jy)))
                x0 = max(0, min(w - wt, cx - wt // 2 + rng.randint(-jx, jx)))
            else:
                y0 = rng.randint(0, max(0, h - ht))
                x0 = rng.randint(0, max(0, w - wt))
            orig = orig[y0 : y0 + ht, x0 : x0 + wt]
            mask = mask[y0 : y0 + ht, x0 : x0 + wt]
            line = line[y0 : y0 + ht, x0 : x0 + wt]

        if int(mask.sum()) < max(600, int(ht * wt * 0.015)):
            return self._sample_synthetic(rng, ht, wt)

        mask_neg = punch_hole_mask(mask, rng, hard_mode=self.hard_mode)
        mask_pos = sample_human_pos_mask(mask, mask_neg, rng, force_active=False, allow_zero_prob=0.45)
        tag = f"real_{ht}x{wt}_{'1m' if mask_pos.sum() == 0 else '2m'}"

        ink_in_hole = float((line[mask_neg > 0] < 210.0).mean()) if int(mask_neg.sum()) > 0 else 0.0
        use_erika = (rng.random() < 0.40) or (ink_in_hole > 0.005)
        if use_erika:
            img_in = np.where(mask_neg > 0, line, orig)
            tag += "+erika"
        else:
            img_in = np.where(mask_neg > 0, 255.0, orig)
            tag += "+blank"

        return img_in, mask_neg, mask_pos, orig, np.zeros_like(orig, dtype=np.float32), 0.0, tag

    def sample_raw(self, rng: random.Random, h: int | None = None, w: int | None = None):
        if self.real_stems and rng.random() < self.real_prob:
            return self._sample_real(rng, h, w)
        return self._sample_synthetic(rng, h, w)

    def __getitem__(self, item):
        if isinstance(item, tuple) and len(item) == 3:
            _, h, w = item
        else:
            h, w = self.crop_size, self.crop_size
        rng = random.Random()
        img_in, mask_neg, mask_pos, target, gt_dens, has_int, _ = self.sample_raw(rng, h=h, w=w)
        x = np.stack([img_in / 255.0, mask_neg.astype(np.float32), mask_pos.astype(np.float32)], axis=0)
        y = (target / 255.0)[None, :, :]
        y_int = (gt_dens / 255.0)[None, :, :]
        return (
            torch.from_numpy(x.astype(np.float32)),
            torch.from_numpy(y.astype(np.float32)),
            torch.from_numpy(y_int.astype(np.float32)),
            torch.tensor(has_int, dtype=torch.float32),
        )


# ---------------------------------------------------------------------------
# 5. Final Losses (Pixel L1 + Complex 2D FFT + DINOv3 4x Zoom Perceptual)
# ---------------------------------------------------------------------------
class ScreentoneInpaintLoss(nn.Module):
    """V15 Screentone Loss: per-sample masked Pixel L1 (with 3.5x cleanliness boost on locally dot-free
    pure-white/black plateaus inside mask_neg) + dynamic-resolution Complex 2D FFT (linear + log1p)."""

    def __init__(self, crop_size: int = 256, device: str = "cuda"):
        super().__init__()
        self._win_cache: dict[tuple[int, int], torch.Tensor] = {}
        self.to(device)

    def _get_win(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (h, w)
        win = self._win_cache.get(key)
        if win is None or win.device != device:
            wy = torch.hann_window(h, device=device)
            wx = torch.hann_window(w, device=device)
            win = (wy[:, None] * wx[None, :])[None, None]
            self._win_cache[key] = win
        return win

    @staticmethod
    def _complex_diff(zp: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
        dr = zp.real - zt.real
        di = zp.imag - zt.imag
        return torch.sqrt(dr * dr + di * di + 1e-8)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask_neg: torch.Tensor):
        pred_f, targ_f = pred.float(), target.float()
        m_neg = mask_neg.float()
        H, W = pred_f.shape[-2:]
        win_2d = self._get_win(H, W, pred_f.device)

        # Focus L1 on mask_neg + 16px seam ring; boost 3.5x on locally pure-white/pure-black dot-free plateaus!
        seam = F.max_pool2d(m_neg, kernel_size=33, stride=1, padding=16)
        pure_w = (F.avg_pool2d((targ_f > 0.992).float(), kernel_size=9, stride=1, padding=4) > 0.98).float()
        pure_b = (F.avg_pool2d((targ_f < 0.008).float(), kernel_size=9, stride=1, padding=4) > 0.98).float()
        w_map = (0.1 + 0.9 * seam) * (1.0 + 2.5 * (pure_w + pure_b) * m_neg)
        # Per-sample normalized L1 so small-hole samples get equal weight to large-hole samples
        l_l1 = (((pred_f - targ_f).abs() * w_map).sum(dim=(1, 2, 3)) / w_map.sum(dim=(1, 2, 3)).clamp_min(1.0)).mean()

        # Complex 2D FFT difference (linear + log1p) on BOTH composited full image AND masked hole,
        # PLUS phase-invariant FFT magnitude loss on the masked hole to prevent high-freq dot-contrast damping!
        comp = targ_f * (1.0 - m_neg) + pred_f * m_neg
        dcf = self._complex_diff(
            torch.fft.rfft2(comp * win_2d, norm="ortho"),
            torch.fft.rfft2(targ_f * win_2d, norm="ortho"),
        )
        zph = torch.fft.rfft2(pred_f * m_neg, norm="ortho")
        zth = torch.fft.rfft2(targ_f * m_neg, norm="ortho")
        dch = self._complex_diff(zph, zth)
        mag_p = torch.sqrt(zph.real * zph.real + zph.imag * zph.imag + 1e-8)
        mag_t = torch.sqrt(zth.real * zth.real + zth.imag * zth.imag + 1e-8)
        # AC-only phase-invariant magnitude loss (zero out DC bin [0,0] so it preserves dot sharpness without fighting DINOv3 on DC!)
        dm_lin = (mag_p - mag_t).abs()
        dm_log = (torch.log1p(mag_p * 4.0) - torch.log1p(mag_t * 4.0)).abs()
        dm_lin = dm_lin.clone(); dm_lin[:, :, 0, 0] = 0.0
        dm_log = dm_log.clone(); dm_log[:, :, 0, 0] = 0.0
        l_fft_mag = dm_lin.mean() + dm_log.mean()

        l_fft_lin = dcf.mean() + dch.mean()
        l_fft_log = torch.log1p(dcf * 4.0).mean() + torch.log1p(dch * 4.0).mean()
        l_fft = l_fft_lin + l_fft_log

        total = 1.0 * l_l1 + 2.0 * l_fft + 0.20 * l_fft_mag
        return total, {"l1": l_l1.item(), "fft": l_fft.item()}


class DINOv3ZoomPerceptualLoss(nn.Module):
    """Frozen DINOv3 patch-token perceptual loss on the 4x zoomed-out view (avg_pool2d(4) -> H, W).
    Uses mask-focused unit-sphere chord distance across layers (3, 6, 9) so gradients stay linear down to
    <1/255 intensity shifts and concentrate directly on the inpainted hole & its white/black fade transitions."""

    def __init__(self, device: str = "cuda", dtype: torch.dtype | None = torch.bfloat16, scale: int = 4, layers: tuple[int, ...] = (3, 6, 9)):
        super().__init__()
        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from toolkit.manga_lineart_dataloader_pack.draft_filter import DINOv3DraftFilter

        df = DINOv3DraftFilter(device=device)
        self.dtype = dtype or torch.float32
        self.scale = scale
        self.layers = layers
        self.num_prefix = df.num_prefix
        self.patch_size = df.patch_size
        self.backbone = df.backbone.to(device=device, dtype=self.dtype).eval().requires_grad_(False)
        self.register_buffer("mean", df.mean.to(device=device, dtype=torch.float32))
        self.register_buffer("std", df.std.to(device=device, dtype=torch.float32))

    def forward(self, comp: torch.Tensor, target: torch.Tensor, mask_neg: torch.Tensor | None = None) -> torch.Tensor:
        H, W = comp.shape[-2:]
        # Downsample 4x first (screentone-blind low-pass view), then resize to AR-preserving DINO grid (<=256px max side, mult of patch_size).
        # At 512x512, avg_pool2d(4) is 128x128 so 256x256 preserves 100% of information while cutting DINO VRAM & compute 4x!
        sc = min(1.0, 256.0 / float(max(H, W)))
        dh = max(self.patch_size, int(round(H * sc / self.patch_size)) * self.patch_size)
        dw = max(self.patch_size, int(round(W * sc / self.patch_size)) * self.patch_size)
        a = F.interpolate(F.avg_pool2d(comp.float(), self.scale, self.scale), size=(dh, dw), mode="bilinear", align_corners=False)
        b = F.interpolate(F.avg_pool2d(target.float(), self.scale, self.scale), size=(dh, dw), mode="bilinear", align_corners=False)
        xa = ((a.repeat(1, 3, 1, 1) - self.mean) / self.std).to(self.dtype)
        xb = ((b.repeat(1, 3, 1, 1) - self.mean) / self.std).to(self.dtype)
        with torch.no_grad():
            hb = self.backbone(pixel_values=xb, output_hidden_states=True).hidden_states
        ha = self.backbone(pixel_values=xa, output_hidden_states=True).hidden_states
        if mask_neg is not None:
            gh, gw = dh // self.patch_size, dw // self.patch_size
            m_tok = F.adaptive_max_pool2d(mask_neg.float(), (gh, gw)).flatten(1)
            w_tok = 0.15 + 0.85 * m_tok
        else:
            w_tok = None
        tot = comp.new_zeros((), dtype=torch.float32)
        for li in self.layers:
            fa = F.normalize(ha[li][:, self.num_prefix :, :].float(), dim=-1)
            fb = F.normalize(hb[li][:, self.num_prefix :, :].float(), dim=-1)
            chord = torch.sqrt(((fa - fb) ** 2).sum(dim=-1) + 1e-6)
            if w_tok is not None and w_tok.shape == chord.shape:
                tot = tot + ((chord * w_tok).sum(dim=1) / w_tok.sum(dim=1).clamp_min(1.0)).mean()
            else:
                tot = tot + chord.mean()
        return tot / float(len(self.layers))


# ---------------------------------------------------------------------------
# 6. Dataloader Preview & Training Entrypoint
# ---------------------------------------------------------------------------
def save_dataloader_preview(
    ds: MixedScreentoneExtenderDataset,
    out_path: Path,
    n: int = 8,
    seed: int = 77,
    buckets: list[tuple[int, int, int, float]] | None = None,
):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        if buckets:
            bh, bw, _, _ = buckets[i % len(buckets)]
        else:
            bh = bw = ds.crop_size
        if ds.real_stems and (i % 3 == 2):
            img_in, m_neg, m_pos, target, _, _, tag = ds._sample_real(rng, h_tgt=bh, w_tgt=bw)
        else:
            img_in, m_neg, m_pos, target, _, _, tag = ds._sample_synthetic(rng, h=bh, w=bw)

        ih, iw = img_in.shape[:2]
        in_rgb = np.repeat(np.clip(img_in, 0, 255).round().astype(np.uint8)[:, :, None], 3, axis=2)
        tg_rgb = np.repeat(np.clip(target, 0, 255).round().astype(np.uint8)[:, :, None], 3, axis=2)
        ov = tg_rgb.copy()
        ov[m_pos > 0] = (ov[m_pos > 0] * 0.65 + np.array([40, 210, 80]) * 0.35).astype(np.uint8)
        ov[m_neg > 0] = (tg_rgb[m_neg > 0] * 0.55 + np.array([255, 50, 50]) * 0.45).astype(np.uint8)

        # Fit panel cleanly into a fixed visual preview height (256px max side) while preserving exact AR!
        vis_sc = min(1.0, 256.0 / float(max(ih, iw)))
        vw, vh = max(64, int(round(iw * vis_sc))), max(64, int(round(ih * vis_sc)))
        im_in_p = Image.fromarray(in_rgb).resize((vw, vh), Image.Resampling.BOX if vis_sc < 1.0 else Image.Resampling.NEAREST)
        im_ov_p = Image.fromarray(ov).resize((vw, vh), Image.Resampling.BOX if vis_sc < 1.0 else Image.Resampling.NEAREST)
        im_tg_p = Image.fromarray(tg_rgb).resize((vw, vh), Image.Resampling.BOX if vis_sc < 1.0 else Image.Resampling.NEAREST)

        card = Image.new("RGB", (vw * 3 + 12, vh + 24), (24, 24, 24))
        card.paste(im_in_p, (0, 24))
        card.paste(im_ov_p, (vw + 6, 24))
        card.paste(im_tg_p, (vw * 2 + 12, 24))
        ImageDraw.Draw(card).text(
            (6, 5),
            f"#{i+1} {ih}x{iw} [{tag}] | INPUT | MASKS (R=neg,G=pos) | GT",
            fill=(240, 240, 240),
        )
        rows.append(card)

    max_cw = max(c.size[0] for c in rows)
    max_ch = max(c.size[1] for c in rows)
    cols = 2
    n_rows = (len(rows) + cols - 1) // cols
    grid = Image.new("RGB", (max_cw * cols + 10, max_ch * n_rows + (n_rows - 1) * 8), (12, 12, 12))
    for i, c in enumerate(rows):
        r, col = divmod(i, cols)
        grid.paste(c, (col * (max_cw + 10), r * (max_ch + 8)))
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

    # 11. V2 HARD: Corner-trapped gradient + panel frame + spiky hair w/ white rim + SMALL green brush mask_pos!
    yy_h, xx_h = np.mgrid[0:cs, 0:cs].astype(np.float32)
    dens_h = np.clip(40.0 + 145.0 * (yy_h / cs), 25.0, 225.0)
    u_h = (xx_h * math.cos(math.pi / 4) + yy_h * math.sin(math.pi / 4)) / 4.5
    v_h = (-xx_h * math.sin(math.pi / 4) + yy_h * math.cos(math.pi / 4)) / 4.5
    gt_hc = cv2.GaussianBlur(
        np.where(np.sqrt((u_h - np.round(u_h)) ** 2 + (v_h - np.round(v_h)) ** 2) < np.sqrt(np.clip(1.0 - dens_h / 255.0, 0.0, 1.0) / math.pi), 0.0, 255.0).astype(np.float32),
        (3, 3), 0.5,
    )
    # Outer white gutter + thick black panel border
    gt_hc[:, :16] = 255.0; gt_hc[:10, :] = 255.0; gt_hc[:, cs - 10 :] = 255.0
    gt_hc[10:15, 16 : cs - 10] = 0.0; gt_hc[10:, 16:21] = 0.0; gt_hc[10:, cs - 15 : cs - 10] = 0.0
    # Spiky black hair + white rim at bottom
    hair_pts = np.array([[52, cs], [66, int(cs * 0.72)], [84, int(cs * 0.58)], [100, int(cs * 0.70)], [132, int(cs * 0.64)], [174, int(cs * 0.70)], [198, int(cs * 0.80)], [204, cs]], np.int32)
    cv2.polylines(gt_hc, [hair_pts], False, 255.0, 10)
    cv2.fillPoly(gt_hc, [hair_pts], 0.0)
    mn_hc = np.zeros((cs, cs), dtype=np.uint8)
    cv2.ellipse(mn_hc, (int(cs * 0.77), int(cs * 0.34)), (int(cs * 0.19), int(cs * 0.28)), 0, 0, 360, 1, -1)
    cv2.ellipse(mn_hc, (int(cs * 0.86), int(cs * 0.62)), (int(cs * 0.10), int(cs * 0.28)), 0, 0, 360, 1, -1)
    mn_hc[:15, :] = 0; mn_hc[:, cs - 15 :] = 0
    mp_hc = np.zeros((cs, cs), dtype=np.uint8)
    cv2.ellipse(mp_hc, (int(cs * 0.35), int(cs * 0.30)), (int(cs * 0.13), int(cs * 0.16)), 15, 0, 360, 1, -1)
    cases.append(("V2 Hard Corner+HairRim+BrushPos", np.where(mn_hc > 0, 255.0, gt_hc), mn_hc, mp_hc, gt_hc))

    # 12. V2 HARD: 2-Tone conflict with SMALL 12% brush dab mask_pos (instead of full right zone!)
    if s_gen.csp_renderer is not None:
        mp_small = np.zeros((cs, cs), dtype=np.uint8)
        cv2.circle(mp_small, (int(cs * 0.84), int(cs * 0.32)), 20, 1, -1)
        cases.append(("V2 Hard 2Tone SmallBrushPos", np.where(m_neg_ab > 0, 255.0, gt_ab), m_neg_ab, mp_small, gt_ab))

    # 13. V2 HARD: Multi-panel gutter crop (1-mask corner hole in Panel 1 + foreign dark tone in Panel 2)
    t_p1, _ = s_gen.sample_field_with_density(cs, cs, random.Random(314))
    t_p2, _ = s_gen.sample_field_with_density(cs, cs, random.Random(271))
    gt_mp = np.full((cs, cs), 255.0, dtype=np.float32)
    gt_mp[:, :146] = t_p1[:, :146]
    gt_mp[:, 162:] = t_p2[:, 162:]
    gt_mp[:, 143:147] = 0.0; gt_mp[:, 161:165] = 0.0
    gt_mp[:10, :] = 255.0; gt_mp[10:14, :147] = 0.0; gt_mp[10:14, 161:] = 0.0
    mn_mp = np.zeros((cs, cs), dtype=np.uint8)
    cv2.ellipse(mn_mp, (124, 66), (24, 48), 0, 0, 360, 1, -1)
    mn_mp[:14, :] = 0; mn_mp[:, 143:] = 0
    cases.append(("V2 Hard MultiPanel Gutter 1M", np.where(mn_mp > 0, 255.0, gt_mp), mn_mp, np.zeros_like(mn_mp), gt_mp))

    # 14. V3 COMPLEX: Slanted 3-Panel Trapezoidal Layout + Hair w/ White Rim + Opposite Small BrushPos
    yy_v, xx_v = np.mgrid[0:cs, 0:cs].astype(np.float32)
    ang_s = math.radians(15.0)
    proj_s = (xx_v - cs * 0.56) * math.cos(ang_s) + (yy_v - cs * 0.50) * math.sin(ang_s)
    p_left = proj_s < -6.0
    p_rt = (proj_s > 6.0) & (yy_v < cs * 0.46)
    p_rb = (proj_s > 6.0) & (yy_v > cs * 0.54)
    ta_s = gt_hc.copy()  # reuse clean 45d vertical gradient tone
    tb_s = s_gen.sample_field(cs, cs, random.Random(501))
    tc_s = s_gen.sample_field(cs, cs, random.Random(502))
    gt_sl = np.full((cs, cs), 255.0, dtype=np.float32)
    gt_sl[p_left] = ta_s[p_left]
    gt_sl[p_rt] = tb_s[p_rt]
    gt_sl[p_rb] = tc_s[p_rb]
    for pm_s in (p_left, p_rt, p_rb):
        cnts_s, _ = cv2.findContours(pm_s.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(gt_sl, cnts_s, -1, 0.0, 3)
    # Corner hole hugging the slanted gutter inside Panel 1 + small opposite green brush dab on left!
    mn_sl = np.zeros((cs, cs), dtype=np.uint8)
    cv2.ellipse(mn_sl, (int(cs * 0.46), int(cs * 0.28)), (32, 46), -15, 0, 360, 1, -1)
    mn_sl &= cv2.erode(p_left.astype(np.uint8), np.ones((5, 5), np.uint8))
    mp_sl = np.zeros((cs, cs), dtype=np.uint8)
    cv2.circle(mp_sl, (int(cs * 0.18), int(cs * 0.42)), 20, 1, -1)
    mp_sl &= (p_left.astype(np.uint8) & (1 - mn_sl))
    cases.append(("V3 Slanted 3Panel+Rim+BrushPos", np.where(mn_sl > 0, 255.0, gt_sl), mn_sl, mp_sl, gt_sl))

    # 15. V3 COMPLEX: Floating Bordered Inset Panel w/ White Halo over Bleed Gradient Tone (1-Mask)
    gt_ins = cv2.GaussianBlur(
        np.where(np.sqrt((u_h - np.round(u_h)) ** 2 + (v_h - np.round(v_h)) ** 2) < np.sqrt(np.clip(1.0 - dens_h / 255.0, 0.0, 1.0) / math.pi), 0.0, 255.0).astype(np.float32),
        (3, 3), 0.5,
    )
    ins_poly = np.array([[26, 22], [116, 22], [108, 128], [18, 128]], dtype=np.int32)
    ins_m = np.zeros((cs, cs), dtype=np.uint8); cv2.fillPoly(ins_m, [ins_poly], 1)
    ins_halo = cv2.dilate(ins_m, np.ones((15, 15), np.uint8))
    gt_ins[ins_halo > 0] = 255.0
    gt_ins[ins_m > 0] = tb_s[ins_m > 0]
    cv2.polylines(gt_ins, [ins_poly], True, 0.0, 3)
    mn_ins = np.zeros((cs, cs), dtype=np.uint8)
    cv2.ellipse(mn_ins, (164, 92), (44, 58), 10, 0, 360, 1, -1)
    mn_ins &= (1 - ins_halo)
    cases.append(("V3 Inset FloatPanel Bleed 1M", np.where(mn_ins > 0, 255.0, gt_ins), mn_ins, np.zeros_like(mn_ins), gt_ins))

    # 16. V3 COMPLEX: Heavy Tapered Shuchusen Speedlines OUTSIDE Blank Hole (must NOT hallucinate lines inside!)
    gt_sp_out = cv2.GaussianBlur(
        np.where(np.sqrt((u_h - np.round(u_h)) ** 2 + (v_h - np.round(v_h)) ** 2) < np.sqrt(np.clip(1.0 - dens_h / 255.0, 0.0, 1.0) / math.pi), 0.0, 255.0).astype(np.float32),
        (3, 3), 0.5,
    )
    mn_sp = np.zeros((cs, cs), dtype=np.uint8)
    cv2.ellipse(mn_sp, (int(cs * 0.72), int(cs * 0.34)), (42, 54), 0, 0, 360, 1, -1)
    rng_sp = random.Random(888)
    sp_a = np.zeros((cs, cs), dtype=np.uint8)
    for _ in range(56):
        a = rng_sp.uniform(0.0, 2.0 * math.pi)
        r_in = cs * rng_sp.uniform(0.24, 0.48)
        hw = rng_sp.uniform(0.008, 0.024)
        poly = np.array([
            [int(cs * 0.45 + math.cos(a) * r_in), int(cs * 0.55 + math.sin(a) * r_in)],
            [int(cs * 0.45 + math.cos(a - hw) * cs * 1.4), int(cs * 0.55 + math.sin(a - hw) * cs * 1.4)],
            [int(cs * 0.45 + math.cos(a + hw) * cs * 1.4), int(cs * 0.55 + math.sin(a + hw) * cs * 1.4)],
        ], dtype=np.int32)
        cv2.fillPoly(sp_a, [poly], 255, lineType=cv2.LINE_AA)
    sp_out_f = (sp_a.astype(np.float32) / 255.0) * (mn_sp == 0).astype(np.float32)
    gt_sp_out = gt_sp_out * (1.0 - sp_out_f)
    cases.append(("V3 Speedlines OUT (Blank)", np.where(mn_sp > 0, 255.0, gt_sp_out), mn_sp, np.zeros_like(mn_sp), gt_sp_out))

    # 17. V3 COMPLEX: Tapered Motion Speedlines INSIDE Hole as Hints (must KEEP exact hinted lines!)
    gt_sp_in = cv2.GaussianBlur(
        np.where(np.sqrt((u_h - np.round(u_h)) ** 2 + (v_h - np.round(v_h)) ** 2) < np.sqrt(np.clip(1.0 - dens_h / 255.0, 0.0, 1.0) / math.pi), 0.0, 255.0).astype(np.float32),
        (3, 3), 0.5,
    )
    sp_in_f = sp_a.astype(np.float32) / 255.0
    gt_sp_in = gt_sp_in * (1.0 - sp_in_f)
    hint_in = np.where(mn_sp > 0, 255.0 * (1.0 - sp_in_f), gt_sp_in)
    cases.append(("V3 Speedlines IN (Hint Keep)", hint_in, mn_sp, np.zeros_like(mn_sp), gt_sp_in))

    # --- V15 CRITICAL FAILURE-MODE VALIDATION SUITE (from 3-agent stress audit!) ---
    def _make_dual_dot_val(H_v: int, W_v: int, dens_map: np.ndarray, pitch_v: float = 4.5) -> np.ndarray:
        yv, xv = np.mgrid[0:H_v, 0:W_v].astype(np.float32)
        uv = ((xv * math.cos(math.pi / 4) + yv * math.sin(math.pi / 4)) / pitch_v) % 1.0 - 0.5
        vv = ((-xv * math.sin(math.pi / 4) + yv * math.cos(math.pi / 4)) / pitch_v) % 1.0 - 0.5
        cov_v = np.clip(1.0 - dens_map / 255.0, 0.0, 1.0)
        rb = np.sqrt(np.clip(cov_v / math.pi, 0.0, 0.25))
        rw = np.sqrt(np.clip((1.0 - cov_v) / math.pi, 0.0, 0.25))
        u2, v2 = ((uv + 1.0) % 1.0) - 0.5, ((vv + 1.0) % 1.0) - 0.5
        blk = np.where(cov_v <= 0.5, (uv * uv + vv * vv) < (rb * rb), (u2 * u2 + v2 * v2) >= (rw * rw))
        out_v = np.where(dens_map >= 254.7, 255.0, np.where(dens_map <= 0.3, 0.0, np.where(blk, 0.0, 255.0))).astype(np.float32)
        return cv2.GaussianBlur(out_v, (3, 3), 0.4)

    # 18 & 19. Exact user failure repro: vertical gradient fading smoothly to PURE WHITE (255) plateau at y >= 72%,
    # compound 2-lobe bubble straddling the fade boundary (1-mask AND dark-top mask_pos dab!)
    ramp_w = np.clip(65.0 + (255.0 - 65.0) * np.clip(yy_h / (cs * 0.72), 0.0, 1.0), 0.0, 255.0)
    gt_fw = _make_dual_dot_val(cs, cs, ramp_w, pitch_v=4.5)
    mn_fw = np.zeros((cs, cs), dtype=np.uint8)
    cv2.ellipse(mn_fw, (int(cs * 0.44), int(cs * 0.44)), (int(cs * 0.14), int(cs * 0.20)), -10, 0, 360, 1, -1)
    cv2.ellipse(mn_fw, (int(cs * 0.54), int(cs * 0.68)), (int(cs * 0.15), int(cs * 0.18)), 10, 0, 360, 1, -1)
    mp_fw_dark = np.zeros((cs, cs), dtype=np.uint8)
    cv2.circle(mp_fw_dark, (int(cs * 0.16), int(cs * 0.12)), max(14, cs // 14), 1, -1)
    cases.append(("V15 FadeWhite 1M", np.where(mn_fw > 0, 255.0, gt_fw), mn_fw, np.zeros_like(mn_fw), gt_fw))
    cases.append(("V15 FadeWhite DarkTopPos", np.where(mn_fw > 0, 255.0, gt_fw), mn_fw, mp_fw_dark, gt_fw))

    # 20. Two huge compound bubbles (65% occluded) + dark corridor mask_pos (exact user 2-balloon composition!)
    gt_2b = gt_fw.copy()
    unt_b = np.zeros((cs, cs), dtype=np.uint8)
    cv2.ellipse(unt_b, (int(cs * 0.80), int(cs * 0.28)), (int(cs * 0.16), int(cs * 0.22)), 12, 0, 360, 1, -1)
    cv2.ellipse(unt_b, (int(cs * 0.72), int(cs * 0.54)), (int(cs * 0.16), int(cs * 0.20)), -8, 0, 360, 1, -1)
    gt_2b[unt_b > 0] = 255.0
    cnts_2b, _ = cv2.findContours(unt_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(gt_2b, cnts_2b, -1, 0.0, 2)
    mn_2b = np.zeros((cs, cs), dtype=np.uint8)
    cv2.ellipse(mn_2b, (int(cs * 0.34), int(cs * 0.44)), (int(cs * 0.14), int(cs * 0.20)), -8, 0, 360, 1, -1)
    cv2.ellipse(mn_2b, (int(cs * 0.28), int(cs * 0.68)), (int(cs * 0.16), int(cs * 0.18)), 10, 0, 360, 1, -1)
    mp_2b = np.zeros((cs, cs), dtype=np.uint8)
    cv2.circle(mp_2b, (int(cs * 0.53), int(cs * 0.16)), max(12, cs // 16), 1, -1)
    cases.append(("V15 2HugeBubbles DarkCorrPos", np.where(mn_2b > 0, 255.0, gt_2b), mn_2b, mp_2b, gt_2b))

    # 21. #1 Worst stress failure: sharp un-outlined diagonal tone <-> pure white (255) cutoff straddled by compound hole!
    gt_sc = _make_dual_dot_val(cs, cs, np.full((cs, cs), 120.0, dtype=np.float32), pitch_v=4.5)
    diag_w = ((xx_h - cs * 0.5) * math.cos(math.radians(35)) + (yy_h - cs * 0.5) * math.sin(math.radians(35))) > 0.0
    gt_sc[diag_w] = 255.0
    mp_sc = np.zeros((cs, cs), dtype=np.uint8)
    cv2.circle(mp_sc, (int(cs * 0.18), int(cs * 0.20)), max(14, cs // 14), 1, -1)
    cases.append(("V15 SharpDiagCutoff+Pos", np.where(mn_fw > 0, 255.0, gt_sc), mn_fw, mp_sc, gt_sc))

    # 22. Fade-to-Black (0) inverted white-dots-on-black + light-bottom mask_pos dab!
    ramp_b = np.clip(210.0 * np.clip((yy_h - cs * 0.28) / (cs * 0.72), 0.0, 1.0), 0.0, 255.0)
    gt_fb = _make_dual_dot_val(cs, cs, ramp_b, pitch_v=4.5)
    mp_fb = np.zeros((cs, cs), dtype=np.uint8)
    cv2.circle(mp_fb, (int(cs * 0.18), int(cs * 0.86)), max(14, cs // 14), 1, -1)
    cases.append(("V15 FadeBlack Invert+LightPos", np.where(mn_fw > 0, 255.0, gt_fb), mn_fw, mp_fb, gt_fb))

    # 23. 512x512 Fade-to-White + DarkTopPos (tracks 256->512 resolution extrapolation live!)
    yy_512 = np.mgrid[0:512, 0:512][0].astype(np.float32)
    ramp_512 = np.clip(65.0 + (255.0 - 65.0) * np.clip(yy_512 / (512.0 * 0.72), 0.0, 1.0), 0.0, 255.0)
    gt_512 = _make_dual_dot_val(512, 512, ramp_512, pitch_v=4.5)
    mn_512 = np.zeros((512, 512), dtype=np.uint8)
    cv2.ellipse(mn_512, (int(512 * 0.44), int(512 * 0.44)), (int(512 * 0.14), int(512 * 0.20)), -10, 0, 360, 1, -1)
    cv2.ellipse(mn_512, (int(512 * 0.54), int(512 * 0.68)), (int(512 * 0.15), int(512 * 0.18)), 10, 0, 360, 1, -1)
    mp_512 = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(mp_512, (int(512 * 0.16), int(512 * 0.12)), 36, 1, -1)
    cases.append(("V15 512px FadeWhite DarkPos", np.where(mn_512 > 0, 255.0, gt_512), mn_512, mp_512, gt_512))

    # 24 & 25. Real mined manga crops (held-out from cache if available)
    if len(ds.real_stems) >= 2:
        for r_i in range(2):
            img_in_r, m_neg_r, m_pos_r, gt_r, _, _, tag_r = ds._sample_real(rng)
            cases.append((f"Real #{r_i+1} ({tag_r})", img_in_r, m_neg_r, m_pos_r, gt_r))
    return cases


@torch.no_grad()
def run_validation(
    ema_net: nn.Module,
    val_cases: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
    step: int,
    out_dir: Path,
    device: str = "cuda",
    amp_dtype: torch.dtype | None = torch.bfloat16,
    writer=None,
):
    ema_net.eval()
    rows = []
    logs = []
    psnrs, lps = [], []
    use_amp = (device == "cuda") and (amp_dtype is not None)
    for name, img_in, m_neg, m_pos, gt in val_cases:
        h, w = img_in.shape
        x = np.stack([img_in / 255.0, m_neg.astype(np.float32), m_pos.astype(np.float32)], axis=0)
        xt = torch.from_numpy(x[None].astype(np.float32)).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=use_amp):
            pred = ema_net(xt)[0, 0].float().clamp(0.0, 1.0).cpu().numpy() * 255.0
        comp = np.where(m_neg > 0, pred, img_in)

        psnr_str = ""
        if gt is not None:
            m_b = m_neg > 0
            mse = float(np.mean((comp[m_b] - gt[m_b]) ** 2))
            psnr = 99.0 if mse < 1e-6 else float(10.0 * math.log10((255.0 ** 2) / mse))
            lp_c = cv2.GaussianBlur(comp.astype(np.float32), (7, 7), 1.8)
            lp_g = cv2.GaussianBlur(gt.astype(np.float32), (7, 7), 1.8)
            lp_err = float(np.sqrt(np.mean((lp_c[m_b] - lp_g[m_b]) ** 2)))
            psnr_str = f" PSNR={psnr:.1f}dB LP={lp_err:.1f}"
            logs.append(f"{name}={psnr:.1f}dB(LP={lp_err:.1f})")
            psnrs.append(psnr)
            lps.append(lp_err)
            if writer is not None:
                slug = "".join(c if c.isalnum() else "_" for c in name).strip("_")
                writer.add_scalar(f"val_psnr/{slug}", psnr, step)
                writer.add_scalar(f"val_lp/{slug}", lp_err, step)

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
    if writer is not None:
        if psnrs:
            writer.add_scalar("val/mean_psnr", float(np.mean(psnrs)), step)
            writer.add_scalar("val/mean_lp", float(np.mean(lps)), step)
        writer.add_image("val/grid", np.array(grid), step, dataformats="HWC")
        writer.flush()
    print(f"[VAL step {step:6d}] " + (" | ".join(logs) if logs else "saved"), flush=True)


@torch.no_grad()
def save_train_preview(x: torch.Tensor, pred: torch.Tensor, y: torch.Tensor, step: int, out_dir: Path, pred_int: torch.Tensor | None = None):
    """Save live training batch preview (INPUT | [PRED_INT |] PRED_COMP | GT) supporting arbitrary rectangular (H, W)."""
    b = min(x.shape[0], 4)
    cards = []
    for i in range(b):
        im_in = (x[i, 0].detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        m_neg = (x[i, 1].detach().float().cpu().numpy() > 0.5)
        pr = (pred[i, 0].detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        gt = (y[i, 0].detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        cp = np.where(m_neg, pr, im_in)
        ih, iw = im_in.shape[:2]
        if pred_int is not None:
            pi = (pred_int[i, 0].detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            card = Image.new("RGB", (iw * 4 + 18, ih + 22), (24, 24, 24))
            card.paste(Image.fromarray(im_in).convert("RGB"), (0, 22))
            card.paste(Image.fromarray(pi).convert("RGB"), (iw + 6, 22))
            card.paste(Image.fromarray(cp).convert("RGB"), (iw * 2 + 12, 22))
            card.paste(Image.fromarray(gt).convert("RGB"), (iw * 3 + 18, 22))
            ImageDraw.Draw(card).text((6, 4), f"TRAIN step {step} #{i} ({ih}x{iw}) | INPUT | PRED_INT | PRED | GT", fill=(240, 240, 240))
        else:
            card = Image.new("RGB", (iw * 3 + 12, ih + 22), (24, 24, 24))
            card.paste(Image.fromarray(im_in).convert("RGB"), (0, 22))
            card.paste(Image.fromarray(cp).convert("RGB"), (iw + 6, 22))
            card.paste(Image.fromarray(gt).convert("RGB"), (iw * 2 + 12, 22))
            ImageDraw.Draw(card).text((6, 4), f"TRAIN step {step} #{i} ({ih}x{iw}) | INPUT | PRED | GT", fill=(240, 240, 240))
        cards.append(card)
    cw, ch = cards[0].size
    grid = Image.new("RGB", (cw, len(cards) * ch + (len(cards) - 1) * 6), (12, 12, 12))
    for i, c in enumerate(cards):
        grid.paste(c, (0, i * (ch + 6)))
    grid.save(out_dir / f"train_step_{step:06d}.png")


DEFAULT_MULTIRES_BUCKETS = (
    "256x256:2:0.28,384x256:2:0.12,256x384:2:0.12,"
    "384x384:1:0.20,512x384:1:0.09,384x512:1:0.09,448x448:1:0.10"
)


def parse_args():
    ap = argparse.ArgumentParser(description="Train MangaTone (Two-Path Axial-FFT + Intensity-ViT) screentone inpainter")
    ap.add_argument("--manga-dir", type=str, default="", help="Optional manga pages dir for --mine-real")
    ap.add_argument("--real-cache", type=str, default="", help="Optional mined real manga cache dir(s), comma-separated")
    ap.add_argument("--csp-path", type=str, default="", help="Optional external screentone renderer path (loaded dynamically)")
    ap.add_argument("--asset-bank", type=str, default="output/manga_composition_bank", help="Prebuilt continuous statistical composition manifold dir (built via scripts/build_manga_bank.py)")
    ap.add_argument("--out-dir", type=str, default="output/mangatone")
    ap.add_argument("--tb-dir", type=str, default="", help="Optional separate TensorBoard log dir (e.g. /content/tb/run on Colab SSD)")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable activation checkpointing in FFT blocks (saves VRAM on 8GB GPUs)")
    ap.add_argument("--resume", type=str, default="", help="Optional .pt or .safetensors weights to initialize from (strict=False)")
    ap.add_argument("--auto-resume", action="store_true", help="Automatically resume full training state from <out-dir>/training_state.pt")
    ap.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Mixed precision mode")
    ap.add_argument("--val-mountain", type=str, default="", help="Optional real manga validation image #1")
    ap.add_argument("--val-dense", type=str, default="", help="Optional real manga validation image #2")
    ap.add_argument("--mine-real", type=int, default=0, help="Mine N real manga screentone crops into --real-cache and exit")
    ap.add_argument("--mine-size", type=int, default=640, help="Crop size for --mine-real (default 640 for multi-res 256..512+ training)")
    ap.add_argument("--preview-data", type=int, default=0, help="Save N dataloader preview samples and exit")
    ap.add_argument("--preview-out", type=str, default="")
    ap.add_argument("--int-weight", type=float, default=1.0, help="Hole-weighted KL+L1 synthetic gt_density probe weight (0 on real data)")
    ap.add_argument("--dino-weight", type=float, default=0.0, help="Optional DINOv3 L3,6,9 4x zoomed-out patch-token perceptual loss weight (e.g. 0.35)")
    ap.add_argument("--dino-scale", type=int, default=4, help="Downsample factor before DINOv3 perceptual loss (default 4)")
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--multi-res", action="store_true", help="Enable multi-resolution & rectangular AR bucketed training (256x256..512x512)")
    ap.add_argument("--res-buckets", type=str, default=DEFAULT_MULTIRES_BUCKETS, help="Custom HxW:BS:WEIGHT bucket schedule when --multi-res is set")
    ap.add_argument("--real-prob", type=float, default=0.35)
    ap.add_argument("--hard-mode", action="store_true", help="Focus synthetic data on tight moire pitches, strong gradients, crisp halftones, and warps")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=25, help="Print & TensorBoard log interval in steps")
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def _load_weights(path: str | Path, device: str) -> dict[str, torch.Tensor]:
    p = Path(path)
    if p.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(p), device=device)
    sd = torch.load(p, map_location=device, weights_only=True)
    if isinstance(sd, dict) and ("ema" in sd or "model" in sd):
        sd = sd["ema"] if "ema" in sd else sd["model"]
    return sd


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.mine_real > 0:
        mine_real_manga_tones(
            Path(args.manga_dir), Path(args.real_cache.split(",")[0].strip()),
            target_count=args.mine_real, crop_size=args.mine_size, seed=args.seed,
        )
        if args.preview_data == 0:
            return

    buckets = parse_res_buckets(args.res_buckets) if args.multi_res else None
    ds = MixedScreentoneExtenderDataset(
        real_cache_dir=args.real_cache if args.real_cache else None,
        csp_path=Path(args.csp_path) if args.csp_path else None,
        asset_bank_dir=Path(args.asset_bank) if args.asset_bank else None,
        crop_size=args.crop_size,
        real_prob=args.real_prob,
        length=args.steps * max(args.batch_size, 2) * args.grad_accum + 1000,
        hard_mode=args.hard_mode,
    )

    if args.preview_data > 0:
        out_p = Path(args.preview_out) if args.preview_out else Path(args.out_dir) / "dataloader_preview.png"
        save_dataloader_preview(ds, out_p, n=args.preview_data, seed=args.seed, buckets=buckets)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda" or args.amp == "fp32":
        amp_dtype = None
    elif args.amp == "bf16":
        amp_dtype = torch.bfloat16
    elif args.amp == "fp16":
        amp_dtype = torch.float16
    else:
        native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    use_amp = (device == "cuda") and (amp_dtype is not None)
    use_scaler = (device == "cuda") and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    print(f"Device: {device} | AMP: {amp_dtype if use_amp else 'fp32'} | GradScaler: {use_scaler}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = Path(args.tb_dir) if args.tb_dir else (out_dir / "tb")
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir)) if SummaryWriter is not None else None
    if writer is not None:
        print(f"TensorBoard logging -> {tb_dir}", flush=True)

    net = MangaToneNet(MangaToneConfig(), grad_ckpt=args.grad_ckpt).to(device)
    if args.resume:
        sd = _load_weights(args.resume, device=device)
        cur_sd = net.state_dict()
        for k in list(sd.keys()):
            if k in cur_sd and cur_sd[k].shape != sd[k].shape:
                sd.pop(k)
        incompat = net.load_state_dict(sd, strict=False)
        print(
            f"Resumed weights from {args.resume} "
            f"(missing={len(incompat.missing_keys)}, unexpected={len(incompat.unexpected_keys)})",
            flush=True,
        )
    ema_net = copy.deepcopy(net).eval().requires_grad_(False)
    print(f"{net.__class__.__name__} params: {sum(p.numel() for p in net.parameters()):,} | real cache: {len(ds.real_stems)}", flush=True)

    if buckets is not None:
        b_sampler = MultiResBucketBatchSampler(buckets, num_batches=args.steps * args.grad_accum + 100, seed=args.seed)
        print("Multi-Res AR Buckets enabled: " + ", ".join(f"{h}x{w}(bs={bs},w={wt:.2f})" for h, w, bs, wt in buckets), flush=True)
        dl = DataLoader(
            ds,
            batch_sampler=b_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
        )
    else:
        dl = DataLoader(
            ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
        )
    dl_iter = iter(dl)
    crit = ScreentoneInpaintLoss(crop_size=args.crop_size, device=device)
    dino_crit = DINOv3ZoomPerceptualLoss(device=device, dtype=amp_dtype, scale=args.dino_scale) if args.dino_weight > 0.0 else None
    if dino_crit is not None:
        print(f"DINOv3ZoomPerceptualLoss enabled: scale={args.dino_scale}x | weight={args.dino_weight} | layers={dino_crit.layers}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.min_lr)

    start_step = 0
    state_path = out_dir / "training_state.pt"
    if args.auto_resume and state_path.exists():
        st_ck = torch.load(state_path, map_location=device, weights_only=False)
        net.load_state_dict(st_ck["net"])
        ema_net.load_state_dict(st_ck["ema"])
        opt.load_state_dict(st_ck["opt"])
        sched.load_state_dict(st_ck["sched"])
        if use_scaler and "scaler" in st_ck and st_ck["scaler"]:
            scaler.load_state_dict(st_ck["scaler"])
        start_step = int(st_ck["step"])
        print(f"Auto-resumed full training state from {state_path} at step {start_step}/{args.steps}", flush=True)

    val_cases = build_val_cases(ds, mountain_img=args.val_mountain, dense_img=args.val_dense)
    if start_step == 0:
        run_validation(ema_net, val_cases, step=0, out_dir=out_dir, device=device, amp_dtype=amp_dtype, writer=writer)

    running = {"loss": 0.0, "l1": 0.0, "fft": 0.0, "int": 0.0, "dino": 0.0}
    n_acc = 0
    prev_hw: tuple[int, int] | None = None
    t0 = time.time()
    print(f"Starting training loop at step {start_step + 1}..{args.steps} (log_every={args.log_every})...", flush=True)
    for step in range(start_step + 1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        pred_int = None
        for _ in range(args.grad_accum):
            try:
                x, y, y_int, has_int = next(dl_iter)
            except StopIteration:
                dl_iter = iter(dl)
                x, y, y_int, has_int = next(dl_iter)
            cur_hw = (int(x.shape[-2]), int(x.shape[-1]))
            if device == "cuda" and prev_hw is not None and cur_hw != prev_hw and torch.cuda.memory_reserved() > 6_400_000_000:
                torch.cuda.empty_cache()
            prev_hw = cur_hw
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_int = y_int.to(device, non_blocking=True)
            has_int = has_int.to(device, non_blocking=True)
            m_neg = x[:, 1:2]

            with torch.amp.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=use_amp):
                pred, pred_int_logits = net(x, return_intensity_logits=True)
            pred_int = torch.sigmoid(pred_int_logits.float())
            loss, st = crit(pred, y, m_neg)

            int_val = 0.0
            if args.int_weight > 0.0:
                # Non-negative KL divergence on int_probe logits + 0.5*L1 (eliminates 25x sigmoid+L2 vanishing near 0 & 255!)
                yi_f = y_int.float().clamp(0.0, 1.0)
                bce = F.binary_cross_entropy_with_logits(pred_int_logits.float(), yi_f, reduction="none")
                yc = yi_f.clamp(1e-6, 1.0 - 1e-6)
                ent = -(yc * yc.log() + (1.0 - yc) * (1.0 - yc).log())
                kl_l1 = (bce - ent).clamp_min(0.0) + 0.5 * (pred_int - yi_f).abs()
                w_int = (0.05 + 0.95 * m_neg.float()) * has_int.view(-1, 1, 1, 1)
                valid = (has_int > 0.5).float()
                per_sample = (kl_l1 * w_int).sum(dim=(1, 2, 3)) / w_int.sum(dim=(1, 2, 3)).clamp_min(1.0)
                l_int = (per_sample * valid).sum() / valid.sum().clamp_min(1.0)
                loss = loss + args.int_weight * l_int
                int_val = l_int.item()

            dino_val = 0.0
            if dino_crit is not None:
                comp = y.float() * (1.0 - m_neg.float()) + pred.float() * m_neg.float()
                l_dino = dino_crit(comp, y.float(), m_neg)
                loss = loss + args.dino_weight * l_dino
                dino_val = l_dino.item()

            scaler.scale(loss / args.grad_accum).backward()

            running["loss"] += loss.item() / args.grad_accum
            running["int"] += int_val / args.grad_accum
            running["dino"] += dino_val / args.grad_accum
            for k, v in st.items():
                running[k] += v / args.grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        with torch.no_grad():
            d = min(0.995, (1.0 + step) / (10.0 + step))
            for pe, p in zip(ema_net.parameters(), net.parameters()):
                pe.mul_(d).add_(p, alpha=1.0 - d)
        n_acc += 1

        if step == start_step + 1 or step % args.log_every == 0:
            it_s = float(n_acc) / max(time.time() - t0, 1e-5)
            avg = {k: v / max(n_acc, 1) for k, v in running.items()}
            lr_now = sched.get_last_lr()[0]
            int_w = args.int_weight * avg["int"]
            dino_s = f" dino={avg['dino']:.4f}[w={args.dino_weight*avg['dino']:.4f}]" if dino_crit is not None else ""
            print(
                f"step {step:6d}/{args.steps} | lr={lr_now:.2e} | {it_s:.2f} step/s | "
                f"loss={avg['loss']:.4f} (l1={avg['l1']:.4f} fft={avg['fft']:.4f} "
                f"int_kl={avg['int']:.5f}[w={int_w:.4f}]{dino_s})",
                flush=True,
            )
            if writer is not None:
                writer.add_scalar("train/loss", avg["loss"], step)
                writer.add_scalar("train/l1", avg["l1"], step)
                writer.add_scalar("train/fft", avg["fft"], step)
                writer.add_scalar("train/lr", lr_now, step)
                writer.add_scalar("train/step_per_sec", it_s, step)
                writer.add_scalar("train/int_kl", avg["int"], step)
                writer.add_scalar("train/int_weighted", int_w, step)
                if dino_crit is not None:
                    writer.add_scalar("train/dino", avg["dino"], step)
                    writer.add_scalar("train/dino_weighted", args.dino_weight * avg["dino"], step)
                writer.flush()
            running = {k: 0.0 for k in running}
            n_acc = 0
            t0 = time.time()

        if step % args.val_every == 0 or step == args.steps:
            save_train_preview(x, pred, y, step=step, out_dir=out_dir, pred_int=pred_int)
            run_validation(ema_net, val_cases, step=step, out_dir=out_dir, device=device, amp_dtype=amp_dtype, writer=writer)

        if step % args.save_every == 0 or step == args.steps:
            torch.save(ema_net.state_dict(), out_dir / f"lama_screentone_step{step:06d}.pt")
            torch.save(ema_net.state_dict(), out_dir / "lama_screentone_latest.pt")
            torch.save(
                {
                    "step": step,
                    "net": net.state_dict(),
                    "ema": ema_net.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "scaler": scaler.state_dict() if use_scaler else None,
                },
                state_path,
            )


if __name__ == "__main__":
    main()
