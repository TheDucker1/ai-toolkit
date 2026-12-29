"""Decoder-only finetuning for FLUX.3 Image VAE (flux2-vae.safetensors).

Freezes the encoder and latent BatchNorm 100% so the latent space remains
bit-for-bit compatible with FLUX.3 Klein and any already-trained LoRAs.
Trains ONLY `vae.decoder` on a 3-way mix:
  1. High-quality lossless RGB anchor (e.g. DIV2K_train_HR) -- zero-chroma OFF
  2. Real manga pages (mangads_flat) -- zero-chroma ON for B&W, OFF for color covers
  3. On-the-fly hard screentone synthesis via external CSPMangaFilter -- zero-chroma ON

Saves drop-in ComfyUI-compatible `.safetensors` checkpoints (original file with
only `decoder.*` keys replaced by the EMA finetuned decoder).
"""

from __future__ import annotations

import argparse
import copy
import math
import os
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
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "toolkit") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "toolkit"))

from extensions_built_in.diffusion_models.flux3.src.image_vae import Flux3ImageVAE
from toolkit.models.v2.vae.flux2_kl import convert_diffusers_state_dict

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# ---------------------------------------------------------------------------
# External CSP Screentone Hard-Case Synthesizer (dynamically imported)
# ---------------------------------------------------------------------------
class HardScreentoneGenerator:
    """Generates weighted hard/medium/easy screentone patches using an external
    CSPMangaFilter installation (never vendored in this repo)."""

    def __init__(self, csp_path: str | Path, crop_size: int = 256):
        self.csp_path = Path(csp_path)
        if not self.csp_path.exists():
            raise FileNotFoundError(f"CSP filter path not found: {self.csp_path}")
        if str(self.csp_path) not in sys.path:
            sys.path.insert(0, str(self.csp_path))
        from screentone import ToneRenderer, ToneSettings, composite

        self.ToneSettings = ToneSettings
        self.composite = composite
        self.renderer = ToneRenderer()
        self.crop_size = crop_size

    def _render_tone(
        self,
        src_gray: np.ndarray,
        pitch_px: float,
        angle: int,
        pattern: int = 1,
        offset: tuple[float, float] = (0.0, 0.0),
        force_binary_below_4: bool = False,
    ) -> np.ndarray:
        """Render a CSP screentone at any pixel pitch (including <4px where CSP
        normally switches to flat DIRECT)."""
        h, w = src_gray.shape[:2]
        if pitch_px >= 4.0 or pattern == 7:
            settings = self.ToneSettings(
                pattern=pattern,
                density_mode="image",
                frequency=60.0,
                dpi=max(60.0, 60.0 * pitch_px),
                angle=int(angle) % 360,
                offset=offset,
                zoom=1.0,
                style=1,
                encoding="gray",
                binary_output=False,
            )
            try:
                planes = self.renderer.render(settings, (h, w), color=src_gray)
            except ValueError:
                settings = self.ToneSettings(
                    pattern=1,
                    density_mode="image",
                    frequency=60.0,
                    dpi=max(60.0, 60.0 * pitch_px),
                    angle=int(angle) % 360,
                    offset=offset,
                    zoom=1.0,
                    style=1,
                    encoding="gray",
                    binary_output=False,
                )
                planes = self.renderer.render(settings, (h, w), color=src_gray)
            return self.composite(planes, backdrop=255, mode="normal", opacity=256)

        # Sub-4px tight pitch: render at 2x-3x resolution and downsample cleanly
        scale = 3 if pitch_px < 2.8 else 2
        src_hi = cv2.resize(src_gray, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)
        settings = self.ToneSettings(
            pattern=pattern,
            density_mode="image",
            frequency=60.0,
            dpi=60.0 * (pitch_px * scale),
            angle=int(angle) % 360,
            offset=(offset[0] * scale, offset[1] * scale),
            zoom=1.0,
            style=1,
            encoding="gray",
            binary_output=False,
        )
        try:
            planes = self.renderer.render(settings, (h * scale, w * scale), color=src_hi)
        except ValueError:
            settings = self.ToneSettings(
                pattern=1,
                density_mode="image",
                frequency=60.0,
                dpi=60.0 * (pitch_px * scale),
                angle=int(angle) % 360,
                offset=(offset[0] * scale, offset[1] * scale),
                zoom=1.0,
                style=1,
                encoding="gray",
                binary_output=False,
            )
            planes = self.renderer.render(settings, (h * scale, w * scale), color=src_hi)
        hi = self.composite(planes, backdrop=255, mode="normal", opacity=256)
        out = cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA)
        if force_binary_below_4:
            # Hard 1-bit threshold for ultra-tight binary dots
            out = np.where(out >= 128, 255, 0).astype(np.uint8)
        return out

    def _make_density_field(self, h: int, w: int, rng: random.Random, mode: str) -> np.ndarray:
        if mode == "steep_grad":
            # Dark-to-light gradient (like dense manga mood backgrounds)
            lo = rng.uniform(5, 45)
            hi = rng.uniform(210, 255)
            if rng.random() < 0.5:
                lo, hi = hi, lo
            theta = rng.uniform(0, 2 * math.pi)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            proj = (xx / w - 0.5) * math.cos(theta) + (yy / h - 0.5) * math.sin(theta)
            proj = (proj - proj.min()) / max(proj.max() - proj.min(), 1e-5)
            # Optional non-linear gamma curve
            gamma = rng.choice([0.6, 0.8, 1.0, 1.0, 1.4, 1.8])
            field = lo + (hi - lo) * (proj ** gamma)
            return np.clip(field, 0, 255).round().astype(np.uint8)
        if mode == "radial_grad":
            cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            r = r / max(r.max(), 1e-5)
            lo, hi = rng.uniform(10, 60), rng.uniform(200, 255)
            if rng.random() < 0.5:
                lo, hi = hi, lo
            return np.clip(lo + (hi - lo) * r, 0, 255).round().astype(np.uint8)
        if mode == "ultra_dense":
            # 70%-95% black -> tiny white pinholes on black
            val = int(rng.uniform(12, 76))
            return np.full((h, w), val, dtype=np.uint8)
        if mode == "ultra_sparse":
            # 5%-20% black -> tiny black pinholes on white
            val = int(rng.uniform(204, 242))
            return np.full((h, w), val, dtype=np.uint8)
        # uniform moderate
        val = int(rng.uniform(76, 200))
        return np.full((h, w), val, dtype=np.uint8)

    def _add_manga_cutouts_and_ink(self, img: np.ndarray, rng: random.Random) -> np.ndarray:
        """Overlay crisp black ink strokes and white speech-bubble cutouts over tone."""
        out = img.copy()
        h, w = out.shape[:2]
        # White speech-bubble cutout with black border
        if rng.random() < 0.65:
            cx, cy = rng.randint(w // 6, 5 * w // 6), rng.randint(h // 6, 5 * h // 6)
            rx, ry = rng.randint(w // 8, w // 3), rng.randint(h // 8, h // 3)
            ang = rng.randint(0, 180)
            cv2.ellipse(out, (cx, cy), (rx, ry), ang, 0, 360, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.ellipse(out, (cx, cy), (rx, ry), ang, 0, 360, (0, 0, 0), rng.randint(1, 3), lineType=cv2.LINE_AA)
        # Sharp black ink lines / hatching
        for _ in range(rng.randint(2, 7)):
            p1 = (rng.randint(0, w - 1), rng.randint(0, h - 1))
            p2 = (rng.randint(0, w - 1), rng.randint(0, h - 1))
            col = (0, 0, 0) if rng.random() < 0.8 else (255, 255, 255)
            cv2.line(out, p1, p2, col, rng.randint(1, 4), lineType=cv2.LINE_AA)
        return out

    def sample(self, rng: random.Random) -> np.ndarray:
        h = w = self.crop_size
        tier_roll = rng.random()
        offset = (rng.uniform(0.0, 16.0), rng.uniform(0.0, 16.0))

        # --- TIER 1 (65%): Hard collapse / aliasing, tight lines & extreme density cases ---
        if tier_roll < 0.65:
            sub = rng.random()
            if sub < 0.50:
                # Dead-zone 45 deg harmonics: 2.6-3.5px (stride-4) or 4.6-6.4px (stride-8)
                pitch = rng.uniform(2.6, 3.5) if rng.random() < 0.45 else rng.uniform(4.6, 6.4)
                angle = 45 if rng.random() < 0.85 else rng.choice([43, 44, 46, 47])
                dmode = rng.choices(
                    ["steep_grad", "ultra_dense", "ultra_sparse", "uniform"],
                    weights=[0.45, 0.20, 0.15, 0.20],
                )[0]
                src = self._make_density_field(h, w, rng, dmode)
                pat = rng.choices([1, 2], weights=[0.75, 0.25])[0]
                img = self._render_tone(src, pitch, angle, pattern=pat, offset=offset, force_binary_below_4=(rng.random() < 0.5))
                if rng.random() < 0.30:
                    img = self._add_manga_cutouts_and_ink(img, rng)
                return img

            if sub < 0.72:
                # Tight parallel lines (pattern 4) at 0/45/90/30/60 deg (stride-4/8 line harmonics)
                pitch = rng.uniform(2.8, 6.5)
                angle = rng.choice([0, 0, 45, 45, 30, 60, rng.randint(0, 89)])
                dmode = rng.choices(
                    ["steep_grad", "ultra_dense", "ultra_sparse", "uniform"],
                    weights=[0.50, 0.20, 0.15, 0.15],
                )[0]
                src = self._make_density_field(h, w, rng, dmode)
                img = self._render_tone(src, pitch, angle, pattern=4, offset=offset, force_binary_below_4=(rng.random() < 0.4))
                if rng.random() < 0.25:
                    img = self._add_manga_cutouts_and_ink(img, rng)
                return img

            if sub < 0.88:
                # Overlapping double-tone (moire): multiply two tight tones at different angles/pitches
                src1 = self._make_density_field(h, w, rng, rng.choice(["steep_grad", "uniform", "ultra_sparse"]))
                src2 = self._make_density_field(h, w, rng, rng.choice(["steep_grad", "uniform", "ultra_sparse"]))
                p1 = rng.uniform(2.5, 6.5)
                p2 = rng.uniform(3.0, 8.0)
                a1 = rng.choice([45, 0, 30, 60])
                a2 = (a1 + rng.choice([15, 30, 45, 90])) % 360
                t1 = self._render_tone(src1, p1, a1, pattern=1, offset=offset)
                t2 = self._render_tone(src2, p2, a2, pattern=rng.choice([1, 3, 4]), offset=(rng.uniform(0, 16), rng.uniform(0, 16)))
                img = ((t1.astype(np.uint16) * t2.astype(np.uint16)) // 255).astype(np.uint8)
                if rng.random() < 0.35:
                    img = self._add_manga_cutouts_and_ink(img, rng)
                return img

            # Sharp ink + white cutouts over tight 2.5-6.5px gradient
            src = self._make_density_field(h, w, rng, rng.choice(["steep_grad", "ultra_dense"]))
            pitch = rng.uniform(2.5, 6.5)
            img = self._render_tone(src, pitch, 45, pattern=1, offset=offset, force_binary_below_4=(rng.random() < 0.4))
            return self._add_manga_cutouts_and_ink(img, rng)

        # --- TIER 2 (25%): Medium-hard geometry (non-45, lines/noise, rotated/scaled, split) ---
        if tier_roll < 0.90:
            sub = rng.random()
            if sub < 0.35:
                # Non-45 tight angles (any 1-deg angle!) + diverse patterns
                pat = rng.choice([1, 2, 3, 4, 5, 6, 7])
                pitch = rng.uniform(2.2, 6.5)
                angle = rng.choice([0, 15, 30, 60, 75, rng.randint(0, 89)])
                src = self._make_density_field(h, w, rng, rng.choice(["steep_grad", "ultra_dense", "uniform", "radial_grad"]))
                return self._render_tone(src, pitch, angle, pattern=pat, offset=offset, force_binary_below_4=(rng.random() < 0.3))

            if sub < 0.70:
                # Rotated / non-integer scaled crop (creates realistic sub-pixel anti-aliased beats)
                pad = int(h * 1.5)
                src = self._make_density_field(pad, pad, rng, rng.choice(["steep_grad", "ultra_dense", "uniform"]))
                pitch = rng.uniform(3.5, 9.0)
                big = self._render_tone(src, pitch, rng.choice([45, 0, 30]), pattern=rng.choice([1, 2, 3]), offset=offset)
                rot = rng.uniform(-25.0, 25.0)
                sc = rng.uniform(0.55, 0.95)
                M = cv2.getRotationMatrix2D((pad / 2.0, pad / 2.0), rot, sc)
                warped = cv2.warpAffine(big, M, (pad, pad), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
                y0 = (pad - h) // 2
                x0 = (pad - w) // 2
                return warped[y0 : y0 + h, x0 : x0 + w]

            # Split / multi-region patch (two different screentones meeting at a crisp boundary)
            src1 = self._make_density_field(h, w, rng, rng.choice(["steep_grad", "ultra_dense", "uniform"]))
            src2 = self._make_density_field(h, w, rng, rng.choice(["steep_grad", "ultra_sparse", "uniform"]))
            t1 = self._render_tone(src1, rng.uniform(2.5, 6.5), 45, pattern=1, offset=offset)
            t2 = self._render_tone(src2, rng.uniform(3.0, 9.0), rng.choice([0, 30, 45, 60]), pattern=rng.choice([1, 3, 7]), offset=(rng.uniform(0, 16), rng.uniform(0, 16)))
            split_x = rng.randint(w // 4, 3 * w // 4)
            out = t1.copy()
            if rng.random() < 0.5:
                out[:, split_x:] = t2[:, split_x:]
            else:
                out[split_x:, :] = t2[split_x:, :]
            return out

        # --- TIER 3 (20%): Broad coverage (coarser pitches, soft/radial gradients) ---
        pitch = rng.uniform(6.5, 13.0)
        angle = rng.choice([45, 45, 0, 15, 30, 60, 75, rng.randint(0, 89)])
        pat = rng.choice([1, 1, 2, 3, 4, 5, 7])
        src = self._make_density_field(h, w, rng, rng.choice(["uniform", "radial_grad", "steep_grad"]))
        return self._render_tone(src, pitch, angle, pattern=pat, offset=offset)


# ---------------------------------------------------------------------------
# Mixed Dataset (DIV2K + Real Manga + Hard CSP)
# ---------------------------------------------------------------------------
def list_images(root: Path) -> list[Path]:
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


class MixedVAEDecoderDataset(Dataset):
    def __init__(
        self,
        div2k_files: list[Path],
        manga_files: list[Path],
        csp_path: str | Path,
        crop_size: int = 256,
        weights: tuple[float, float, float] = (0.30, 0.30, 0.40),
        length: int = 100_000,
    ):
        self.div2k_files = div2k_files
        self.manga_files = manga_files
        self.csp_path = Path(csp_path)
        self.crop_size = crop_size
        w_sum = sum(weights)
        self.w_div2k = weights[0] / w_sum
        self.w_manga = weights[1] / w_sum
        self.length = length
        self._csp: HardScreentoneGenerator | None = None

    def _get_csp(self) -> HardScreentoneGenerator:
        if self._csp is None:
            self._csp = HardScreentoneGenerator(self.csp_path, crop_size=self.crop_size)
        return self._csp

    def __len__(self) -> int:
        return self.length

    def _sample_div2k(self, rng: random.Random) -> tuple[np.ndarray, bool]:
        p = rng.choice(self.div2k_files)
        im = Image.open(p).convert("RGB")
        w, h = im.size
        cs = self.crop_size
        # Optional slight scale jitter (0.5x - 1.0x) when image is large enough
        if min(w, h) >= cs * 2 and rng.random() < 0.35:
            scale = rng.uniform(0.5, 0.95)
            nw, nh = max(cs, int(w * scale)), max(cs, int(h * scale))
            im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            w, h = nw, nh
        if w < cs or h < cs:
            scale = max(cs / w, cs / h)
            im = im.resize((int(math.ceil(w * scale)), int(math.ceil(h * scale))), Image.Resampling.LANCZOS)
            w, h = im.size
        x0 = rng.randint(0, w - cs)
        y0 = rng.randint(0, h - cs)
        crop = np.array(im.crop((x0, y0, x0 + cs, y0 + cs)))
        if rng.random() < 0.5:
            crop = np.ascontiguousarray(crop[:, ::-1])
        if rng.random() < 0.25:
            crop = np.ascontiguousarray(crop[::-1, :])
        return crop, False

    def _sample_manga(self, rng: random.Random) -> tuple[np.ndarray, bool]:
        cs = self.crop_size
        for _ in range(8):
            p = rng.choice(self.manga_files)
            try:
                im = Image.open(p).convert("RGB")
            except Exception:
                continue
            w, h = im.size
            if min(w, h) < cs:
                continue
            # 30% slight downscale (anti-aliased web-res dots), 70% strict native 1:1 pixels
            if min(w, h) >= int(cs * 1.6) and rng.random() < 0.30:
                scale = rng.uniform(0.55, 0.92)
                nw, nh = max(cs, int(w * scale)), max(cs, int(h * scale))
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
                w, h = nw, nh
            # Try up to 4 crops to skip pure-white/empty margins
            arr = np.array(im)
            for _ in range(4):
                x0 = rng.randint(0, w - cs)
                y0 = rng.randint(0, h - cs)
                crop = arr[y0 : y0 + cs, x0 : x0 + cs]
                if crop.std() >= 14.0:
                    if rng.random() < 0.5:
                        crop = np.ascontiguousarray(crop[:, ::-1])
                    # Auto-detect grayscale vs color manga cover!
                    c_diff = max(
                        float(np.abs(crop[:, :, 0].astype(np.int16) - crop[:, :, 1].astype(np.int16)).mean()),
                        float(np.abs(crop[:, :, 1].astype(np.int16) - crop[:, :, 2].astype(np.int16)).mean()),
                    )
                    is_gray = c_diff < 3.0
                    if is_gray:
                        g = crop.mean(axis=2).round().astype(np.uint8)
                        crop = np.repeat(g[:, :, None], 3, axis=2)
                    return crop, is_gray
        # Fallback to CSP if all retries failed
        return self._get_csp().sample(rng), True

    def __getitem__(self, idx: int):
        rng = random.Random()
        r = rng.random()
        if r < self.w_div2k and self.div2k_files:
            img, is_gray = self._sample_div2k(rng)
        elif r < self.w_div2k + self.w_manga and self.manga_files:
            img, is_gray = self._sample_manga(rng)
        else:
            img = self._get_csp().sample(rng)
            is_gray = True

        x = torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        return x, torch.tensor(1.0 if is_gray else 0.0, dtype=torch.float32)


# ---------------------------------------------------------------------------
# High-Frequency & Masked Zero-Chroma Loss
# ---------------------------------------------------------------------------
class VAEDecoderLoss(nn.Module):
    def __init__(self, hf_weight: float = 0.5, chroma_weight: float = 0.25, lpips_weight: float = 0.05, device: str = "cuda"):
        super().__init__()
        self.hf_weight = hf_weight
        self.chroma_weight = chroma_weight
        self.lpips_weight = lpips_weight

        # Sobel X, Sobel Y, and 3x3 Laplacian kernels applied per channel
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 4.0
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32) / 4.0
        lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32) / 4.0
        # Shape: (9, 1, 3, 3) -> groups=3 conv on RGB
        kernels = torch.stack([sobel_x, sobel_y, lap], dim=0).unsqueeze(1).repeat(3, 1, 1, 1)
        self.register_buffer("hf_kernels", kernels)

        self.lpips_fn = None
        if lpips_weight > 0.0:
            try:
                import lpips
                self.lpips_fn = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
                print("LPIPS (VGG) enabled for perceptual fidelity.", flush=True)
            except Exception as e:
                print(f"LPIPS unavailable ({e}); proceeding with L1 + HF + Chroma loss.", flush=True)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, is_gray: torch.Tensor):
        pred_f = pred.float()
        targ_f = target.float()

        # 1. Pixel L1
        l_l1 = F.l1_loss(pred_f, targ_f)

        # 2. Multi-filter High-Frequency L1 (Sobel X/Y + Laplacian)
        pred_hf = F.conv2d(pred_f, self.hf_kernels, padding=1, groups=3)
        targ_hf = F.conv2d(targ_f, self.hf_kernels, padding=1, groups=3)
        l_hf = F.l1_loss(pred_hf, targ_hf)

        # 3. Masked Zero-Chroma loss (STRICTLY active only when is_gray == 1.0)
        # |R-G| + |G-B| + |R-B| per sample
        r, g, b = pred_f[:, 0], pred_f[:, 1], pred_f[:, 2]
        chroma_per_sample = ((r - g).abs() + (g - b).abs() + (r - b).abs()).mean(dim=(1, 2)) / 3.0
        gray_count = is_gray.sum()
        if gray_count > 0:
            l_chroma = (chroma_per_sample * is_gray).sum() / gray_count
        else:
            l_chroma = pred_f.new_tensor(0.0)

        # 4. Optional LPIPS (strictly RGB-only so VGG never fights 1-bit screentones)
        l_lpips = pred_f.new_tensor(0.0)
        if self.lpips_fn is not None and self.lpips_weight > 0.0:
            rgb_mask = (1.0 - is_gray)
            rgb_count = rgb_mask.sum()
            if rgb_count > 0:
                lp_per = self.lpips_fn(pred_f.clamp(-1.0, 1.0), targ_f).view(-1)
                l_lpips = (lp_per * rgb_mask).sum() / rgb_count

        total = l_l1 + self.hf_weight * l_hf + self.chroma_weight * l_chroma + self.lpips_weight * l_lpips
        return total, {
            "l1": l_l1.item(),
            "hf": l_hf.item(),
            "chroma": l_chroma.item(),
            "lpips": l_lpips.item(),
        }


# ---------------------------------------------------------------------------
# Validation Suite + ComfyUI Safetensors Export
# ---------------------------------------------------------------------------
def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-8 else float(10.0 * np.log10((255.0 ** 2) / mse))


def chroma_u8(img: np.ndarray) -> float:
    r = img.astype(np.float32)
    return float(np.maximum(np.abs(r[:, :, 0] - r[:, :, 1]), np.abs(r[:, :, 1] - r[:, :, 2])).mean())


@torch.no_grad()
def run_validation(
    vae: Flux3ImageVAE,
    ema_decoder: nn.Module,
    val_items: list[tuple[str, np.ndarray, bool]],
    step: int,
    out_dir: Path,
    device: str = "cuda",
):
    # Temporarily swap in EMA decoder weights
    orig_dec = vae.decoder
    vae.decoder = ema_decoder.eval()
    cards = []
    summary = []
    for name, orig_np, is_gray in val_items:
        h, w = orig_np.shape[:2]
        h16, w16 = (h // 16) * 16, (w // 16) * 16
        orig_np = orig_np[:h16, :w16]
        x = torch.from_numpy(orig_np.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = vae.encode(x)
            rec = vae.decode(z)
        rec_np = (((rec[0].float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        p = psnr_u8(orig_np, rec_np)
        ch = chroma_u8(rec_np) if is_gray else 0.0
        summary.append(f"{name}={p:.1f}dB" + (f"(ch={ch:.1f})" if is_gray else ""))

        # 2x zoom 128x128 center/upper crop
        cs = 128
        y0 = min(64, max(0, h16 - cs))
        x0 = max(0, w16 // 2 - cs // 2)
        o_c = Image.fromarray(orig_np[y0 : y0 + cs, x0 : x0 + cs]).resize((256, 256), Image.Resampling.NEAREST)
        r_c = Image.fromarray(rec_np[y0 : y0 + cs, x0 : x0 + cs]).resize((256, 256), Image.Resampling.NEAREST)
        err = np.clip(np.abs(orig_np[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32) - rec_np[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32)) * 3.0, 0, 255).astype(np.uint8)
        e_c = Image.fromarray(err).resize((256, 256), Image.Resampling.NEAREST)
        card = Image.new("RGB", (256 * 3 + 12, 256 + 24), (24, 24, 24))
        card.paste(o_c, (0, 24))
        card.paste(r_c, (262, 24))
        card.paste(e_c, (524, 24))
        ImageDraw.Draw(card).text((6, 5), f"step {step} | {name} | PSNR={p:.2f}dB" + (f" ch={ch:.2f}" if is_gray else ""), fill=(240, 240, 240))
        cards.append(card)

    vae.decoder = orig_dec
    cw, ch_h = cards[0].size
    cols = 2
    rows = (len(cards) + cols - 1) // cols
    grid = Image.new("RGB", (cols * cw + (cols - 1) * 8, rows * ch_h + (rows - 1) * 8), (14, 14, 14))
    for i, c in enumerate(cards):
        r, col = divmod(i, cols)
        grid.paste(c, (col * (cw + 8), r * (ch_h + 8)))
    grid.save(out_dir / f"val_step_{step:06d}.png")
    print(f"[VAL step {step:6d}] " + " | ".join(summary), flush=True)


@torch.no_grad()
def save_train_batch_preview(
    x: torch.Tensor,
    pred: torch.Tensor,
    is_gray: torch.Tensor,
    step: int,
    out_dir: Path,
):
    """Save a preview of the actual training batch (TARGET | PRED | 3x ERR)."""
    b = x.shape[0]
    rows = []
    for i in range(min(b, 4)):
        orig_np = (((x[i].detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        pred_np = (((pred[i].detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        err_np = np.clip(np.abs(orig_np.astype(np.float32) - pred_np.astype(np.float32)) * 3.0, 0, 255).astype(np.uint8)
        p = psnr_u8(orig_np, pred_np)
        g_flag = bool(is_gray[i].item() > 0.5)
        tag = "GRAY" if g_flag else "RGB"
        ch = chroma_u8(pred_np) if g_flag else 0.0

        h, w = orig_np.shape[:2]
        card = Image.new("RGB", (w * 3 + 12, h + 24), (24, 24, 24))
        card.paste(Image.fromarray(orig_np), (0, 24))
        card.paste(Image.fromarray(pred_np), (w + 6, 24))
        card.paste(Image.fromarray(err_np), (2 * w + 12, 24))
        ImageDraw.Draw(card).text(
            (6, 5),
            f"TRAIN step {step} #{i} [{tag}] | PSNR={p:.2f}dB" + (f" ch={ch:.2f}" if g_flag else ""),
            fill=(240, 240, 240),
        )
        rows.append(card)

    cw, ch_h = rows[0].size
    grid = Image.new("RGB", (cw, len(rows) * ch_h + (len(rows) - 1) * 6), (14, 14, 14))
    for i, r in enumerate(rows):
        grid.paste(r, (0, i * (ch_h + 6)))
    grid.save(out_dir / f"train_step_{step:06d}.png")


def save_comfy_vae(base_sd: dict[str, torch.Tensor], ema_decoder: nn.Module, save_path: Path):
    """Overwrite ONLY `decoder.*` keys in the original ComfyUI safetensors dict,
    preserving encoder / bn / quant_conv bit-for-bit."""
    out_sd = {k: v.clone() for k, v in base_sd.items()}
    dec_sd = ema_decoder.state_dict()
    replaced = 0
    for k, v in dec_sd.items():
        full_k = f"decoder.{k}"
        if full_k in out_sd:
            out_sd[full_k] = v.detach().cpu().to(dtype=out_sd[full_k].dtype).contiguous()
            replaced += 1
        else:
            raise KeyError(f"Key mismatch while saving ComfyUI VAE: {full_k} not in base state dict")
    save_file(out_sd, str(save_path))
    print(f"Saved drop-in ComfyUI VAE ({replaced} decoder tensors updated) -> {save_path}", flush=True)


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Decoder-only finetune for FLUX.3 VAE (flux2-vae.safetensors)")
    ap.add_argument("--vae-path", type=str, default=r"C:\Users\d\Documents\comfy\ComfyUI\models\vae\flux2-vae.safetensors")
    ap.add_argument("--div2k-dir", type=str, default=r"C:\Users\d\playground\datasets\DIV2K_train_HR")
    ap.add_argument("--manga-dir", type=str, default=r"C:\Users\d\playground\sd-scripts\mangads_flat")
    ap.add_argument("--csp-path", type=str, default=r"C:\Users\d\playground\CSPMangaFilter")
    ap.add_argument("--ref-img", type=str, default="", help="Optional reference dense-tone image for validation grid")
    ap.add_argument("--out-dir", type=str, default=r"C:\Users\d\playground\ai-toolkit\output\flux3_vae_manga_dec")
    ap.add_argument("--resume", type=str, default="", help="Optional .safetensors checkpoint to resume decoder weights from")
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--optimizer", type=str, default="adamw8bit", choices=["adamw", "adamw8bit", "automagic5"])
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-lr", type=float, default=1e-3, help="Used when --optimizer automagic5")
    ap.add_argument("--min-lr", type=float, default=5e-6)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--cycles", type=int, default=1, help="Number of cosine cycles (e.g. 2 or 3 for cosine warm restarts)")
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--hf-weight", type=float, default=0.5)
    ap.add_argument("--chroma-weight", type=float, default=0.25)
    ap.add_argument("--lpips-weight", type=float, default=0.0)
    ap.add_argument("--weights", type=float, nargs=3, default=[0.20, 0.20, 0.60], metavar=("DIV2K", "MANGA", "CSP"))
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load base VAE
    base_sd = load_file(args.vae_path)
    load_sd = convert_diffusers_state_dict(base_sd) if any(k.startswith("encoder.down_blocks.") for k in base_sd) else base_sd
    vae = Flux3ImageVAE()
    vae.load_state_dict(load_sd)
    if args.resume:
        res_sd = load_file(args.resume)
        res_dec = {k[len("decoder."):]: v for k, v in res_sd.items() if k.startswith("decoder.")}
        vae.decoder.load_state_dict(res_dec, strict=True)
        print(f"Resumed decoder weights from {args.resume}", flush=True)

    # Freeze everything except decoder; keep frozen encoder/bn in bf16 to save VRAM
    vae.to(device=device)
    vae.requires_grad_(False)
    vae.encoder.to(dtype=torch.bfloat16).eval()
    vae.bn.to(dtype=torch.bfloat16).eval()
    if hasattr(vae, "post_quant_conv"):
        vae.post_quant_conv.to(dtype=torch.bfloat16).eval()
    if hasattr(vae, "quant_conv"):
        vae.quant_conv.to(dtype=torch.bfloat16).eval()

    # Keep trainable decoder in fp32 master weights (uses bf16 autocast during fwd/bwd)
    vae.decoder.to(dtype=torch.float32).train().requires_grad_(True)
    ema_decoder = copy.deepcopy(vae.decoder).eval().requires_grad_(False)

    n_params = sum(p.numel() for p in vae.decoder.parameters())
    print(f"Loaded {Path(args.vae_path).name} | Trainable decoder params: {n_params:,}", flush=True)

    # 2. Index datasets (hold out 10 DIV2K images for validation)
    div2k_all = list_images(Path(args.div2k_dir))
    if len(div2k_all) < 20:
        raise RuntimeError(f"Expected DIV2K images in {args.div2k_dir}, found {len(div2k_all)}")
    div2k_val = div2k_all[:10]
    div2k_train = div2k_all[10:]
    manga_all = list_images(Path(args.manga_dir))
    print(f"Datasets: DIV2K train={len(div2k_train)} (val={len(div2k_val)}) | Manga={len(manga_all)} | CSP={args.csp_path}", flush=True)

    # Build fixed validation suite (diverse hard screentones + ref + DIV2K RGB)
    val_csp = HardScreentoneGenerator(args.csp_path, crop_size=512)
    val_rng = random.Random(12345)
    yy = np.linspace(12, 255, 512, dtype=np.float32)[:, None]
    grad512 = np.broadcast_to(yy, (512, 512)).round().astype(np.uint8)
    # Radial dense gradient
    gy, gx = np.mgrid[0:512, 0:512].astype(np.float32)
    rad512 = np.clip(15.0 + 240.0 * (np.sqrt((gx - 256) ** 2 + (gy - 256) ** 2) / 362.0), 0, 255).round().astype(np.uint8)
    # Double-tone moire (45d + 15d multiplied)
    dt1 = val_csp._render_tone(grad512, 4.5, 45, pattern=1)
    dt2 = val_csp._render_tone(rad512, 5.5, 15, pattern=3)
    moire512 = ((dt1.astype(np.uint16) * dt2.astype(np.uint16)) // 255).astype(np.uint8)
    # Radial + speech bubble cutout + black ink strokes
    rad_tone = val_csp._render_tone(rad512, 3.2, 45, pattern=1)
    rad_cutout = val_csp._add_manga_cutouts_and_ink(rad_tone, val_rng)
    # Rotated 17 deg + scaled 0.78x sub-pixel beat
    big_t = val_csp._render_tone(np.broadcast_to(np.linspace(12, 255, 768, dtype=np.float32)[:, None], (768, 768)).round().astype(np.uint8), 5.0, 45, pattern=1)
    M_rot = cv2.getRotationMatrix2D((384.0, 384.0), 17.0, 0.78)
    rot_beat512 = cv2.warpAffine(big_t, M_rot, (768, 768), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)[128:640, 128:640]

    val_items: list[tuple[str, np.ndarray, bool]] = [
        ("CSP 3.0px 45d", val_csp._render_tone(grad512, 3.0, 45, pattern=1), True),
        ("CSP 5.0px 45d", val_csp._render_tone(grad512, 5.0, 45, pattern=1), True),
        ("CSP 2.5px 45d", val_csp._render_tone(grad512, 2.5, 45, pattern=1), True),
        ("CSP 5.0px 30d", val_csp._render_tone(grad512, 5.0, 30, pattern=1), True),
        ("CSP 4.0px Lines", val_csp._render_tone(grad512, 4.0, 0, pattern=4), True),
        ("CSP Noise P07", val_csp._render_tone(grad512, 4.0, 45, pattern=7), True),
        ("CSP Double Moire", moire512, True),
        ("CSP Radial+Ink", rad_cutout, True),
        ("CSP Rot17+Scale", rot_beat512, True),
    ]
    if args.ref_img and Path(args.ref_img).exists():
        val_items.append(("Ref Dense", np.array(Image.open(args.ref_img).convert("RGB")), True))
    # Add 2 DIV2K RGB center 512x512 crops to guarantee color/photo preservation
    for idx_v in (0, 1):
        im_v = Image.open(div2k_val[idx_v]).convert("RGB")
        vw, vh = im_v.size
        val_items.append((f"DIV2K RGB #{idx_v}", np.array(im_v.crop((vw // 2 - 256, vh // 2 - 256, vw // 2 + 256, vh // 2 + 256))), False))

    # Baseline validation (step 0)
    run_validation(vae, ema_decoder, val_items, step=0, out_dir=out_dir, device=device)

    # 3. DataLoader, Optimizer, Loss
    ds = MixedVAEDecoderDataset(
        div2k_files=div2k_train,
        manga_files=manga_all,
        csp_path=args.csp_path,
        crop_size=args.crop_size,
        weights=tuple(args.weights),
        length=args.steps * args.batch_size * args.grad_accum + 1000,
    )
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    dl_iter = iter(dl)

    criterion = VAEDecoderLoss(
        hf_weight=args.hf_weight,
        chroma_weight=args.chroma_weight,
        lpips_weight=args.lpips_weight,
        device=device,
    ).to(device)
    if args.optimizer == "automagic5":
        from toolkit.optimizers.automagic5 import Automagic5
        init_lr = args.lr if args.lr != 5e-5 else 1e-6
        optimizer = Automagic5(
            vae.decoder.parameters(),
            lr=init_lr,
            max_lr=args.max_lr,
            weight_decay=1e-4,
        )
        print(f"Using Automagic5 (init_lr={init_lr:.1e}, max_lr={args.max_lr:.1e})", flush=True)
    elif args.optimizer == "adamw8bit":
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(vae.decoder.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
        print(f"Using AdamW8bit (lr={args.lr:.1e} -> {args.min_lr:.1e}, cycles={args.cycles})", flush=True)
    else:
        optimizer = torch.optim.AdamW(vae.decoder.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
        print(f"Using AdamW (lr={args.lr:.1e} -> {args.min_lr:.1e}, cycles={args.cycles})", flush=True)

    def get_lr(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        total_post = max(1, args.steps - args.warmup_steps)
        cycles = max(1, args.cycles)
        # Cosine annealing with optional warm restarts (peak decays slightly each cycle: 1.0 -> 0.7 -> 0.5...)
        cycle_len = total_post / cycles
        pos = step - args.warmup_steps
        c_idx = min(cycles - 1, int(pos // cycle_len))
        c_prog = (pos - c_idx * cycle_len) / max(1e-5, cycle_len)
        peak_lr = args.lr * (0.75 ** c_idx)
        peak_lr = max(peak_lr, args.min_lr)
        return args.min_lr + 0.5 * (peak_lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, c_prog)))

    t0 = time.time()
    running = {"loss": 0.0, "l1": 0.0, "hf": 0.0, "chroma": 0.0, "lpips": 0.0}
    log_every = 50

    for step in range(1, args.steps + 1):
        if args.optimizer != "automagic5":
            lr_now = get_lr(step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
        else:
            lrs = optimizer.get_learning_rates() if hasattr(optimizer, "get_learning_rates") else None
            lr_now = lrs[0] if lrs else optimizer.param_groups[0].get("lr", 0.0)

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                x, is_gray = next(dl_iter)
            except StopIteration:
                dl_iter = iter(dl)
                x, is_gray = next(dl_iter)

            x = x.to(device, non_blocking=True)
            is_gray = is_gray.to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = vae.encode(x.to(torch.bfloat16))

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = vae.decode(z)

            loss, stats = criterion(pred, x, is_gray)
            (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum
            for k, v in stats.items():
                running[k] += v / args.grad_accum

        torch.nn.utils.clip_grad_norm_(vae.decoder.parameters(), 1.0)
        optimizer.step()
        running["loss"] += step_loss

        # EMA update
        with torch.no_grad():
            d = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            for p_ema, p in zip(ema_decoder.parameters(), vae.decoder.parameters()):
                p_ema.mul_(d).add_(p, alpha=1.0 - d)

        if step % log_every == 0:
            dt = time.time() - t0
            it_s = log_every / max(dt, 1e-5)
            print(
                f"step {step:6d}/{args.steps} | lr={lr_now:.2e} | {it_s:.2f} step/s | "
                f"loss={running['loss']/log_every:.4f} (l1={running['l1']/log_every:.4f} "
                f"hf={running['hf']/log_every:.4f} ch={running['chroma']/log_every:.4f} lpips={running['lpips']/log_every:.4f})",
                flush=True,
            )
            running = {k: 0.0 for k in running}
            t0 = time.time()

        if step % args.val_every == 0 or step == args.steps:
            save_train_batch_preview(x, pred, is_gray, step=step, out_dir=out_dir)
            run_validation(vae, ema_decoder, val_items, step=step, out_dir=out_dir, device=device)

        if step % args.save_every == 0 or step == args.steps:
            save_comfy_vae(base_sd, ema_decoder, out_dir / f"flux2-vae-manga-dec_step{step:06d}.safetensors")
            save_comfy_vae(base_sd, ema_decoder, out_dir / "flux2-vae-manga-dec_latest.safetensors")

    print("Done! Finetuned ComfyUI VAE saved in:", out_dir, flush=True)


if __name__ == "__main__":
    main()
