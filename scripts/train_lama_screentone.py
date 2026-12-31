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
    """Generates infinite diverse periodic screentone fields (CSP + beyond-CSP)."""

    def __init__(self, csp_path: str | Path | None = None, hard_mode: bool = False):
        self.hard_mode = hard_mode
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
        weights = [0.50, 0.25, 0.10, 0.15] if self.hard_mode else [0.40, 0.20, 0.25, 0.15]
        mode = rng.choices(["linear", "radial", "uniform", "wave"], weights=weights)[0]
        if mode == "uniform":
            return np.full((h, w), rng.uniform(35.0, 230.0), dtype=np.float32)
        lo_hi = (10.0, 85.0, 185.0, 250.0) if self.hard_mode else (25.0, 120.0, 165.0, 248.0)
        if mode == "linear":
            lo, hi = rng.uniform(lo_hi[0], lo_hi[1]), rng.uniform(lo_hi[2], lo_hi[3])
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
            lo, hi = rng.uniform(lo_hi[0], lo_hi[1]), rng.uniform(lo_hi[2], lo_hi[3])
            if rng.random() < 0.5:
                lo, hi = hi, lo
            return np.clip(lo + (hi - lo) * r, 10.0, 250.0)
        # Smooth low-freq wave shading
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        f1, f2 = rng.uniform(0.5, 2.0) * math.pi / w, rng.uniform(0.5, 2.0) * math.pi / h
        w_val = 0.5 + 0.5 * np.sin(xx * f1 + rng.uniform(0, 6.28)) * np.cos(yy * f2 + rng.uniform(0, 6.28))
        lo, hi = rng.uniform(lo_hi[0], lo_hi[1]), rng.uniform(lo_hi[2], lo_hi[3])
        return np.clip(lo + (hi - lo) * w_val, 10.0, 250.0)

    def _sample_pitch(self, rng: random.Random) -> float:
        if self.hard_mode:
            # 75% tight moire-prone pitches (1.8-5.5 px), 25% coarse (5.5-11.5 px)
            return rng.uniform(1.8, 5.5) if rng.random() < 0.75 else rng.uniform(5.5, 11.5)
        return rng.uniform(1.7, 11.5)

    def _render_analytic(self, dens_f32: np.ndarray, rng: random.Random) -> np.ndarray:
        """General non-CSP periodic halftone (arbitrary sheared lattice + dot/ellipse/line/diamond).
        Mixes crisp binary (sc=1) and high-precision anti-aliased (sc=2/4) rendering."""
        h, w = dens_f32.shape
        sc = rng.choices([1, 2, 4], weights=[0.25, 0.35, 0.40])[0]
        hh, ww = h * sc, w * sc
        d_hi = (dens_f32 if sc == 1 else cv2.resize(dens_f32, (ww, hh), interpolation=cv2.INTER_LINEAR)) / 255.0
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)

        px = self._sample_pitch(rng) * sc
        py = px * rng.uniform(0.85, 1.18)  # allows slight aspect/ellipse shear!
        th = math.radians(rng.uniform(0.0, 180.0))
        shear = rng.uniform(-0.15, 0.15) if rng.random() < 0.35 else 0.0
        ox, oy = rng.uniform(0, px), rng.uniform(0, py)

        u = ((xx * math.cos(th) + yy * math.sin(th) + ox) / px) % 1.0 - 0.5
        v = (((-xx * math.sin(th) + yy * math.cos(th)) + shear * xx + oy) / py) % 1.0 - 0.5

        shape = rng.choice(["circle", "diamond", "square", "line", "sin_dot", "cross"])
        cov = np.clip(1.0 - d_hi, 0.0, 1.0)
        if shape == "circle":
            # Exact area-preserving radius so spatial average matches d_hi!
            rad = np.sqrt(np.clip(cov / math.pi, 0.0, 0.49))
            out_hi = np.where(np.sqrt(u * u + v * v) > rad, 255.0, 0.0).astype(np.float32)
        elif shape == "square":
            out_hi = np.where(np.maximum(np.abs(u), np.abs(v)) * 2.0 > np.sqrt(cov), 255.0, 0.0).astype(np.float32)
        elif shape == "diamond":
            out_hi = np.where((np.abs(u) + np.abs(v)) > np.sqrt(0.5 * cov), 255.0, 0.0).astype(np.float32)
        elif shape == "line":
            out_hi = np.where(np.abs(u) * 2.0 > cov, 255.0, 0.0).astype(np.float32)
        elif shape == "cross":
            out_hi = np.where(np.minimum(np.abs(u), np.abs(v)) * 2.0 > (1.0 - np.sqrt(np.clip(d_hi, 0.0, 1.0))), 255.0, 0.0).astype(np.float32)
        else:
            spot = 0.5 * (1.0 - np.cos(2 * math.pi * u) * np.cos(2 * math.pi * v))
            out_hi = np.where(spot > cov, 255.0, 0.0).astype(np.float32)
        return out_hi if sc == 1 else cv2.resize(out_hi, (w, h), interpolation=cv2.INTER_AREA)

    def _render_csp(self, dens_f32: np.ndarray, rng: random.Random) -> np.ndarray:
        h, w = dens_f32.shape
        d_u8 = np.clip(dens_f32, 0, 255).round().astype(np.uint8)
        pitch = self._sample_pitch(rng)
        ang = rng.choice([45, 45, 45, 0, 15, 30, 60, 75, rng.randint(0, 89)])
        if self.hard_mode:
            # Focus on periodic patterns (rarely waste steps on Pattern 7 random noise)
            pat = rng.choices([1, 2, 3, 4, 5, 6, 7], weights=[0.35, 0.14, 0.14, 0.18, 0.08, 0.08, 0.03])[0]
        else:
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

    def sample_field_with_density(self, h: int, w: int, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
        """Returns (halftone_img, exact_gt_density) both in [0, 255] with identical affine warp & gain/bias."""
        dens = self._density_field(h, w, rng)
        r = rng.random()
        p_csp, p_an, p_moi = (0.55, 0.75, 0.95) if self.hard_mode else (0.45, 0.75, 0.90)
        if r < p_csp and self.csp_renderer is not None:
            img = self._render_csp(dens, rng)
        elif r < p_an:
            img = self._render_analytic(dens, rng)
        elif r < p_moi:
            # Multi-layer moire: multiply two independent periodic fields -> exact expected density is d1*d2/255
            d1 = self._density_field(h, w, rng)
            d2 = self._density_field(h, w, rng)
            t1 = self._render_csp(d1, rng) if (self.csp_renderer and rng.random() < 0.5) else self._render_analytic(d1, rng)
            t2 = self._render_analytic(d2, rng)
            img = (t1 * t2) / 255.0
            dens = (d1 * d2) / 255.0
        else:
            img = self._render_bayer(dens, rng)

        # Optional random rotation + zoom/scale warp applied identically to BOTH img and dens!
        if rng.random() < (0.45 if self.hard_mode else 0.35):
            pad = int(h * 1.45)
            pt, pb = (pad - h) // 2, pad - h - (pad - h) // 2
            pl, pr = (pad - w) // 2, pad - w - (pad - w) // 2
            big = cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_REFLECT)
            big_d = cv2.copyMakeBorder(dens, pt, pb, pl, pr, cv2.BORDER_REFLECT)
            rot = rng.uniform(-35.0, 35.0)
            sc = rng.uniform(0.65, 1.35)
            M = cv2.getRotationMatrix2D((pad / 2.0, pad / 2.0), rot, sc)
            flags = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
            warped = cv2.warpAffine(big, M, (pad, pad), flags=flags, borderMode=cv2.BORDER_REFLECT)
            warped_d = cv2.warpAffine(big_d, M, (pad, pad), flags=flags, borderMode=cv2.BORDER_REFLECT)
            img = warped[pt : pt + h, pl : pl + w]
            dens = warped_d[pt : pt + h, pl : pl + w]

        # Realistic scan degradation (much lighter in hard_mode so crisp halftones dominate!)
        p_blur = 0.25 if self.hard_mode else 0.65
        p_gain = 0.30 if self.hard_mode else 0.50
        p_jpg = 0.20 if self.hard_mode else 0.40
        if rng.random() < p_blur:
            sig = rng.uniform(0.15, 0.55)
            img = cv2.GaussianBlur(img, (0, 0), sig)
        if rng.random() < p_gain:
            if rng.random() < 0.25:
                # Faint / low-contrast washed-out screentones (like DenseGrad / scanned grays!)
                gain = rng.uniform(0.28, 0.72)
                bias = rng.uniform(45.0, 165.0)
            else:
                gain = rng.uniform(0.85, 1.05)
                bias = rng.uniform(-8.0, 20.0)
            img = np.clip(img * gain + bias, 0.0, 255.0)
            dens = np.clip(dens * gain + bias, 0.0, 255.0)
        if rng.random() < p_jpg:
            ok, buf = cv2.imencode(".jpg", img.round().astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(75, 96)])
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

    # Fallback if random dab missed/too tiny (< 400 px = ~20x20, need >=3 screentone periods!)
    min_pos_px = min(400, max(64, avail_area // 3))
    if int(mp.sum()) < min_pos_px:
        ys, xs = np.where(avail > 0)
        k = rng.randint(0, len(ys) - 1)
        cy, cx = int(ys[k]), int(xs[k])
        cv2.circle(mp, (cx, cy), rng.randint(18, 30), 1, -1)
        mp &= avail
        if int(mp.sum()) < min_pos_px:
            mp = avail.copy()

    # 15% realistic slight human brush spill (2-4px outside avail_tone_mask, never overlapping mask_neg)
    if rng.random() < 0.15:
        ks = rng.choice([3, 5, 7])
        mp = cv2.dilate(mp, np.ones((ks, ks), np.uint8)) & (1 - (mask_neg > 0).astype(np.uint8))
    return mp.astype(np.uint8)


def punch_hole_mask(region_mask: np.ndarray, rng: random.Random, hard_mode: bool = False) -> np.ndarray:
    """Punch realistic manga speech-bubble / corner-trapped / 1-sided / human-brush mask_neg inside region_mask.
    Distribution calibrated to real manga panel stats (~73% touch 1-2 panel edges, tall vertical bubble AR ~0.53)."""
    h, w = region_mask.shape
    ys, xs = np.where(region_mask > 0)
    if len(ys) < 64:
        m = np.zeros((h, w), dtype=np.uint8)
        m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1
        return m

    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    rh, rw = max(16, y1 - y0), max(16, x1 - x0)
    m = np.zeros((h, w), dtype=np.uint8)
    weights = (
        [0.24, 0.24, 0.18, 0.12, 0.12, 0.10]
        if hard_mode
        else [0.20, 0.22, 0.20, 0.16, 0.10, 0.12]
    )
    kind = rng.choices(
        ["corner_trapped", "edge_touch", "human_brush", "tall_bubble", "aggressive_large", "multi_hole"],
        weights=weights,
    )[0]

    if kind == "corner_trapped":
        # Corner-trapped tall/oval/brush hole touching 2 edges (30.3% of real manga text boxes!)
        corner = rng.choices(["tr", "tl", "br", "bl"], weights=[0.36, 0.34, 0.16, 0.14])[0]
        bh = max(24, int(rh * rng.uniform(0.32, 0.78)))
        bw = max(20, int(rw * rng.uniform(0.24, 0.58)))
        cy = y0 + bh // 2 if "t" in corner else y1 - bh // 2
        cx = x1 - bw // 2 if "r" in corner else x0 + bw // 2
        shape_r = rng.random()
        if shape_r < 0.45:
            # Tall rounded / multi-lobe speech bubble or SFX cloud hugging corner
            cv2.ellipse(m, (cx, cy), (bw // 2, bh // 2), rng.randint(-12, 12), 0, 360, 1, -1)
            if rng.random() < 0.55:
                cy2 = max(y0, min(y1, cy + rng.randint(-bh // 3, bh // 3)))
                cx2 = max(x0, min(x1, cx + rng.randint(-bw // 4, bw // 4)))
                cv2.ellipse(m, (cx2, cy2), (max(12, int(bw * 0.38)), max(12, int(bh * 0.38))), 0, 0, 360, 1, -1)
            # Fill right into the corner so it truly touches both edges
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
            # Slight organic roundedness
            if rng.random() < 0.6:
                m = (cv2.GaussianBlur(m.astype(np.float32), (17, 17), 0) > 0.42).astype(np.uint8)
    elif kind == "edge_touch":
        # 1-edge touching bubble / strip (40.9% of real manga text boxes — top/right/left heavy!)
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
    elif kind == "human_brush":
        # Freeform curved human brush mask or organic wobbled blob
        if rng.random() < 0.65:
            tgt = rng.uniform(0.14, 0.44)
            m = _human_brush_mask(
                h, w, rng, target_cov=tgt, max_cov=min(0.65, tgt + 0.16),
                seed_mask=region_mask, min_w=18, max_w=max(28, min(rh, rw) // 3), max_strokes=rng.randint(2, 8),
            )
        else:
            m = _organic_blob_mask(h, w, rng, ratio=rng.uniform(0.18, 0.46))
    elif kind == "tall_bubble":
        # Classic vertical manga speech bubble (median W/H ~ 0.53) or polygon
        cy = rng.randint(y0 + rh // 5, max(y0 + rh // 5, y1 - rh // 5))
        cx = rng.randint(x0 + rw // 5, max(x0 + rw // 5, x1 - rw // 5))
        ry = max(14, int(rh * rng.uniform(0.22, 0.46)))
        rx = max(10, int(ry * rng.uniform(0.32, 0.85)))
        rx = min(rx, max(12, rw // 2))
        cv2.ellipse(m, (cx, cy), (rx, ry), rng.randint(-15, 15), 0, 360, 1, -1)
    elif kind == "multi_hole":
        # 2-3 separate bubbles / brush strokes in the same region
        for _ in range(rng.randint(2, 3)):
            cy = rng.randint(y0 + rh // 7, max(y0 + rh // 7, y1 - rh // 7))
            cx = rng.randint(x0 + rw // 7, max(x0 + rw // 7, x1 - rw // 7))
            ry = max(12, int(rh * rng.uniform(0.12, 0.28)))
            rx = max(10, int(rw * rng.uniform(0.10, 0.25)))
            cv2.ellipse(m, (cx, cy), (rx, ry), rng.randint(0, 180), 0, 360, 1, -1)
    else:
        # Aggressive large hole (thin border OR huge 1-sided half-panel wipe)
        if rng.random() < 0.50:
            pad_y = max(10, int(rh * rng.uniform(0.08, 0.16)))
            pad_x = max(10, int(rw * rng.uniform(0.08, 0.16)))
            m[y0 + pad_y : max(y0 + pad_y + 16, y1 - pad_y), x0 + pad_x : max(x0 + pad_x + 16, x1 - pad_x)] = 1
        else:
            # 1-sided 45%-65% sweep from one edge
            side = rng.choice(["left", "right", "top", "bottom"])
            frac = rng.uniform(0.42, 0.62)
            if side == "right":
                m[y0 : y1 + 1, x0 + int(rw * (1.0 - frac)) : x1 + 1] = 1
            elif side == "left":
                m[y0 : y1 + 1, x0 : x0 + int(rw * frac)] = 1
            elif side == "top":
                m[y0 : y0 + int(rh * frac), x0 : x1 + 1] = 1
            else:
                m[y0 + int(rh * (1.0 - frac)) : y1 + 1, x0 : x1 + 1] = 1

    # Allow holes right up against borders/characters/rims (75% ZERO moat; 25% light 5x5 interior erosion)
    if kind in ("corner_trapped", "edge_touch", "aggressive_large") or rng.random() < 0.70:
        interior = region_mask
    else:
        interior = cv2.erode(region_mask, np.ones((5, 5), np.uint8))
        if interior.sum() < 256:
            interior = region_mask
    out = (m & (interior > 0)).astype(np.uint8)
    # Cap hole at <= 72% of region_mask (and leave >= 1000 px visible when possible) so donor tone stays observable!
    reg_area = max(1, int(region_mask.sum()))
    max_hole = max(128, min(int(reg_area * 0.72), reg_area - 1000) if reg_area > 2200 else int(reg_area * 0.72))
    if int(out.sum()) > max_hole:
        # Shrink from one side so at least ~28% of tone remains visible
        if rw >= rh:
            cut = x0 + int(rw * 0.36)
            out[:, :cut] = 0
        else:
            cut = y0 + int(rh * 0.36)
            out[:cut, :] = 0
        if int(out.sum()) > max_hole:
            er = (cv2.erode(out, np.ones((15, 15), np.uint8)) > 0).astype(np.uint8)
            if int(er.sum()) >= 128:
                out = er
    if int(out.sum()) < 128:
        ys_r, xs_r = np.where(region_mask > 0)
        if len(ys_r) > 0:
            k = rng.randint(0, len(ys_r) - 1)
            cy, cx = int(ys_r[k]), int(xs_r[k])
        else:
            cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        out[max(0, cy - 22) : min(h, cy + 22), max(0, cx - 22) : min(w, cx + 22)] = 1
        out &= (region_mask > 0).astype(np.uint8)
    return out


# --- Realistic Manga Clutter / Scene Composition Helpers (all update target + gt_dens + tone_mask) ---
def _draw_panel_frame_and_gutters(
    target: np.ndarray,
    gt_dens: np.ndarray,
    tone_mask: np.ndarray,
    s_gen: SyntheticScreentoneField,
    rng: random.Random,
) -> None:
    """Add manga black panel frame + white outer page gutters + optional peeking adjacent panels."""
    cs = target.shape[0]
    bw = rng.randint(2, 6)
    # Decide which sides have panel borders (1-4 sides; bleed panels lack 1-2 sides)
    sides = [s for s in ("top", "bottom", "left", "right") if rng.random() < 0.65]
    if not sides:
        sides = [rng.choice(["top", "right", "left", "bottom"])]

    gutters = {s: (rng.randint(8, 34) if s in sides else 0) for s in ("top", "bottom", "left", "right")}
    t, b, l, r = gutters["top"], gutters["bottom"], gutters["left"], gutters["right"]
    # Keep inner panel at least 150x150
    if cs - t - b < 150:
        b = 0
    if cs - l - r < 150:
        r = 0

    # Optional slanted/trapezoidal edge on 1 side (20%)
    inner = np.ones((cs, cs), dtype=np.uint8)
    if t > 0:
        inner[:t, :] = 0
    if b > 0:
        inner[cs - b :, :] = 0
    if l > 0:
        inner[:, :l] = 0
    if r > 0:
        inner[:, cs - r :] = 0
    if rng.random() < 0.20:
        tilt = rng.randint(10, 32)
        side_t = rng.choice(["left", "right", "top"])
        pts = np.array([[l, t], [cs - r, t], [cs - r, cs - b], [l, cs - b]], dtype=np.int32)
        if side_t == "left":
            pts[0, 0] += tilt
        elif side_t == "right":
            pts[1, 0] -= tilt
        else:
            pts[0, 1] += tilt
        inner[:] = 0
        cv2.fillPoly(inner, [pts], 1)

    outer = (inner == 0)
    target[outer] = 255.0
    gt_dens[outer] = 255.0
    tone_mask[outer] = 0

    # Peeking neighboring panel across the white gutter (55% of framed panels!)
    if rng.random() < 0.55:
        gap = rng.randint(6, 14)
        peeking = cv2.erode(outer.astype(np.uint8), np.ones((gap * 2 + 1, gap * 2 + 1), np.uint8)) > 0
        if int(peeking.sum()) > 120:
            p_roll = rng.random()
            if p_roll < 0.55:
                other, other_d = s_gen.sample_field_with_density(cs, cs, rng)
            elif p_roll < 0.80:
                other = np.zeros((cs, cs), dtype=np.float32)
                other_d = np.zeros((cs, cs), dtype=np.float32)
            else:
                other = np.full((cs, cs), 235.0, dtype=np.float32)
                other_d = np.full((cs, cs), 235.0, dtype=np.float32)
            target[peeking] = other[peeking]
            gt_dens[peeking] = other_d[peeking]
            # Draw black frame around peeking panel
            cnts_p, _ = cv2.findContours(peeking.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(target, cnts_p, -1, 0.0, max(2, bw - 1))
            cv2.drawContours(gt_dens, cnts_p, -1, 0.0, max(2, bw - 1))

    # Crisp black panel frame along inner boundary
    cnts, _ = cv2.findContours(inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    border_m = np.zeros((cs, cs), dtype=np.uint8)
    cv2.drawContours(border_m, cnts, -1, 1, bw)
    # Only draw borders on sides that actually have gutters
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
    """Draw foreground manga character / spiky hair / silhouette with optional bright white rim/halo."""
    cs = target.shape[0]
    shape_m = np.zeros((cs, cs), dtype=np.uint8)
    kind = rng.choice(["spiky_hair", "head_shoulder", "side_silhouette", "jagged_burst"])
    if kind == "spiky_hair":
        # Spiky hair silhouette entering from bottom or side (just like real manga close-ups!)
        edge = rng.choices(["bottom", "left", "right", "top"], weights=[0.55, 0.18, 0.18, 0.09])[0]
        n_spikes = rng.randint(6, 13)
        if edge == "bottom":
            x_start, x_end = rng.randint(0, cs // 3), rng.randint(cs // 2, cs)
            base_y = rng.randint(int(cs * 0.52), int(cs * 0.80))
            pts = [[x_start, cs]]
            for k in range(n_spikes):
                t_f = k / max(1, n_spikes - 1)
                px = int(x_start + (x_end - x_start) * t_f)
                py = base_y + (rng.randint(-38, -8) if k % 2 == 1 else rng.randint(2, 22))
                pts.append([px, max(16, min(cs - 4, py))])
            pts.append([x_end, cs])
        elif edge == "left":
            y_start, y_end = rng.randint(0, cs // 3), rng.randint(cs // 2, cs)
            base_x = rng.randint(int(cs * 0.22), int(cs * 0.48))
            pts = [[0, y_start]]
            for k in range(n_spikes):
                t_f = k / max(1, n_spikes - 1)
                py = int(y_start + (y_end - y_start) * t_f)
                px = base_x + (rng.randint(8, 36) if k % 2 == 1 else rng.randint(-18, -2))
                pts.append([max(4, min(cs - 16, px)), py])
            pts.append([0, y_end])
        elif edge == "right":
            y_start, y_end = rng.randint(0, cs // 3), rng.randint(cs // 2, cs)
            base_x = rng.randint(int(cs * 0.52), int(cs * 0.78))
            pts = [[cs, y_start]]
            for k in range(n_spikes):
                t_f = k / max(1, n_spikes - 1)
                py = int(y_start + (y_end - y_start) * t_f)
                px = base_x + (rng.randint(-36, -8) if k % 2 == 1 else rng.randint(2, 18))
                pts.append([max(16, min(cs - 4, px)), py])
            pts.append([cs, y_end])
        else:
            x_start, x_end = rng.randint(0, cs // 3), rng.randint(cs // 2, cs)
            base_y = rng.randint(int(cs * 0.20), int(cs * 0.42))
            pts = [[x_start, 0]]
            for k in range(n_spikes):
                t_f = k / max(1, n_spikes - 1)
                px = int(x_start + (x_end - x_start) * t_f)
                py = base_y + (rng.randint(8, 32) if k % 2 == 1 else rng.randint(-16, -2))
                pts.append([px, max(4, min(cs - 16, py))])
            pts.append([x_end, 0])
        cv2.fillPoly(shape_m, [np.array(pts, dtype=np.int32)], 1)
    elif kind == "head_shoulder":
        cx = rng.randint(cs // 5, 4 * cs // 5)
        cy = rng.randint(int(cs * 0.45), int(cs * 0.78))
        r_head = rng.randint(26, 54)
        cv2.ellipse(shape_m, (cx, cy), (r_head, int(r_head * rng.uniform(1.0, 1.3))), rng.randint(-15, 15), 0, 360, 1, -1)
        cv2.ellipse(shape_m, (cx, min(cs - 1, cy + r_head + 18)), (int(r_head * 1.9), int(r_head * 1.1)), 0, 0, 360, 1, -1)
    elif kind == "side_silhouette":
        n_v = rng.randint(5, 9)
        cx, cy = rng.randint(0, cs - 1), rng.randint(0, cs - 1)
        angs = sorted([rng.uniform(0.0, 2.0 * math.pi) for _ in range(n_v)])
        pts = np.array(
            [[int(cx + math.cos(a) * rng.randint(24, cs // 2)), int(cy + math.sin(a) * rng.randint(24, cs // 2))] for a in angs],
            dtype=np.int32,
        )
        cv2.fillPoly(shape_m, [pts], 1)
    else:
        cx, cy = rng.randint(cs // 4, 3 * cs // 4), rng.randint(cs // 4, 3 * cs // 4)
        n_v = rng.randint(10, 18)
        pts = []
        for k in range(n_v):
            a = 2.0 * math.pi * k / n_v
            rad = rng.randint(36, 72) if k % 2 == 0 else rng.randint(14, 34)
            pts.append([int(cx + math.cos(a) * rad), int(cy + math.sin(a) * rad)])
        cv2.fillPoly(shape_m, [np.array(pts, dtype=np.int32)], 1)

    # Don't wipe out more than 55% of remaining tone_mask!
    rem = int((tone_mask & (1 - shape_m)).sum())
    if rem < int(cs * cs * 0.22):
        return

    # 65% thick bright white rim/halo outline around foreground silhouette!
    rim_w = rng.randint(3, 10) if rng.random() < 0.65 else 0
    if rim_w > 0:
        dil = cv2.dilate(shape_m, np.ones((rim_w * 2 + 1, rim_w * 2 + 1), np.uint8))
        rim = (dil > 0) & (shape_m == 0)
        target[rim] = 255.0
        gt_dens[rim] = 255.0
        tone_mask[rim] = 0

    fill_roll = rng.random()
    fg = shape_m > 0
    if fill_roll < 0.45:
        # Solid black manga hair / dark shadow silhouette (with optional small white face cutout!)
        target[fg] = 0.0
        gt_dens[fg] = 0.0
        if kind == "spiky_hair" and rng.random() < 0.55:
            er = cv2.erode(shape_m, np.ones((15, 15), np.uint8))
            ys_e, xs_e = np.where(er > 0)
            if len(ys_e) > 50:
                face_m = np.zeros((cs, cs), dtype=np.uint8)
                cv2.ellipse(face_m, (int(xs_e.mean()), int(ys_e.max())), (rng.randint(18, 42), rng.randint(16, 36)), 0, 0, 360, 1, -1)
                face_m &= er
                target[face_m > 0] = 255.0
                gt_dens[face_m > 0] = 255.0
    elif fill_roll < 0.80:
        # White character/face/clothes with crisp black ink outline + internal detail lines
        target[fg] = 255.0
        gt_dens[fg] = 255.0
        cnts, _ = cv2.findContours(shape_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(target, cnts, -1, 0.0, rng.randint(2, 4))
        cv2.drawContours(gt_dens, cnts, -1, 0.0, rng.randint(2, 4))
        if rng.random() < 0.6:
            lines_fg = draw_random_ink_lines(cs, cs, rng).astype(np.float32)
            target[fg] = np.minimum(target[fg], lines_fg[fg])
    else:
        # Foreground wearing a 2nd competing screentone + black outline!
        ft, fd = s_gen.sample_field_with_density(cs, cs, rng)
        target[fg] = ft[fg]
        gt_dens[fg] = fd[fg]
        cnts, _ = cv2.findContours(shape_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(target, cnts, -1, 0.0, rng.randint(2, 4))
        cv2.drawContours(gt_dens, cnts, -1, 0.0, rng.randint(2, 4))
    tone_mask[fg] = 0


def _draw_untouched_speech_bubbles(
    target: np.ndarray,
    gt_dens: np.ndarray,
    tone_mask: np.ndarray,
    rng: random.Random,
) -> None:
    """Draw 1-2 untouched manga speech bubbles with fake vertical text strokes outside the target hole."""
    cs = target.shape[0]
    for _ in range(rng.randint(1, 2)):
        bm = np.zeros((cs, cs), dtype=np.uint8)
        ry = rng.randint(22, 56)
        rx = max(14, int(ry * rng.uniform(0.35, 0.80)))
        cy = rng.randint(ry // 2, cs - ry // 2)
        cx = rng.randint(rx // 2, cs - rx // 2)
        if rng.random() < 0.72:
            cv2.ellipse(bm, (cx, cy), (rx, ry), rng.randint(-8, 8), 0, 360, 1, -1)
        else:
            cv2.rectangle(bm, (max(0, cx - rx), max(0, cy - ry)), (min(cs - 1, cx + rx), min(cs - 1, cy + ry)), 1, -1)
        if int((tone_mask & (1 - bm)).sum()) < int(cs * cs * 0.25):
            continue
        b_bool = bm > 0
        target[b_bool] = 255.0
        gt_dens[b_bool] = 255.0
        cnts, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if rng.random() < 0.82:
            cv2.drawContours(target, cnts, -1, 0.0, rng.randint(2, 3))
            cv2.drawContours(gt_dens, cnts, -1, 0.0, rng.randint(2, 3))
        # Fake vertical manga text strokes inside the untouched bubble!
        n_cols = max(1, min(4, rx // 9))
        for ci in range(n_cols):
            tx = cx - (n_cols - 1) * 5 + ci * 10 + rng.randint(-2, 2)
            ty0 = max(4, cy - int(ry * 0.65))
            ty1 = min(cs - 4, cy + int(ry * 0.65))
            y_cur = ty0
            while y_cur < ty1 - 6:
                if bm[min(cs - 1, y_cur), max(0, min(cs - 1, tx))] > 0:
                    cv2.line(target, (tx - rng.randint(1, 3), y_cur), (tx + rng.randint(1, 3), y_cur + rng.randint(2, 5)), 0.0, rng.randint(1, 2))
                y_cur += rng.randint(5, 9)
        tone_mask[b_bool] = 0


def _draw_manga_effects(
    target: np.ndarray,
    gt_dens: np.ndarray,
    tone_mask: np.ndarray,
    rng: random.Random,
) -> None:
    """Add real manga visual effects outside hole: radial speedlines, parallel hatching, or soft white light flare."""
    cs = target.shape[0]
    eff = rng.choice(["speedlines", "parallel_hatch", "white_flare"])
    if eff == "white_flare":
        # Soft white spotlight / airbrush fade-out (common in dramatic/shoujo panels!)
        yy, xx = np.mgrid[0:cs, 0:cs].astype(np.float32)
        cx, cy = rng.uniform(0, cs), rng.uniform(0, cs)
        rad = rng.uniform(cs * 0.18, cs * 0.45)
        alpha = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad))) * rng.uniform(0.45, 0.92)
        target[:] = target * (1.0 - alpha) + 255.0 * alpha
        gt_dens[:] = gt_dens * (1.0 - alpha) + 255.0 * alpha
    elif eff == "speedlines":
        # Converging radial focus lines (drawn in black or white near edges)
        cx, cy = rng.uniform(cs * 0.15, cs * 0.85), rng.uniform(cs * 0.15, cs * 0.85)
        col = 0.0 if rng.random() < 0.70 else 255.0
        n_rays = rng.randint(14, 34)
        em = np.zeros((cs, cs), dtype=np.uint8)
        for _ in range(n_rays):
            a = rng.uniform(0.0, 2.0 * math.pi)
            r0 = rng.uniform(cs * 0.30, cs * 0.65)
            r1 = cs * 1.4
            p0 = (int(cx + math.cos(a) * r0), int(cy + math.sin(a) * r0))
            p1 = (int(cx + math.cos(a) * r1), int(cy + math.sin(a) * r1))
            cv2.line(em, p0, p1, 1, rng.randint(1, 3), lineType=cv2.LINE_AA)
        target[em > 0] = col
        gt_dens[em > 0] = col
    else:
        # Parallel motion streaks / hatching band on one side of the panel
        ang = rng.uniform(0.0, math.pi)
        col = 0.0 if rng.random() < 0.65 else 255.0
        em = np.zeros((cs, cs), dtype=np.uint8)
        for _ in range(rng.randint(10, 24)):
            ox, oy = rng.uniform(0, cs), rng.uniform(0, cs)
            L = rng.uniform(cs * 0.25, cs * 0.85)
            p0 = (int(ox - math.cos(ang) * L * 0.5), int(oy - math.sin(ang) * L * 0.5))
            p1 = (int(ox + math.cos(ang) * L * 0.5), int(oy + math.sin(ang) * L * 0.5))
            cv2.line(em, p0, p1, 1, rng.randint(1, 2), lineType=cv2.LINE_AA)
        target[em > 0] = col
        gt_dens[em > 0] = col


def _apply_scan_realism(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Subtle print/scan realism: off-white paper, slightly lifted black ink, mild print softness/JPEG."""
    out = img.copy()
    if rng.random() < 0.50:
        lo = rng.uniform(0.0, 20.0)
        hi = rng.uniform(245.0, 255.0)
        out = lo + (out / 255.0) * (hi - lo)
    if rng.random() < 0.45:
        out = cv2.GaussianBlur(out.astype(np.float32), (3, 3), rng.uniform(0.30, 0.65))
    elif rng.random() < 0.45:
        ok, enc = cv2.imencode(".jpg", np.clip(out, 0, 255).round().astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(78, 95)])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
            if dec is not None:
                out = dec.astype(np.float32)
    return np.clip(out, 0.0, 255.0)


class MixedScreentoneExtenderDataset(Dataset):
    def __init__(
        self,
        real_cache_dir: Path | None,
        csp_path: Path | None,
        asset_bank_dir: Path | None = None,
        crop_size: int = 256,
        real_prob: float = 0.40,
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
        if real_cache_dir and real_cache_dir.exists():
            for p in sorted(real_cache_dir.glob("*_orig.png")):
                stem = p.name[:-9]
                if (real_cache_dir / f"{stem}_mask.png").exists():
                    self.real_stems.append(real_cache_dir / stem)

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

    def _sample_synthetic(self, rng: random.Random) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str]:
        cs = self.crop_size
        s_gen = self._get_synth()
        composer = self._get_composer()
        mode_roll = rng.random()

        # --- ON-THE-FLY STATISTICAL & PARAMETRIC MODES (zero fixed sprites; uses stats_model.json + layout_bank.npz) ---
        if composer is not None and mode_roll < 0.68:
            if mode_roll < 0.40:
                img_in, mask_neg, mask_pos, target, gt_dens, tag = composer.compose_style_panel(
                    cs, s_gen, rng, self.hard_mode,
                    punch_hole_fn=punch_hole_mask,
                    sample_pos_fn=sample_human_pos_mask,
                    frame_fn=_draw_panel_frame_and_gutters,
                    draw_lines_fn=draw_random_ink_lines,
                    scan_fn=_apply_scan_realism,
                )
            else:
                img_in, mask_neg, mask_pos, target, gt_dens, tag = composer.compose_dynamic_multipanel(
                    cs, s_gen, rng, self.hard_mode,
                    punch_hole_fn=punch_hole_mask,
                    sample_pos_fn=sample_human_pos_mask,
                    draw_lines_fn=draw_random_ink_lines,
                    scan_fn=_apply_scan_realism,
                )
            return img_in, mask_neg, mask_pos, target, gt_dens, 1.0, tag

        tone_a, dens_a = s_gen.sample_field_with_density(cs, cs, rng)
        target = tone_a.copy()
        gt_dens = dens_a.copy()
        tone_a_mask = np.ones((cs, cs), dtype=np.uint8)

        # If bank is loaded, remaining 35% splits into 23% Multi-Tone Conflict + 12% Pure Tone Stress
        if composer is not None:
            mode_roll = 0.50 if mode_roll < 0.88 else 0.92
        # --- MODE 1 (35% fallback): Procedural Cluttered Manga Panel ---
        if mode_roll < 0.35:
            # 1a. Panel frame + white outer gutters + peeking adjacent panel (70%)
            if rng.random() < 0.70:
                _draw_panel_frame_and_gutters(target, gt_dens, tone_a_mask, s_gen, rng)
            # 1b. Foreground character / spiky hair with white rim outline (75%, 1-2 objects!)
            if rng.random() < 0.75:
                for _ in range(rng.randint(1, 2)):
                    _draw_character_with_white_rim(target, gt_dens, tone_a_mask, s_gen, rng)
            # 1c. Untouched speech bubble(s) elsewhere in the panel (45%)
            if rng.random() < 0.45:
                _draw_untouched_speech_bubbles(target, gt_dens, tone_a_mask, rng)
            # 1d. Manga effects (speedlines / hatching / soft white light flare) (35%)
            if rng.random() < 0.35:
                _draw_manga_effects(target, gt_dens, tone_a_mask, rng)

            # Punch hole DIRECTLY inside remaining tone_a_mask (0px moat -> hugs borders, white rims, hair!)
            mask_neg = punch_hole_mask(tone_a_mask, rng, hard_mode=self.hard_mode)
            mask_pos = sample_human_pos_mask(tone_a_mask, mask_neg, rng, force_active=False, allow_zero_prob=0.40)
            tag = "v2_panel_1m" if mask_pos.sum() == 0 else "v2_panel_2m"

        # --- MODE 2 (30%): Hard Multi-Tone Conflict Scene (with realistic human brush-dab mask_pos!) ---
        elif mode_roll < 0.65:
            tone_b, dens_b = s_gen.sample_field_with_density(cs, cs, rng)
            if rng.random() < 0.45:
                tone_c, dens_c = s_gen.sample_field_with_density(cs, cs, rng)
            else:
                tone_c = np.full((cs, cs), 255.0, dtype=np.float32)
                dens_c = np.full((cs, cs), 255.0, dtype=np.float32)
            yy, xx = np.mgrid[0:cs, 0:cs].astype(np.float32)
            sub = rng.choice(["diag_3zone", "voronoi", "island_in_foreign", "s_curve"])
            mask_neg = np.zeros((cs, cs), dtype=np.uint8)
            donor_full = np.zeros((cs, cs), dtype=np.uint8)

            if sub == "s_curve":
                amp = rng.uniform(14.0, 36.0)
                freq = rng.uniform(0.02, 0.05)
                ph = rng.uniform(0.0, 6.28)
                if rng.random() < 0.5:
                    reg_a = xx < (cs * rng.uniform(0.45, 0.65) + amp * np.sin(yy * freq + ph))
                else:
                    reg_a = yy < (cs * rng.uniform(0.45, 0.65) + amp * np.sin(xx * freq + ph))
                target = np.where(reg_a, tone_a, tone_b)
                gt_dens = np.where(reg_a, dens_a, dens_b)
                reg_u8 = reg_a.astype(np.uint8)
                # Optional panel frame / hair rim clutter on top
                if rng.random() < 0.45:
                    _draw_panel_frame_and_gutters(target, gt_dens, reg_u8, s_gen, rng)
                if rng.random() < 0.45:
                    _draw_character_with_white_rim(target, gt_dens, reg_u8, s_gen, rng)
                mask_neg = punch_hole_mask(reg_u8, rng, hard_mode=self.hard_mode)
                donor_full = (reg_u8 & (mask_neg == 0)).astype(np.uint8)
            elif sub == "diag_3zone":
                th = rng.uniform(0.0, math.pi)
                proj = (xx - cs / 2.0) * math.cos(th) + (yy - cs / 2.0) * math.sin(th)
                c1, c2 = rng.uniform(-cs * 0.25, -cs * 0.08), rng.uniform(cs * 0.08, cs * 0.25)
                div_w = rng.uniform(2.5, 9.0)
                reg_a = proj < (c1 - div_w)
                reg_mid = (proj >= (c1 + div_w)) & (proj <= (c2 - div_w))
                reg_c = proj > (c2 + div_w)
                div_line = (~reg_a) & (~reg_mid) & (~reg_c)
                if rng.random() < 0.5:
                    target = np.where(reg_c, tone_b, tone_a)
                    gt_dens = np.where(reg_c, dens_b, dens_a)
                    donor_full[reg_a] = 1
                else:
                    target = np.where(reg_a, tone_a, tone_b)
                    gt_dens = np.where(reg_a, dens_a, dens_b)
                    donor_full[reg_c] = 1
                div_col = 0.0 if rng.random() < 0.7 else 255.0
                target[div_line] = div_col
                gt_dens[div_line] = div_col
                mask_neg[reg_mid] = 1
            elif sub == "voronoi":
                pts = [(rng.uniform(24, cs - 24), rng.uniform(24, cs - 24)) for _ in range(3)]
                dists = [((xx - px) ** 2 + (yy - py) ** 2) for px, py in pts]
                owner = np.argmin(np.stack(dists, axis=0), axis=0)
                target = np.where(owner == 2, tone_b, tone_a)
                gt_dens = np.where(owner == 2, dens_b, dens_a)
                edges = cv2.Canny((owner * 80).astype(np.uint8), 30, 100)
                seams = cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0
                target[seams] = 0.0
                gt_dens[seams] = 0.0
                donor_full[(owner == 0) & (~seams)] = 1
                mask_neg[(owner == 1) & (~seams)] = 1
            else:
                # Island hole sitting inside foreign Tone B, with donor Tone A in a separate region!
                target = tone_b.copy()
                gt_dens = dens_b.copy()
                dx0, dy0 = rng.randint(0, cs // 3), rng.randint(0, cs // 3)
                dw, dh = rng.randint(cs // 3, cs // 2), rng.randint(cs // 2, cs - dy0)
                donor_m = np.zeros((cs, cs), dtype=np.uint8)
                donor_m[dy0 : dy0 + dh, dx0 : dx0 + dw] = 1
                target[donor_m > 0] = tone_a[donor_m > 0]
                gt_dens[donor_m > 0] = dens_a[donor_m > 0]
                cnts, _ = cv2.findContours(donor_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(target, cnts, -1, 0.0, 2)
                cv2.drawContours(gt_dens, cnts, -1, 0.0, 2)
                donor_full = cv2.erode(donor_m, np.ones((5, 5), np.uint8))
                avail = cv2.erode((1 - donor_m).astype(np.uint8), np.ones((7, 7), np.uint8))
                mask_neg = punch_hole_mask(avail, rng, hard_mode=self.hard_mode)
                target[mask_neg > 0] = tone_a[mask_neg > 0]
                gt_dens[mask_neg > 0] = dens_a[mask_neg > 0]
                if rng.random() < 0.45:
                    c_m = np.zeros((cs, cs), dtype=np.uint8)
                    c_m[cs - 64 :, cs - 64 :] = 1
                    c_m &= ((mask_neg == 0) & (donor_full == 0)).astype(np.uint8)
                    target[c_m > 0] = tone_c[c_m > 0]
                    gt_dens[c_m > 0] = dens_c[c_m > 0]

            if int(mask_neg.sum()) < 128 or int(donor_full.sum()) < 128:
                mask_neg = punch_hole_mask(np.ones((cs, cs), dtype=np.uint8), rng, hard_mode=self.hard_mode)
                donor_full = (1 - mask_neg).astype(np.uint8)
                target = tone_a.copy()
                gt_dens = dens_a.copy()
            # KEY FIX: sample rough partial human brush mask_pos (5%-100%) inside donor_full!
            mask_pos = sample_human_pos_mask(donor_full, mask_neg, rng, force_active=True)
            tone_a_mask = (donor_full | mask_neg).astype(np.uint8)
            tag = f"v2_multi_{sub}"

        # --- MODE 3 (20%): Multi-Panel Page Crop (2-3 panels separated by white gutters + black frames) ---
        elif mode_roll < 0.85:
            bw = rng.randint(2, 5)
            gut = rng.randint(8, 20)
            yy, xx = np.mgrid[0:cs, 0:cs].astype(np.float32)
            split_kind = rng.choice(["vert", "horiz", "diag", "grid_3"])
            if split_kind == "vert":
                cx = rng.randint(int(cs * 0.42), int(cs * 0.65))
                if rng.random() < 0.5:
                    p1 = xx < (cx - gut // 2)
                    p2 = xx > (cx + gut // 2)
                else:
                    p1 = xx > (cx + gut // 2)
                    p2 = xx < (cx - gut // 2)
                panels_other = [p2]
            elif split_kind == "horiz":
                cy = rng.randint(int(cs * 0.42), int(cs * 0.65))
                if rng.random() < 0.5:
                    p1 = yy < (cy - gut // 2)
                    p2 = yy > (cy + gut // 2)
                else:
                    p1 = yy > (cy + gut // 2)
                    p2 = yy < (cy - gut // 2)
                panels_other = [p2]
            elif split_kind == "diag":
                th = rng.uniform(-0.35, 0.35) + rng.choice([0.0, math.pi / 2.0])
                proj = (xx - cs * rng.uniform(0.42, 0.58)) * math.cos(th) + (yy - cs * rng.uniform(0.42, 0.58)) * math.sin(th)
                p1 = proj < (-gut * 0.5)
                p2 = proj > (gut * 0.5)
                panels_other = [p2]
            else:
                cx = rng.randint(int(cs * 0.45), int(cs * 0.62))
                cy = rng.randint(int(cs * 0.42), int(cs * 0.60))
                p1 = xx < (cx - gut // 2)
                p2 = (xx > (cx + gut // 2)) & (yy < (cy - gut // 2))
                p3 = (xx > (cx + gut // 2)) & (yy > (cy + gut // 2))
                panels_other = [p2, p3]

            # Fill white gutters first
            target[:] = 255.0
            gt_dens[:] = 255.0
            target[p1] = tone_a[p1]
            gt_dens[p1] = dens_a[p1]
            tone_a_mask = p1.astype(np.uint8)

            # Fill each neighboring panel with distinct foreign tone / white / black!
            for po in panels_other:
                r_o = rng.random()
                if r_o < 0.55:
                    ot, od = s_gen.sample_field_with_density(cs, cs, rng)
                elif r_o < 0.80:
                    ot = np.full((cs, cs), 255.0, dtype=np.float32)
                    od = np.full((cs, cs), 255.0, dtype=np.float32)
                else:
                    ot = np.zeros((cs, cs), dtype=np.float32)
                    od = np.zeros((cs, cs), dtype=np.float32)
                target[po] = ot[po]
                gt_dens[po] = od[po]
                cnts_o, _ = cv2.findContours(po.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(target, cnts_o, -1, 0.0, bw)
                cv2.drawContours(gt_dens, cnts_o, -1, 0.0, bw)

            # Optional foreground hair/bubble inside Panel 1
            if rng.random() < 0.55:
                _draw_character_with_white_rim(target, gt_dens, tone_a_mask, s_gen, rng)
            if rng.random() < 0.35:
                _draw_untouched_speech_bubbles(target, gt_dens, tone_a_mask, rng)

            # Draw crisp black frame around Panel 1
            cnts_1, _ = cv2.findContours(p1.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            bm1 = np.zeros((cs, cs), dtype=np.uint8)
            cv2.drawContours(bm1, cnts_1, -1, 1, bw)
            target[bm1 > 0] = 0.0
            gt_dens[bm1 > 0] = 0.0
            tone_a_mask[bm1 > 0] = 0

            mask_neg = punch_hole_mask(tone_a_mask, rng, hard_mode=self.hard_mode)
            mask_pos = sample_human_pos_mask(tone_a_mask, mask_neg, rng, force_active=False, allow_zero_prob=0.45)
            tag = f"v2_mpanel_{split_kind}"

        # --- MODE 4 (15%): Clean / Aggressive Pure Tone Stress (keeps raw periodic precision razor-sharp!) ---
        else:
            mask_neg = punch_hole_mask(tone_a_mask, rng, hard_mode=True)
            mask_pos = sample_human_pos_mask(tone_a_mask, mask_neg, rng, force_active=False, allow_zero_prob=0.50)
            tag = "v2_pure_1m" if mask_pos.sum() == 0 else "v2_pure_2m"

        # Subtle scan/print realism on 30% of synthetic samples (consistent across target & img_in!)
        if rng.random() < 0.30:
            target = _apply_scan_realism(target, rng)

        # Clean contract inside mask_neg: 60% pure white (removal) vs 40% drafted hint ink lines (keep!)
        # Clip hint lines to the active panel region so strokes never cross white page gutters into other panels.
        if rng.random() < 0.40:
            lines = draw_random_ink_lines(cs, cs, rng).astype(np.float32)
            panel_clip = (tone_a_mask > 0) | (mask_neg > 0)
            lines = np.where(panel_clip, lines, 255.0)
            target = np.minimum(target, lines)
            img_in = np.where(mask_neg > 0, lines, target)
            tag += "+lines"
        else:
            img_in = np.where(mask_neg > 0, 255.0, target)
            tag += "+blank"

        return img_in, mask_neg, mask_pos, target, gt_dens, 1.0, tag

    def _sample_real(self, rng: random.Random) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str]:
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
                y0 = max(0, min(h - cs, cy - cs // 2 + rng.randint(-48, 48)))
                x0 = max(0, min(w - cs, cx - cs // 2 + rng.randint(-48, 48)))
            else:
                y0, x0 = rng.randint(0, h - cs), rng.randint(0, w - cs)
            orig = orig[y0 : y0 + cs, x0 : x0 + cs]
            mask = mask[y0 : y0 + cs, x0 : x0 + cs]
            line = line[y0 : y0 + cs, x0 : x0 + cs]

        if rng.random() < 0.5:
            orig, mask, line = np.ascontiguousarray(orig[:, ::-1]), np.ascontiguousarray(mask[:, ::-1]), np.ascontiguousarray(line[:, ::-1])

        mask_neg = punch_hole_mask(mask, rng, hard_mode=self.hard_mode)
        # Human-like partial brush dab OR 1-mask OR full cluster on real mined crops too!
        mask_pos = sample_human_pos_mask(mask, mask_neg, rng, force_active=False, allow_zero_prob=0.45)
        tag = "real_1mask" if mask_pos.sum() == 0 else "real_2mask"

        # 40% real Erika drafted lines vs 60% blank white hole inside mask_neg
        if rng.random() < 0.40:
            img_in = np.where(mask_neg > 0, line, orig)
            tag += "+erika"
        else:
            img_in = np.where(mask_neg > 0, 255.0, orig)
            tag += "+blank"

        # Real data has NO guessed/blurred intensity label -> has_gt_int = 0.0!
        return img_in, mask_neg, mask_pos, orig, np.zeros_like(orig, dtype=np.float32), 0.0, tag

    def sample_raw(self, rng: random.Random):
        if self.real_stems and rng.random() < self.real_prob:
            return self._sample_real(rng)
        return self._sample_synthetic(rng)

    def __getitem__(self, idx: int):
        rng = random.Random()
        img_in, mask_neg, mask_pos, target, gt_dens, has_int, _ = self.sample_raw(rng)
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
    """Minimal 2-term screentone loss: masked Pixel L1 + Complex 2D FFT (linear + log1p).
    Using complex difference |Z_pred - Z_gt| (instead of ||Z_p|-|Z_t||) directly penalizes
    sub-pixel phase shifts as well as frequency/amplitude/DC errors."""

    def __init__(self, crop_size: int = 256, device: str = "cuda"):
        super().__init__()
        w1 = torch.hann_window(crop_size)
        self.register_buffer("win_2d", (w1[:, None] * w1[None, :])[None, None])
        self.to(device)

    @staticmethod
    def _complex_diff(zp: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
        dr = zp.real - zt.real
        di = zp.imag - zt.imag
        return torch.sqrt(dr * dr + di * di + 1e-8)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask_neg: torch.Tensor):
        pred_f, targ_f = pred.float(), target.float()
        m_neg = mask_neg.float()
        # Focus L1 on mask_neg + 16px seam ring (light weight outside so identity holds)
        seam = F.max_pool2d(m_neg, kernel_size=33, stride=1, padding=16)
        w_map = 0.1 + 0.9 * seam
        w_sum = w_map.sum().clamp_min(1.0)

        # 1. Masked Pixel L1 (exact spatial phase, local density, drafted ink lines)
        l_l1 = ((pred_f - targ_f).abs() * w_map).sum() / w_sum

        # 2. Complex 2D FFT difference (linear + log1p) on BOTH composited full image AND masked hole
        comp = targ_f * (1.0 - m_neg) + pred_f * m_neg
        dcf = self._complex_diff(
            torch.fft.rfft2(comp * self.win_2d, norm="ortho"),
            torch.fft.rfft2(targ_f * self.win_2d, norm="ortho"),
        )
        dch = self._complex_diff(
            torch.fft.rfft2(pred_f * m_neg, norm="ortho"),
            torch.fft.rfft2(targ_f * m_neg, norm="ortho"),
        )

        l_fft_lin = dcf.mean() + dch.mean()
        l_fft_log = torch.log1p(dcf * 4.0).mean() + torch.log1p(dch * 4.0).mean()
        l_fft = l_fft_lin + l_fft_log

        total = 1.0 * l_l1 + 2.0 * l_fft
        return total, {"l1": l_l1.item(), "fft": l_fft.item()}


class DINOv3ZoomPerceptualLoss(nn.Module):
    """Frozen DINOv3 patch-token perceptual loss on the 4x zoomed-out view (avg_pool2d(4) -> 256).
    Uses unit-sphere chord distance ||norm(fa) - norm(fb)||_2 across layers (3, 6, 9) so gradients stay
    linear down to <1/255 intensity shifts without blurring 1x halftone dots (1x L1 + FFT preserve sharpness).
    Works identically on both synthetic and real manga. Discarded at inference."""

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
        self.backbone = df.backbone.to(device=device, dtype=self.dtype).eval().requires_grad_(False)
        self.register_buffer("mean", df.mean.to(device=device, dtype=torch.float32))
        self.register_buffer("std", df.std.to(device=device, dtype=torch.float32))

    def forward(self, comp: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        H, W = comp.shape[-2:]
        a = F.interpolate(F.avg_pool2d(comp.float(), self.scale, self.scale), size=(H, W), mode="bilinear", align_corners=False)
        b = F.interpolate(F.avg_pool2d(target.float(), self.scale, self.scale), size=(H, W), mode="bilinear", align_corners=False)
        xa = ((a.repeat(1, 3, 1, 1) - self.mean) / self.std).to(self.dtype)
        xb = ((b.repeat(1, 3, 1, 1) - self.mean) / self.std).to(self.dtype)
        with torch.no_grad():
            hb = self.backbone(pixel_values=xb, output_hidden_states=True).hidden_states
        ha = self.backbone(pixel_values=xa, output_hidden_states=True).hidden_states
        tot = comp.new_zeros((), dtype=torch.float32)
        for li in self.layers:
            fa = F.normalize(ha[li][:, self.num_prefix :, :].float(), dim=-1)
            fb = F.normalize(hb[li][:, self.num_prefix :, :].float(), dim=-1)
            tot = tot + torch.sqrt(((fa - fb) ** 2).sum(dim=-1) + 1e-6).mean()
        return tot / float(len(self.layers))


# ---------------------------------------------------------------------------
# 6. Dataloader Preview & Training Entrypoint
# ---------------------------------------------------------------------------
def save_dataloader_preview(ds: MixedScreentoneExtenderDataset, out_path: Path, n: int = 8, seed: int = 77):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        # Alternate synthetic and real (when real cache exists) so user sees both streams!
        if ds.real_stems and (i % 2 == 1):
            img_in, m_neg, m_pos, target, _, _, tag = ds._sample_real(rng)
        else:
            img_in, m_neg, m_pos, target, _, _, tag = ds._sample_synthetic(rng)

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

    # 18 & 19. Real mined manga crops (held-out from cache if available)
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
    """Save live training batch preview (INPUT | [PRED_INT |] PRED_COMP | GT)."""
    b = min(x.shape[0], 4)
    cards = []
    for i in range(b):
        im_in = (x[i, 0].detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        m_neg = (x[i, 1].detach().float().cpu().numpy() > 0.5)
        pr = (pred[i, 0].detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        gt = (y[i, 0].detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        cp = np.where(m_neg, pr, im_in)
        sz = im_in.shape[0]
        if pred_int is not None:
            pi = (pred_int[i, 0].detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            card = Image.new("RGB", (sz * 4 + 18, sz + 22), (24, 24, 24))
            card.paste(Image.fromarray(im_in).convert("RGB"), (0, 22))
            card.paste(Image.fromarray(pi).convert("RGB"), (sz + 6, 22))
            card.paste(Image.fromarray(cp).convert("RGB"), (sz * 2 + 12, 22))
            card.paste(Image.fromarray(gt).convert("RGB"), (sz * 3 + 18, 22))
            ImageDraw.Draw(card).text((6, 4), f"TRAIN step {step} #{i} | INPUT | PRED_INT (P16-ViT) | PRED | GT", fill=(240, 240, 240))
        else:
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
    ap = argparse.ArgumentParser(description="Train MangaTone (Two-Path Axial-FFT + Intensity-ViT) screentone inpainter")
    ap.add_argument("--manga-dir", type=str, default="", help="Optional manga pages dir for --mine-real")
    ap.add_argument("--real-cache", type=str, default="", help="Optional mined real manga screentone cache dir")
    ap.add_argument("--csp-path", type=str, default="", help="Optional external screentone renderer path (loaded dynamically)")
    ap.add_argument("--asset-bank", type=str, default="output/manga_composition_bank", help="Prebuilt statistical composition model & asset bank dir (built via scripts/build_manga_bank.py)")
    ap.add_argument("--out-dir", type=str, default="output/mangatone")
    ap.add_argument("--tb-dir", type=str, default="", help="Optional separate TensorBoard log dir (e.g. /content/tb/run on Colab SSD)")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable activation checkpointing in FFT blocks (saves VRAM on 8GB GPUs)")
    ap.add_argument("--resume", type=str, default="", help="Optional .pt or .safetensors weights to initialize from (strict=False)")
    ap.add_argument("--auto-resume", action="store_true", help="Automatically resume full training state from <out-dir>/training_state.pt")
    ap.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Mixed precision mode")
    ap.add_argument("--val-mountain", type=str, default="", help="Optional real manga validation image #1")
    ap.add_argument("--val-dense", type=str, default="", help="Optional real manga validation image #2")
    ap.add_argument("--mine-real", type=int, default=0, help="Mine N real manga screentone crops into --real-cache and exit")
    ap.add_argument("--preview-data", type=int, default=0, help="Save N dataloader preview samples and exit")
    ap.add_argument("--preview-out", type=str, default="")
    ap.add_argument("--int-weight", type=float, default=15.0, help="Hole-weighted L2 synthetic gt_density probe weight (0 on real data)")
    ap.add_argument("--dino-weight", type=float, default=0.0, help="Optional DINOv3 L3,6,9 4x zoomed-out patch-token perceptual loss weight (e.g. 0.35)")
    ap.add_argument("--dino-scale", type=int, default=4, help="Downsample factor before DINOv3 perceptual loss (default 4)")
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--real-prob", type=float, default=0.25)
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
        mine_real_manga_tones(Path(args.manga_dir), Path(args.real_cache), target_count=args.mine_real, seed=args.seed)
        if args.preview_data == 0:
            return

    ds = MixedScreentoneExtenderDataset(
        real_cache_dir=Path(args.real_cache) if args.real_cache else None,
        csp_path=Path(args.csp_path) if args.csp_path else None,
        asset_bank_dir=Path(args.asset_bank) if args.asset_bank else None,
        crop_size=args.crop_size,
        real_prob=args.real_prob,
        length=args.steps * args.batch_size * args.grad_accum + 1000,
        hard_mode=args.hard_mode,
    )

    if args.preview_data > 0:
        out_p = Path(args.preview_out) if args.preview_out else Path(args.out_dir) / "dataloader_preview.png"
        save_dataloader_preview(ds, out_p, n=args.preview_data, seed=args.seed)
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
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_int = y_int.to(device, non_blocking=True)
            has_int = has_int.to(device, non_blocking=True)
            m_neg = x[:, 1:2]

            with torch.amp.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=use_amp):
                pred, pred_int = net(x, return_intensity=True)
            loss, st = crit(pred, y, m_neg)

            int_val = 0.0
            if args.int_weight > 0.0:
                w_int = (0.05 + 0.95 * m_neg.float()) * has_int.view(-1, 1, 1, 1)
                l_int = (((pred_int.float() - y_int.float()) ** 2) * w_int).sum() / w_int.sum().clamp_min(1.0)
                loss = loss + args.int_weight * l_int
                int_val = l_int.item()

            dino_val = 0.0
            if dino_crit is not None:
                comp = y.float() * (1.0 - m_neg.float()) + pred.float() * m_neg.float()
                l_dino = dino_crit(comp, y.float())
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
            int_rmse = math.sqrt(max(avg["int"], 0.0))
            int_w = args.int_weight * avg["int"]
            dino_s = f" dino={avg['dino']:.4f}[w={args.dino_weight*avg['dino']:.4f}]" if dino_crit is not None else ""
            print(
                f"step {step:6d}/{args.steps} | lr={lr_now:.2e} | {it_s:.2f} step/s | "
                f"loss={avg['loss']:.4f} (l1={avg['l1']:.4f} fft={avg['fft']:.4f} "
                f"int_l2={avg['int']:.5f}[w={int_w:.4f},rmse={int_rmse:.4f}]{dino_s})",
                flush=True,
            )
            if writer is not None:
                writer.add_scalar("train/loss", avg["loss"], step)
                writer.add_scalar("train/l1", avg["l1"], step)
                writer.add_scalar("train/fft", avg["fft"], step)
                writer.add_scalar("train/lr", lr_now, step)
                writer.add_scalar("train/step_per_sec", it_s, step)
                writer.add_scalar("train/int_l2", avg["int"], step)
                writer.add_scalar("train/int_weighted", int_w, step)
                writer.add_scalar("train/int_rmse", int_rmse, step)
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
