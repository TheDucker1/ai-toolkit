"""Fast per-image tone & screentone shift matcher for manga inpaint/edit outputs.

Given a single (orig, edit) pair:
  1. Uses frozen DINOv3 ViT-S+/16 (L6 + L12 z-score cosine distance) to locate
     semantically edited regions + their smeared border halo, upsampled bilinearly
     to full pixel resolution so CNN training samples arbitrary 1-pixel offsets.
  2. Fits a pure spatially-invariant 4-ResBlock Delta CNN (`out = edit + net(edit)`)
     on vectorized random 32x32 unedited patches using:
       0.15 * L1 + local(mean, 2*std) + per-patch quantile + 3.0 * 2D FFT magnitude
     (~2 seconds on GPU).
  3. Outputs the corrected edit and a feathered composite onto `orig` using either
     a user-supplied `--mask` or a tight auto-refined mask confined strictly inside
     the DINOv3 edit region.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def local_mean_std(x: torch.Tensor, k: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    pad = k // 2
    mu = F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), k, stride=1)
    mu2 = F.avg_pool2d(F.pad(x * x, (pad, pad, pad, pad), mode="reflect"), k, stride=1)
    std = (mu2 - mu * mu).clamp_min(1e-6).sqrt()
    return mu, std


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, padding_mode="reflect"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PureResDeltaCNN(nn.Module):
    """Spatially-invariant 4-ResBlock Delta CNN (~75K params)."""

    def __init__(self, in_ch: int = 3, hidden: int = 32, n_blocks: int = 4):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
        )
        self.body = nn.Sequential(*[ResBlock(hidden) for _ in range(n_blocks)])
        self.tail = nn.Conv2d(hidden, in_ch, 3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        delta = self.tail(self.body(self.head(x)))
        return x + delta, delta


@torch.inference_mode()
def dinov3_reject_mask(
    orig_u8: np.ndarray,
    edit_u8: np.ndarray,
    device: str = "cuda",
    z_thresh: float = 4.5,
    draft_filter=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (reject_mask_u8, z_score_map_f32) at full (H, W) resolution via DINOv3 L6+L12."""
    if draft_filter is None:
        from toolkit.manga_lineart_dataloader_pack.draft_filter import DINOv3DraftFilter
        draft_filter = DINOv3DraftFilter(device=device)

    h, w = orig_u8.shape[:2]
    ps = draft_filter.patch_size
    h16, w16 = (h // ps) * ps, (w // ps) * ps
    gh, gw = h16 // ps, w16 // ps

    x = torch.stack(
        [torch.from_numpy(orig_u8[:h16, :w16]), torch.from_numpy(edit_u8[:h16, :w16])], dim=0
    ).permute(0, 3, 1, 2).float().to(device) / 255.0
    x = (x - draft_filter.mean) / draft_filter.std

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
        out = draft_filter.backbone(pixel_values=x, output_hidden_states=True)

    z_maps = []
    for layer in (6, 12):
        feat = out.hidden_states[layer][:, draft_filter.num_prefix :, :].float()
        feat = F.normalize(feat, dim=-1)
        dist = (1.0 - (feat[0] * feat[1]).sum(dim=-1)).reshape(gh, gw).cpu().numpy()
        med = float(np.median(dist))
        mad = float(np.median(np.abs(dist - med))) + 1e-5
        z_maps.append((dist - med) / mad)

    z_comb = 0.5 * (z_maps[0] + z_maps[1])
    # Bilinear upsample to full pixel resolution (arbitrary 1px patch offsets!)
    z_full = cv2.resize(z_comb.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    reject = (z_full > z_thresh).astype(np.uint8)
    # Remove tiny 1-token specks
    num, labels, stats, _ = cv2.connectedComponentsWithStats(reject, connectivity=8)
    clean = np.zeros_like(reject)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= ps * ps:
            clean[labels == i] = 1
    return clean, z_full


def refine_tight_mask_inside_dino(
    orig_u8: np.ndarray,
    edit_u8: np.ndarray,
    dino_mask: np.ndarray,
    dilate_px: int = 4,
) -> np.ndarray:
    """Refine a pixel-tight composite mask strictly inside the DINOv3 semantic edit region."""
    o = orig_u8.mean(axis=2).astype(np.float32)
    e = edit_u8.mean(axis=2).astype(np.float32)
    d_blur = np.abs(cv2.GaussianBlur(e, (0, 0), 2.0) - cv2.GaussianBlur(o, (0, 0), 2.0))
    # Compute background stats strictly OUTSIDE dino_mask
    bg = d_blur[dino_mask == 0]
    med = float(np.median(bg)) if bg.size > 0 else float(np.median(d_blur))
    mad = (float(np.median(np.abs(bg - med))) if bg.size > 0 else float(np.median(np.abs(d_blur - med)))) + 1e-4
    thresh = max(med + 4.5 * mad, 14.0)

    # Allow pixels strictly inside slightly padded dino_mask
    dino_pad = cv2.dilate(dino_mask, np.ones((17, 17), np.uint8))
    tight = ((d_blur > thresh) & (dino_pad > 0)).astype(np.uint8)
    tight = cv2.morphologyEx(tight, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    # Flood-fill interior holes
    h, w = tight.shape
    ff = tight.copy()
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 2)
    tight = np.where(ff != 2, 1, 0).astype(np.uint8)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        tight = cv2.dilate(tight, k)
    return tight


def match_edit_tone(
    orig_u8: np.ndarray,
    edit_u8: np.ndarray,
    comp_mask: np.ndarray | None = None,
    ring_px: int = 128,
    patch_size: int = 32,
    batch_size: int = 64,
    steps: int = 500,
    lr: float = 3e-3,
    feather_px: float = 3.0,
    device: str = "cuda",
    draft_filter=None,
) -> dict:
    """Fit PureResDeltaCNN on DINOv3-filtered arbitrary-offset patches and composite."""
    h, w = orig_u8.shape[:2]
    t0 = time.time()

    # 1. DINOv3 L6+L12 semantic patch rejection (never leaks edited patches into training)
    dino_reject, z_full = dinov3_reject_mask(orig_u8, edit_u8, device=device, draft_filter=draft_filter)
    t_dino = time.time() - t0

    # Composite mask: user mask if given, else tight pixel mask confined inside DINOv3 region
    if comp_mask is None:
        comp_mask = refine_tight_mask_inside_dino(orig_u8, edit_u8, dino_reject, dilate_px=4)
    else:
        comp_mask = (comp_mask > 0).astype(np.uint8)

    # Combine DINOv3 reject + comp_mask for training exclusion (zero false negatives!)
    train_reject = np.maximum(dino_reject, cv2.dilate(comp_mask, np.ones((15, 15), np.uint8)))

    # Valid arbitrary 1px top-left coords: ZERO overlap with train_reject
    integ = cv2.integral(train_reject)
    ps = (
        integ[patch_size:, patch_size:]
        - integ[:-patch_size, patch_size:]
        - integ[patch_size:, :-patch_size]
        + integ[:-patch_size, :-patch_size]
    )
    if ring_px > 0 and train_reject.any():
        ring_outer = cv2.dilate(
            train_reject, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_px * 2 + 1, ring_px * 2 + 1))
        )
        half = patch_size // 2
        in_ring = ring_outer[half : h - patch_size + half + 1, half : w - patch_size + half + 1] > 0
        valid_ys, valid_xs = np.where((ps == 0) & in_ring)
        if len(valid_ys) < 512:
            valid_ys, valid_xs = np.where(ps == 0)
    else:
        valid_ys, valid_xs = np.where(ps == 0)

    if len(valid_ys) == 0:
        raise RuntimeError("No valid unedited patches found outside reject mask.")

    # Move images + valid coords to GPU for fast vectorized patch gather!
    x_orig = torch.from_numpy(orig_u8.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
    x_edit = torch.from_numpy(edit_u8.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
    vy_t = torch.from_numpy(valid_ys.astype(np.int64)).to(device)
    vx_t = torch.from_numpy(valid_xs.astype(np.int64)).to(device)
    n_valid = len(valid_ys)

    # Precompute 2D patch offset grid on GPU: (P, P)
    dy = torch.arange(patch_size, device=device).view(1, patch_size, 1)
    dx = torch.arange(patch_size, device=device).view(1, 1, patch_size)

    core = 24
    m = (patch_size - core) // 2
    win_1d = torch.hann_window(core, device=device)
    win_2d = (win_1d[:, None] * win_1d[None, :])[None, None]

    net = PureResDeltaCNN(in_ch=3, hidden=32, n_blocks=4).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    t_fit0 = time.time()
    for _ in range(steps):
        idx = torch.randint(0, n_valid, (batch_size,), device=device)
        ys = vy_t[idx].view(batch_size, 1, 1) + dy  # (B, P, 1)
        xs = vx_t[idx].view(batch_size, 1, 1) + dx  # (B, 1, P)
        # Vectorized gather -> (3, B, P, P) -> (B, 3, P, P)
        in_b = x_edit[:, ys, xs].permute(1, 0, 2, 3)
        tg_b = x_orig[:, ys, xs].permute(1, 0, 2, 3)

        opt.zero_grad(set_to_none=True)
        pred_b, _ = net(in_b)
        p_c = pred_b[:, :, m:-m, m:-m]
        t_c = tg_b[:, :, m:-m, m:-m]

        l_l1 = F.l1_loss(p_c, t_c)
        mu_p, std_p = local_mean_std(p_c, 7)
        mu_t, std_t = local_mean_std(t_c, 7)
        l_stats = F.l1_loss(mu_p, mu_t) + 2.0 * F.l1_loss(std_p, std_t)
        l_quant = F.l1_loss(
            torch.sort(p_c.reshape(batch_size, 3, -1), dim=-1).values,
            torch.sort(t_c.reshape(batch_size, 3, -1), dim=-1).values,
        )
        l_fft = F.l1_loss(
            torch.fft.rfft2(p_c * win_2d, norm="ortho").abs(),
            torch.fft.rfft2(t_c * win_2d, norm="ortho").abs(),
        )
        loss = 0.15 * l_l1 + 1.0 * l_stats + 1.0 * l_quant + 3.0 * l_fft
        loss.backward()
        opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        full_pred, full_delta = net(x_edit.unsqueeze(0))
        corrected = (full_pred.clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        delta_vis = np.clip(128.0 + full_delta[0].permute(1, 2, 0).cpu().numpy() * 255.0 * 4.0, 0, 255).round().astype(np.uint8)

    if device == "cuda":
        torch.cuda.synchronize()
    t_fit = time.time() - t_fit0

    alpha = comp_mask.astype(np.float32)
    if feather_px > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=feather_px / 2.0)
    alpha = alpha[:, :, None]
    composited = np.clip(
        orig_u8.astype(np.float32) * (1.0 - alpha) + corrected.astype(np.float32) * alpha, 0, 255
    ).round().astype(np.uint8)

    return {
        "composited": composited,
        "corrected": corrected,
        "delta_vis": delta_vis,
        "dino_reject": dino_reject,
        "comp_mask": comp_mask,
        "n_valid_patches": n_valid,
        "t_dino": t_dino,
        "t_fit": t_fit,
    }


def main():
    ap = argparse.ArgumentParser(description="Match VAE/DiT tone & screentone shift on a single manga edit pair.")
    ap.add_argument("--orig", required=True, help="Path to original manga image")
    ap.add_argument("--edit", required=True, help="Path to edited/inpainted image")
    ap.add_argument("--mask", default="", help="Optional binary composite mask image (white=edited)")
    ap.add_argument("--out", required=True, help="Output path for composited image")
    ap.add_argument("--debug-grid", default="", help="Optional path to save a diagnostic comparison grid")
    ap.add_argument("--ring-px", type=int, default=128)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    orig_u8 = np.array(Image.open(args.orig).convert("RGB"))
    edit_u8 = np.array(Image.open(args.edit).convert("RGB"))
    comp_mask = None
    if args.mask:
        comp_mask = (np.array(Image.open(args.mask).convert("L")) > 127).astype(np.uint8)

    res = match_edit_tone(
        orig_u8,
        edit_u8,
        comp_mask=comp_mask,
        ring_px=args.ring_px,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(res["composited"]).save(args.out)
    print(
        f"Done! DINOv3={res['t_dino']:.2f}s | CNN fit={res['t_fit']:.2f}s | "
        f"valid patches={res['n_valid_patches']:,} | saved -> {args.out}",
        flush=True,
    )

    if args.debug_grid:
        # Build 2x4 diagnostic grid
        h, w = orig_u8.shape[:2]
        dino_vis = orig_u8.copy()
        dino_vis[res["dino_reject"] > 0] = (dino_vis[res["dino_reject"] > 0] * 0.5 + np.array([255, 160, 0]) * 0.5).astype(np.uint8)
        dino_vis[res["comp_mask"] > 0] = (orig_u8[res["comp_mask"] > 0] * 0.5 + np.array([255, 40, 40]) * 0.5).astype(np.uint8)

        alpha = cv2.GaussianBlur(res["comp_mask"].astype(np.float32), (0, 0), sigmaX=1.5)[:, :, None]
        raw_comp = np.clip(orig_u8.astype(np.float32) * (1.0 - alpha) + edit_u8.astype(np.float32) * alpha, 0, 255).round().astype(np.uint8)

        # Auto-center zoom on comp_mask
        ys, xs = np.where(res["comp_mask"] > 0)
        cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) > 0 else (h // 2, w // 2)
        y0_2x, x0_2x = max(0, min(h - 200, cy - 100)), max(0, min(w - 200, cx - 100))
        # Left border 4x zoom
        bx0 = int(xs.min()) if len(xs) > 0 else w // 2
        by0 = int(ys.min()) if len(ys) > 0 else h // 2
        y0_4x, x0_4x = max(0, min(h - 80, by0 - 10)), max(0, min(w - 80, bx0 - 40))

        def tile(arr, lbl, sz=384, near=False):
            im = Image.fromarray(arr).resize((sz, sz), Image.Resampling.NEAREST if near else Image.Resampling.LANCZOS)
            c = Image.new("RGB", (sz, sz + 24), (24, 24, 24))
            c.paste(im, (0, 24))
            ImageDraw.Draw(c).text((6, 5), lbl, fill=(240, 240, 240))
            return c

        r1 = [
            tile(dino_vis, "1. DINOv3 REJECT (orange) + TIGHT (red)"),
            tile(res["delta_vis"], "2. PURE RES-CNN DELTA x4 (128=0)"),
            tile(res["composited"], f"3. FINAL COMP (fit={res['t_fit']:.2f}s)"),
            tile(res["composited"][y0_2x : y0_2x + 200, x0_2x : x0_2x + 200], "4. 2x ZOOM: FINAL COMP", near=True),
        ]
        r2 = [
            tile(orig_u8[y0_4x : y0_4x + 80, x0_4x : x0_4x + 80], "4x ZOOM: ORIGINAL", near=True),
            tile(raw_comp[y0_4x : y0_4x + 80, x0_4x : x0_4x + 80], "4x ZOOM: RAW PASTE", near=True),
            tile(res["composited"][y0_4x : y0_4x + 80, x0_4x : x0_4x + 80], "4x ZOOM: FINAL COMP", near=True),
            tile(res["corrected"][y0_4x : y0_4x + 80, x0_4x : x0_4x + 80], "4x ZOOM: FULL CORRECTED", near=True),
        ]
        tw, th = r1[0].size
        grid = Image.new("RGB", (tw * 4 + 18, th * 2 + 12), (14, 14, 14))
        for i, c in enumerate(r1):
            grid.paste(c, (i * (tw + 6), 0))
        for i, c in enumerate(r2):
            grid.paste(c, (i * (tw + 6), th + 12))
        Path(args.debug_grid).parent.mkdir(parents=True, exist_ok=True)
        grid.save(args.debug_grid)
        print("Saved debug grid ->", args.debug_grid, flush=True)


if __name__ == "__main__":
    main()
