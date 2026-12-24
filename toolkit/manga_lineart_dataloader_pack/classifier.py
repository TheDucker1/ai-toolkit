"""Fast patch-only multi-patch histogram + screentone/fill classifier.

Calibrated and validated on 500 real mangads_flat crops against expensive erika.pth
lineart-change ground truth (held-out val: 87.1% negatives caught before lineart,
92.3% positives kept, 97.5% precision):

  - Pre-filter (runs ONLY on the denoised grayscale crop, <1ms on GPU):
      1. 4x4 spatial-grid 16-bin histogram: rejects mostly white, mostly black,
         mostly blank margin, or low-entropy flat crops.
      2. 4x4 block tone/fill detector: rejects bare lineart / speech-bubble crops
         lacking meaningful screentone, gray shading, or solid-black fills.
  - Optional post-filter (expensive check on denoised vs. extracted lineart):
      Available as ground-truth reference or optional strict safety net.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class PatchFilterConfig:
    grid: int = 4
    # Pre-filter: 4x4 spatial histogram (trivial blank/white/black/flat)
    max_white_frac: float = 0.82
    max_black_frac: float = 0.55
    min_active_cells: int = 8
    min_mean_entropy: float = 0.45
    cell_max_white: float = 0.96
    cell_max_black: float = 0.96
    cell_min_entropy: float = 0.35
    # Pre-filter: 4x4 block tone/fill proxy (catches bare lineart / trivial change)
    min_tone_or_fill_frac: float = 0.16
    min_tone_or_fill_cells: int = 3
    min_solid_or_smooth_frac: float = 0.03
    # Optional post-filter (expensive ground-truth check on denoised vs. lineart)
    min_line_ink_frac: float = 0.03
    min_line_cells: int = 6
    cell_line_ink_thresh: float = 0.015
    line_ink_pixel_max: int = 200
    min_pos_change_frac: float = 0.06
    min_mean_abs_diff: float = 10.0
    min_changed_cells: int = 4
    pos_change_delta: float = 30.0
    cell_change_frac: float = 0.04


class MultiPatchHistogramClassifier:
    """Fast patch-only spatial-grid histogram + screentone/fill classifier."""

    def __init__(self, config: PatchFilterConfig | None = None):
        self.cfg = config or PatchFilterConfig()

    def _decide_pre(self, m: Dict[str, float]) -> Tuple[bool, str, Dict[str, float]]:
        cfg = self.cfg
        if m["white_frac"] > cfg.max_white_frac:
            return False, "pre:mostly_white", m
        if m["black_frac"] > cfg.max_black_frac:
            return False, "pre:mostly_black", m
        if m["active_cells"] < cfg.min_active_cells:
            return False, "pre:mostly_blank", m
        if m["mean_entropy"] < cfg.min_mean_entropy:
            return False, "pre:low_entropy", m
        if (
            m["tone_or_fill_frac"] < cfg.min_tone_or_fill_frac
            or m["tone_or_fill_cells"] < cfg.min_tone_or_fill_cells
            or (m["solid_black_frac"] + m["smooth_gray_frac"]) < cfg.min_solid_or_smooth_frac
        ):
            return False, "pre:low_tone_fill", m
        return True, "pre:ok", m

    @torch.inference_mode()
    def pre_metrics_tensor(self, gray_255: torch.Tensor) -> Dict[str, float]:
        """GPU/CPU tensor fast path (<0.5ms on CUDA) on (H, W) float32 tensor in [0, 255]."""
        cfg = self.cfg
        g = cfg.grid
        H, W = gray_255.shape
        sh, sw = H // g, W // g
        if sh == 0 or sw == 0:
            return {
                "white_frac": 1.0,
                "black_frac": 0.0,
                "mean_entropy": 0.0,
                "active_cells": 0,
                "solid_black_frac": 0.0,
                "smooth_gray_frac": 0.0,
                "tone_or_fill_frac": 0.0,
                "tone_or_fill_cells": 0,
            }

        # 1. 4x4 grid 16-bin histogram via vectorized scatter_add on device
        trimmed = gray_255[: g * sh, : g * sw].round().clamp(0.0, 255.0).to(torch.int64)
        bins = (trimmed >> 4).reshape(g, sh, g, sw).permute(0, 2, 1, 3).reshape(g * g, sh * sw)
        h16 = torch.zeros((g * g, 16), dtype=torch.float32, device=gray_255.device)
        h16.scatter_add_(1, bins, torch.ones_like(bins, dtype=torch.float32))
        p = h16 / float(sh * sw)

        log_p = torch.where(p > 0, torch.log2(p.clamp_min(1e-12)), torch.zeros_like(p))
        ent = -(p * log_p).sum(dim=1)
        wf = p[:, 15]
        bf = p[:, 0]
        active = (wf < cfg.cell_max_white) & (bf < cfg.cell_max_black) & (ent >= cfg.cell_min_entropy)

        # 2. 4x4 block solid-black / smooth-gray / halftone tone proxy via pooling
        bh4, bw4 = (H // 4) * 4, (W // 4) * 4
        x = gray_255[:bh4, :bw4][None, None]
        blk_mean = F.avg_pool2d(x, kernel_size=4, stride=4)[0, 0]
        blk_sq = F.avg_pool2d(x * x, kernel_size=4, stride=4)[0, 0]
        blk_std = (blk_sq - blk_mean * blk_mean).clamp_min(0.0).sqrt()
        blk_max = F.max_pool2d(x, kernel_size=4, stride=4)[0, 0]

        solid_black = blk_max < 45.0
        tone_block = (blk_mean < 225.0) & (blk_mean >= 45.0)
        smooth_gray = tone_block & (blk_std <= 20.0)
        comb = solid_black | tone_block

        gh, gw = (comb.shape[0] // g) * g, (comb.shape[1] // g) * g
        comb_cells = comb[:gh, :gw].float().reshape(g, gh // g, g, gw // g).mean(dim=(1, 3))

        return {
            "white_frac": float(wf.mean().item()),
            "black_frac": float(bf.mean().item()),
            "mean_entropy": float(ent.mean().item()),
            "active_cells": int(active.sum().item()),
            "solid_black_frac": float(solid_black.float().mean().item()),
            "smooth_gray_frac": float(smooth_gray.float().mean().item()),
            "tone_or_fill_frac": float(comb.float().mean().item()),
            "tone_or_fill_cells": int((comb_cells >= 0.08).sum().item()),
        }

    def check_pre_tensor(self, gray_255: torch.Tensor) -> Tuple[bool, str, Dict[str, float]]:
        return self._decide_pre(self.pre_metrics_tensor(gray_255))

    def pre_metrics(self, gray_u8: np.ndarray) -> Dict[str, float]:
        t = torch.from_numpy(gray_u8.astype(np.float32))
        return self.pre_metrics_tensor(t)

    def check_pre(self, gray_u8: np.ndarray) -> Tuple[bool, str, Dict[str, float]]:
        return self._decide_pre(self.pre_metrics(gray_u8))

    def post_metrics(self, src_gray_u8: np.ndarray, line_u8: np.ndarray) -> Dict[str, float]:
        cfg = self.cfg
        g = cfg.grid
        H, W = src_gray_u8.shape
        sh, sw = H // g, W // g

        src_f = src_gray_u8.astype(np.float32)
        line_f = line_u8.astype(np.float32)
        diff = np.abs(line_f - src_f)
        pos_diff = np.maximum(line_f - src_f, 0.0)

        pos_mask = (pos_diff > cfg.pos_change_delta)[: g * sh, : g * sw]
        ink_mask = (line_u8 < cfg.line_ink_pixel_max)[: g * sh, : g * sw]

        pos_cells = pos_mask.reshape(g, sh, g, sw).mean(axis=(1, 3))
        ink_cells = ink_mask.reshape(g, sh, g, sw).mean(axis=(1, 3))

        return {
            "mean_abs_diff": float(diff.mean()),
            "pos_change_frac": float(pos_mask.mean()),
            "line_ink_frac": float(ink_mask.mean()),
            "changed_cells": int((pos_cells >= cfg.cell_change_frac).sum()),
            "line_cells": int((ink_cells >= cfg.cell_line_ink_thresh).sum()),
        }

    def check_post(self, src_gray_u8: np.ndarray, line_u8: np.ndarray) -> Tuple[bool, str, Dict[str, float]]:
        m = self.post_metrics(src_gray_u8, line_u8)
        cfg = self.cfg
        if m["line_ink_frac"] < cfg.min_line_ink_frac or m["line_cells"] < cfg.min_line_cells:
            return False, "post:sparse_lines", m
        if (
            m["pos_change_frac"] < cfg.min_pos_change_frac
            or m["mean_abs_diff"] < cfg.min_mean_abs_diff
            or m["changed_cells"] < cfg.min_changed_cells
        ):
            return False, "post:trivial_change", m
        return True, "accept", m
