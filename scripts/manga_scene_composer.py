"""On-the-Fly Continuous Statistical Manifold & Relative-(H, W) Manga Scene Composer.

Loads pure statistical distributions & normalized layout geometry from `output/manga_composition_bank/`:
  - `stats_model.json`:
      * High-K (e.g. K=64) continuous GMM composition manifold fitted on real manga panels across 154 series
      * Global PCA eigenbasis for continuous manifold walking:
          - Local generative perturbation around mode covariance (45%)
          - Geodesic / simplex interpolation across 2-3 modes (35%)
          - Controlled hyperplane extrapolation beyond observed centroids for novel distributions (20%)
      * Empirical scan/web degradation GMM (`degradation_modes`) fitted directly on real manga pages
  - `layout_bank.npz`: real multi-panel page layouts (normalized frames + nested text boxes + true page ARs).

ZERO hardcoded square `cs` assumptions and ZERO fixed raster sprites:
  - Every panel, gutter, border, bubble, organic Bézier character, effect, cutoff, and mask is
    computed in relative normalized `(u, v) in [0, 1]^2` coordinates and rendered fresh at arbitrary
    native resolution `(H, W)` (square OR rectangular: 256x256, 384x256, 512x384, 512x512, 768x512...).
  - Physical-vs-layout scale separation: layout elements scale with `(H, W)` while screentone pitch
    remains in physical pixels.

Effect contract (airtight, zero contradiction):
  - Blank-hole mode (60%, user wants REMOVE): effects/ink are masked strictly OUTSIDE `mask_neg`,
    so `img_in = 255` inside `mask_neg` always maps to pure continuous screentone.
  - Hint-line mode (40%, user wants KEEP): drafted contours AND/OR black ink effects crossing
    `mask_neg` appear in BOTH `img_in` (on white) AND `target`, while `gt_dens` stays clean.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Smooth Anti-Aliased Parametric Drawing Primitives (Relative to Arbitrary H, W)
# ---------------------------------------------------------------------------
def _quad_bezier(p0, p1, p2, n: int = 14) -> list[tuple[int, int]]:
    pts = []
    for i in range(n):
        t = i / max(1, n - 1)
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
        pts.append((int(round(x)), int(round(y))))
    return pts


def _draw_pseudo_manga_glyph(canvas: np.ndarray, cx: int, cy: int, sz: int, rng: random.Random, bold: bool = False) -> None:
    r = max(2, sz // 2)
    lw = max(1, int(round((2.2 if bold else 1.1) * max(0.85, sz / 9.0))))
    for _ in range(rng.randint(2, 4)):
        st = rng.choice(["h", "v", "curve", "hook"])
        if st == "h":
            y = cy + rng.randint(-r, r)
            cv2.line(canvas, (cx - rng.randint(r // 2, r), y), (cx + rng.randint(r // 2, r), y + rng.randint(-1, 1)), 0, lw, lineType=cv2.LINE_AA)
        elif st == "v":
            x = cx + rng.randint(-r, r)
            cv2.line(canvas, (x, cy - rng.randint(r // 2, r)), (x + rng.randint(-1, 1), cy + rng.randint(r // 2, r)), 0, lw, lineType=cv2.LINE_AA)
        elif st == "curve":
            p0 = (cx + rng.randint(-r, r), cy + rng.randint(-r, r))
            p1 = (cx + rng.randint(-r, r), cy + rng.randint(-r, r))
            p2 = (cx + rng.randint(-r, r), cy + rng.randint(-r, r))
            cv2.polylines(canvas, [np.array(_quad_bezier(p0, p1, p2, 6), dtype=np.int32)], False, 0, lw, lineType=cv2.LINE_AA)
        else:
            x0, y0 = cx + rng.randint(-r, r // 2), cy + rng.randint(-r, r // 2)
            pts = np.array([[x0, y0], [x0 + rng.randint(2, r), y0], [x0 + rng.randint(1, r), y0 + rng.randint(2, r)]], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, 0, lw, lineType=cv2.LINE_AA)


def _render_bubble_native(
    h: int,
    w: int,
    box_px: tuple[int, int, int, int],
    rng: random.Random,
    allow_soft_glow: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a fresh anti-aliased manga speech bubble directly at native canvas (h, w)."""
    s_ref = math.sqrt(float(h * w))
    sc_l = max(0.85, s_ref / 256.0)
    x1, y1, x2, y2 = box_px
    min_bw = max(14, int(round(w * 0.06)))
    min_bh = max(16, int(round(h * 0.07)))
    bw, bh = max(min_bw, x2 - x1), max(min_bh, y2 - y1)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    rx, ry = max(7, bw // 2), max(8, bh // 2)

    gray = np.full((h, w), 255, dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)
    kinds = ["oval_tail", "double_merged", "cloud_thought", "spiky_shout", "narration_box", "wavy_nervous", "soft_glow"]
    weights = [0.30, 0.17, 0.11, 0.14, 0.12, 0.08, 0.08 if allow_soft_glow else 0.0]
    kind = rng.choices(kinds, weights=weights)[0]
    lw = max(1, int(round(rng.uniform(1.0, 2.8) * sc_l)))

    if kind == "oval_tail":
        t = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
        exp = rng.uniform(1.75, 2.55)
        xs = cx + rx * np.sign(np.cos(t)) * (np.abs(np.cos(t)) ** (2.0 / exp))
        ys = cy + ry * np.sign(np.sin(t)) * (np.abs(np.sin(t)) ** (2.0 / exp))
        poly = np.stack([xs, ys], axis=1).round().astype(np.int32)
        cv2.fillPoly(alpha, [poly], 255, lineType=cv2.LINE_AA)
        if rng.random() < 0.72:
            tx_dir = -1 if cx > w // 2 else 1
            ty_dir = 1 if cy < h // 2 else -1
            p_a = (cx + tx_dir * int(rx * 0.25), cy + ty_dir * int(ry * 0.65))
            p_b = (cx + tx_dir * int(rx * 0.60), cy + ty_dir * int(ry * 0.48))
            t_ext_x = int(round(rx + s_ref * rng.uniform(0.04, 0.11)))
            t_ext_y = int(round(ry + s_ref * rng.uniform(0.03, 0.09)))
            tip = (max(2, min(w - 3, cx + tx_dir * t_ext_x)), max(2, min(h - 3, cy + ty_dir * t_ext_y)))
            jit = max(3, int(round(s_ref * 0.02)))
            m1 = ((p_a[0] + tip[0]) // 2 + rng.randint(-jit, jit), (p_a[1] + tip[1]) // 2 + rng.randint(-jit, jit))
            m2 = ((p_b[0] + tip[0]) // 2 + rng.randint(-jit, jit), (p_b[1] + tip[1]) // 2 + rng.randint(-jit, jit))
            tail = np.array(_quad_bezier(p_a, m1, tip, 8) + _quad_bezier(tip, m2, p_b, 8), dtype=np.int32)
            cv2.fillPoly(alpha, [tail], 255, lineType=cv2.LINE_AA)
        cnts, _ = cv2.findContours((alpha > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(gray, cnts, -1, 0, lw, lineType=cv2.LINE_AA)
        cv2.drawContours(alpha, cnts, -1, 255, lw, lineType=cv2.LINE_AA)
    elif kind == "double_merged":
        n_lobes = rng.choice([2, 2, 3])
        for li in range(n_lobes):
            off_f = (li - (n_lobes - 1) * 0.5)
            ox = int(rx * off_f * rng.uniform(0.55, 0.90))
            oy = int(ry * off_f * rng.uniform(0.45, 0.80)) * rng.choice([-1, 1])
            cv2.ellipse(
                alpha, (cx + ox, cy + oy),
                (max(7, int(rx * rng.uniform(0.62, 0.86))), max(7, int(ry * rng.uniform(0.62, 0.86)))),
                rng.randint(-12, 12), 0, 360, 255, -1, lineType=cv2.LINE_AA,
            )
        cnts, _ = cv2.findContours((alpha > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(gray, cnts, -1, 0, lw, lineType=cv2.LINE_AA)
        cv2.drawContours(alpha, cnts, -1, 255, lw, lineType=cv2.LINE_AA)
    elif kind == "cloud_thought":
        cv2.ellipse(alpha, (cx, cy), (max(6, int(rx * 0.78)), max(6, int(ry * 0.78))), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
        n_l = rng.randint(9, 15)
        for k in range(n_l):
            a = 2.0 * math.pi * k / n_l + rng.uniform(-0.14, 0.14)
            lx, ly = int(cx + math.cos(a) * rx * 0.75), int(cy + math.sin(a) * ry * 0.75)
            cv2.circle(alpha, (lx, ly), max(4, int(min(rx, ry) * rng.uniform(0.28, 0.45))), 255, -1, lineType=cv2.LINE_AA)
        cnts, _ = cv2.findContours((alpha > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(gray, cnts, -1, 0, max(1, int(round(1.8 * sc_l))), lineType=cv2.LINE_AA)
        cv2.drawContours(alpha, cnts, -1, 255, max(1, int(round(1.8 * sc_l))), lineType=cv2.LINE_AA)
        dx = -1 if cx > w // 2 else 1
        for r_rel, off in ((0.019, 1.05), (0.012, 1.25)):
            rr = max(2, int(round(s_ref * r_rel)))
            tx = max(rr, min(w - rr - 1, cx + dx * int(rx * off * 0.55)))
            ty = max(rr, min(h - rr - 1, cy + int(ry * off)))
            cv2.circle(alpha, (tx, ty), rr, 255, -1, lineType=cv2.LINE_AA)
            cv2.circle(gray, (tx, ty), rr, 0, max(1, int(round(sc_l))), lineType=cv2.LINE_AA)
    elif kind == "spiky_shout":
        n_sp = rng.randint(14, 24)
        pts = []
        for k in range(n_sp * 2):
            a = math.pi * k / n_sp + rng.uniform(-0.07, 0.07)
            sr = rng.uniform(0.98, 1.28) if k % 2 == 0 else rng.uniform(0.60, 0.80)
            pts.append([int(cx + math.cos(a) * rx * sr), int(cy + math.sin(a) * ry * sr)])
        poly = np.array(pts, dtype=np.int32)
        cv2.fillPoly(alpha, [poly], 255, lineType=cv2.LINE_AA)
        cv2.polylines(gray, [poly], True, 0, lw, lineType=cv2.LINE_AA)
        cv2.polylines(alpha, [poly], True, 255, lw, lineType=cv2.LINE_AA)
    elif kind == "narration_box":
        if rng.random() < 0.45:
            sh = max(2, int(round(s_ref * rng.uniform(0.012, 0.022))))
            cv2.rectangle(alpha, (x1 + sh, y1 + sh), (min(w - 1, x2 + sh), min(h - 1, y2 + sh)), 255, -1)
            cv2.rectangle(gray, (x1 + sh, y1 + sh), (min(w - 1, x2 + sh), min(h - 1, y2 + sh)), 0, -1)
        cv2.rectangle(alpha, (x1, y1), (x2, y2), 255, -1)
        cv2.rectangle(gray, (x1, y1), (x2, y2), 255, -1)
        cv2.rectangle(gray, (x1, y1), (x2, y2), 0, lw)
        pad_in = max(2, int(round(3.0 * sc_l)))
        if rng.random() < 0.40 and bw > pad_in * 6 and bh > pad_in * 6:
            cv2.rectangle(gray, (x1 + pad_in, y1 + pad_in), (x2 - pad_in, y2 - pad_in), 0, max(1, lw // 2))
    elif kind == "wavy_nervous":
        t = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
        nw = rng.randint(10, 18)
        wob = 1.0 + 0.08 * np.sin(nw * t + rng.uniform(0, 6.28)) + 0.04 * np.cos((nw + 5) * t)
        poly = np.stack([cx + rx * wob * np.cos(t), cy + ry * wob * np.sin(t)], axis=1).round().astype(np.int32)
        cv2.fillPoly(alpha, [poly], 255, lineType=cv2.LINE_AA)
        cv2.polylines(gray, [poly], True, 0, max(1, int(round(1.5 * sc_l))), lineType=cv2.LINE_AA)
        cv2.polylines(alpha, [poly], True, 255, max(1, int(round(1.8 * sc_l))), lineType=cv2.LINE_AA)
    else:
        cv2.ellipse(alpha, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
        alpha = cv2.GaussianBlur(alpha, (0, 0), max(2.0, s_ref * rng.uniform(0.015, 0.036)))

    ek = max(5, int(round(7 * sc_l)) | 1)
    inner = cv2.erode((alpha > 180).astype(np.uint8), np.ones((ek, ek), np.uint8))
    ys, xs = np.where(inner > 0)
    if len(ys) > max(40, int(h * w * 0.0006)):
        ix0, ix1, iy0, iy1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        g_sz = max(5, min(int(round(12 * sc_l)), max(5, min(ix1 - ix0, iy1 - iy0) // 3)))
        col_step = g_sz + max(2, int(round(rng.uniform(2.0, 4.0) * sc_l)))
        n_cols = max(1, min(6, (ix1 - ix0) // max(1, col_step)))
        bold = (kind in ("spiky_shout", "soft_glow")) or (rng.random() < 0.25)
        sx = (ix0 + ix1) // 2 + ((n_cols - 1) * col_step) // 2
        for ci in range(n_cols):
            tx = sx - ci * col_step
            yc = iy0 + g_sz // 2 + rng.randint(0, max(1, int(round(4 * sc_l))))
            ye = iy1 - g_sz // 2
            while yc < ye:
                if 0 <= tx < w and 0 <= yc < h and inner[yc, tx] > 0:
                    _draw_pseudo_manga_glyph(gray, tx, yc, g_sz, rng, bold=bold)
                yc += g_sz + max(1, int(round(rng.uniform(1.0, 3.0) * sc_l)))
        if kind == "soft_glow":
            alpha[gray < 120] = 255
    return gray.astype(np.float32), alpha.astype(np.float32) / 255.0


def _render_character_native(
    h: int,
    w: int,
    anchor_px: tuple[int, int],
    scale_px: int,
    panel_bbox: tuple[int, int, int, int],
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a fresh anti-aliased Bézier manga foreground silhouette directly at native (h, w)."""
    fg = np.zeros((h, w), dtype=np.uint8)
    fz = np.zeros((h, w), dtype=np.uint8)
    fw = np.zeros((h, w), dtype=np.uint8)
    ink = np.full((h, w), 255, dtype=np.uint8)

    s_ref = math.sqrt(float(h * w))
    sc_l = max(0.85, s_ref / 256.0)
    px0, py0, px1, py1 = panel_bbox
    pw_p, ph_p = max(24, px1 - px0), max(24, py1 - py0)
    ax, ay = anchor_px
    sz = max(int(round(s_ref * 0.20)), scale_px)
    kind = rng.choices(
        ["anime_closeup", "flowing_profile", "crowd_heads", "hand_arm", "draped_garment", "arch_foliage"],
        weights=[0.28, 0.18, 0.14, 0.14, 0.14, 0.12],
    )[0]

    if kind == "anime_closeup":
        pad_c = max(12, int(round(pw_p * 0.08)))
        cx = max(px0 + pad_c, min(px1 - pad_c, ax))
        rh = int(sz * rng.uniform(0.24, 0.34))
        rw = int(rh * rng.uniform(0.84, 1.08))
        cy = min(py1 - int(rh * 0.45), max(py0 + rh + max(8, int(round(12 * sc_l))), py1 - int(sz * rng.uniform(0.22, 0.42))))
        sh_pts = np.array([
            [cx - int(rw * 1.9), py1 + int(round(10 * sc_l))],
            [cx - int(rw * 1.35), cy + int(rh * 0.82)],
            [cx - int(rw * 0.42), cy + int(rh * 0.62)],
            [cx + int(rw * 0.42), cy + int(rh * 0.62)],
            [cx + int(rw * 1.35), cy + int(rh * 0.82)],
            [cx + int(rw * 1.9), py1 + int(round(10 * sc_l))],
        ], dtype=np.int32)
        cv2.fillPoly(fg, [sh_pts], 255, lineType=cv2.LINE_AA)
        cv2.fillPoly(fz, [sh_pts], 255, lineType=cv2.LINE_AA)
        cv2.ellipse(fg, (cx, cy - int(rh * 0.10)), (max(4, int(rw * 1.05)), max(4, int(rh * 0.96))), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
        for _ in range(rng.randint(8, 16)):
            a = rng.uniform(-math.pi * 1.10, 0.10)
            br = rw * rng.uniform(0.62, 0.92)
            tr = rw * rng.uniform(1.16, 1.78)
            wa = rng.uniform(0.09, 0.23)
            cs_a = rng.uniform(-0.30, 0.30)
            hy = cy - rh * 0.10
            pl = (cx + math.cos(a - wa) * br, hy + math.sin(a - wa) * br)
            pr = (cx + math.cos(a + wa) * br, hy + math.sin(a + wa) * br)
            tip = (cx + math.cos(a + cs_a) * tr, hy + math.sin(a + cs_a) * tr)
            c1 = (cx + math.cos(a - wa * 0.3 + cs_a * 0.5) * (br + tr) * 0.52, hy + math.sin(a - wa * 0.3 + cs_a * 0.5) * (br + tr) * 0.52)
            c2 = (cx + math.cos(a + wa * 0.3 + cs_a * 0.5) * (br + tr) * 0.52, hy + math.sin(a + wa * 0.3 + cs_a * 0.5) * (br + tr) * 0.52)
            lock = np.array(_quad_bezier(pl, c1, tip, 9) + _quad_bezier(tip, c2, pr, 9), dtype=np.int32)
            cv2.fillPoly(fg, [lock], 255, lineType=cv2.LINE_AA)
        face = np.array([
            [cx - int(rw * 0.72), cy - int(rh * 0.10)],
            [cx - int(rw * 0.68), cy + int(rh * 0.46)],
            [cx, cy + int(rh * 0.86)],
            [cx + int(rw * 0.68), cy + int(rh * 0.46)],
            [cx + int(rw * 0.72), cy - int(rh * 0.10)],
        ], dtype=np.int32)
        cv2.fillPoly(fw, [face], 255, lineType=cv2.LINE_AA)
        for _ in range(rng.randint(3, 7)):
            bx = cx + rng.randint(-max(2, int(rw * 0.58)), max(2, int(rw * 0.58)))
            bbw = max(3, int(rw * rng.uniform(0.12, 0.24)))
            bl = int(rh * rng.uniform(0.24, 0.56))
            jit = max(2, int(round(5 * sc_l)))
            bang = np.array([[bx - bbw, cy - int(rh * 0.22)], [bx + rng.randint(-jit, jit), cy - int(rh * 0.10) + bl], [bx + bbw, cy - int(rh * 0.22)]], dtype=np.int32)
            cv2.fillPoly(fw, [bang], 0, lineType=cv2.LINE_AA)
        fw = np.minimum(fw, fg)
        ey = cy + int(rh * 0.28)
        ex_o = max(6, int(rw * 0.30))
        er_x = max(3, int(rw * 0.15))
        ew = max(1, int(round(1.8 * sc_l)))
        for sgn in (-1, 1):
            ex = cx + sgn * ex_o
            cv2.line(ink, (ex - er_x - 2, ey - er_x - 2), (ex + er_x + 2, ey - er_x), 0, ew, lineType=cv2.LINE_AA)
            cv2.ellipse(ink, (ex, ey), (er_x, max(2, int(er_x * 0.65))), 0, 0, 360, 0, max(1, ew // 2), lineType=cv2.LINE_AA)
            cv2.circle(ink, (ex, ey), max(1, er_x // 2), 0, -1, lineType=cv2.LINE_AA)
        cv2.line(ink, (cx - max(4, rw // 5), cy + int(rh * 0.62)), (cx + max(4, rw // 5), cy + int(rh * 0.60)), 0, max(1, ew // 2), lineType=cv2.LINE_AA)
    elif kind == "flowing_profile":
        side = rng.choice(["left", "right"])
        xb = px0 if side == "left" else px1
        sgn = 1 if side == "left" else -1
        yt = max(py0 + int(round(8 * sc_l)), ay - sz // 2)
        reach = int(sz * rng.uniform(0.32, 0.56))
        p0, p1, p2 = (xb, yt), (xb + sgn * int(reach * 1.15), (yt + py1) // 2), (xb + sgn * int(reach * 0.72), py1 + int(round(8 * sc_l)))
        pts = [(xb, py1 + int(round(8 * sc_l)))] + _quad_bezier(p0, p1, p2, 18)
        cv2.fillPoly(fg, [np.array(pts, dtype=np.int32)], 255, lineType=cv2.LINE_AA)
        for _ in range(rng.randint(5, 9)):
            py = rng.randint(yt, max(yt + 4, py1 - max(8, int(round(12 * sc_l)))))
            px = xb + sgn * int(reach * rng.uniform(0.45, 0.88))
            tip = (px + sgn * int(round(s_ref * rng.uniform(0.05, 0.14))), py + int(round(s_ref * rng.uniform(-0.10, 0.11))))
            j = max(4, int(round(s_ref * 0.05)))
            c1 = ((px + tip[0]) // 2, py + rng.randint(-j, j))
            hw = max(3, int(round(6 * sc_l)))
            strand = np.array(_quad_bezier((px, py - hw), c1, tip, 8) + _quad_bezier(tip, (c1[0], c1[1] + hw), (px, py + hw), 8), dtype=np.int32)
            cv2.fillPoly(fg, [strand], 255, lineType=cv2.LINE_AA)
        fz[:] = fg
        for _ in range(rng.randint(4, 8)):
            ys_l = rng.randint(yt, max(yt + 4, py1 - 8))
            j = max(6, int(round(s_ref * 0.08)))
            cv2.polylines(ink, [np.array(_quad_bezier((xb, ys_l), (xb + sgn * reach // 2, ys_l + rng.randint(-j, j)), (xb + sgn * reach, ys_l + rng.randint(-j, j)), 10), dtype=np.int32)], False, 0, max(1, int(round(sc_l))), lineType=cv2.LINE_AA)
    elif kind == "crowd_heads":
        n_h = rng.randint(2, 3)
        for hi in range(n_h):
            hcx = px0 + int(pw_p * (hi + 0.5) / n_h) + rng.randint(-max(4, pw_p // 16), max(4, pw_p // 16))
            hr = max(8, int(sz * rng.uniform(0.12, 0.21)))
            hcy = py1 - int(hr * rng.uniform(1.1, 2.2))
            cv2.ellipse(fg, (hcx, hcy), (hr, int(hr * 1.15)), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
            cv2.ellipse(fg, (hcx, py1 + int(round(6 * sc_l))), (int(hr * 1.7), int(hr * 1.4)), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
            if rng.random() < 0.65:
                cv2.ellipse(fw, (hcx, hcy + int(hr * 0.14)), (int(hr * 0.66), int(hr * 0.72)), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
        fz[:] = fg
        fw = np.minimum(fw, fg)
    elif kind == "hand_arm":
        side = rng.choice(["bl", "br", "l", "r"])
        p0 = (px0, py1) if side == "bl" else ((px1, py1) if side == "br" else ((px0, (py0 + py1) // 2) if side == "l" else (px1, (py0 + py1) // 2)))
        pad = max(10, int(round(s_ref * 0.06)))
        p2 = (max(px0 + pad, min(px1 - pad, ax)), max(py0 + pad, min(py1 - pad, ay)))
        j = max(8, int(round(s_ref * 0.10)))
        p1 = ((p0[0] + p2[0]) // 2 + rng.randint(-j, j), (p0[1] + p2[1]) // 2 + rng.randint(-j, j))
        spine = _quad_bezier(p0, p1, p2, 14)
        wa = max(12, int(sz * rng.uniform(0.12, 0.22)))
        for jj in range(len(spine) - 1):
            cv2.line(fg, spine[jj], spine[jj + 1], 255, wa, lineType=cv2.LINE_AA)
        cv2.circle(fg, p2, int(wa * 0.65), 255, -1, lineType=cv2.LINE_AA)
        ang0 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
        for fi in range(-1, 3):
            fa = ang0 + fi * 0.25
            ft = (int(p2[0] + math.cos(fa) * wa * 0.95), int(p2[1] + math.sin(fa) * wa * 0.95))
            cv2.line(fg, p2, ft, 255, max(4, wa // 4), lineType=cv2.LINE_AA)
        fz[:] = fg
    elif kind == "draped_garment":
        n_c = rng.randint(5, 8)
        angs = sorted([rng.uniform(0.0, 2.0 * math.pi) for _ in range(n_c)])
        ctrl = [(int(ax + math.cos(a) * sz * rng.uniform(0.18, 0.42)), int(ay + math.sin(a) * sz * rng.uniform(0.18, 0.42))) for a in angs]
        spts = []
        for k in range(n_c):
            p_p, p_c, p_n = ctrl[(k - 1) % n_c], ctrl[k], ctrl[(k + 1) % n_c]
            spts.extend(_quad_bezier(((p_p[0] + p_c[0]) / 2, (p_p[1] + p_c[1]) / 2), p_c, ((p_c[0] + p_n[0]) / 2, (p_c[1] + p_n[1]) / 2), 8))
        cv2.fillPoly(fg, [np.array(spts, dtype=np.int32)], 255, lineType=cv2.LINE_AA)
        fz[:] = fg
        for _ in range(rng.randint(3, 7)):
            pts_f = _quad_bezier(
                (ax + rng.randint(-sz // 3, sz // 3), ay + rng.randint(-sz // 3, sz // 3)),
                (ax + rng.randint(-sz // 3, sz // 3), ay + rng.randint(-sz // 3, sz // 3)),
                (ax + rng.randint(-sz // 3, sz // 3), ay + rng.randint(-sz // 3, sz // 3)),
                10,
            )
            cv2.polylines(ink, [np.array(pts_f, dtype=np.int32)], False, 0, max(1, int(round(sc_l))), lineType=cv2.LINE_AA)
    else:
        if rng.random() < 0.55:
            xc = px0
            bw_min = max(18, int(round(pw_p * 0.10)))
            bw_max = max(bw_min + 6, int(round(pw_p * 0.34)))
            bh_min = max(20, int(round(ph_p * 0.12)))
            bh_max = max(bh_min + 6, int(round(ph_p * 0.48)))
            ws_y = max(9, int(round(13 * sc_l)))
            ws_x = max(8, int(round(11 * sc_l)))
            while xc < px1:
                bw_b = rng.randint(bw_min, bw_max)
                bh_b = rng.randint(bh_min, bh_max)
                xe = min(px1, xc + bw_b)
                cv2.rectangle(fg, (xc, py1 - bh_b), (xe, py1 + 4), 255, -1)
                cv2.rectangle(ink, (xc, py1 - bh_b), (xe, py1 + 4), 0, max(1, int(round(1.8 * sc_l))))
                for wy in range(py1 - bh_b + ws_y // 2, py1 - ws_y // 2, ws_y):
                    for wx in range(xc + ws_x // 2, xe - ws_x // 2, ws_x):
                        cv2.rectangle(ink, (wx, wy), (wx + max(3, ws_x // 2), wy + max(4, ws_y // 2)), 0, max(1, int(round(sc_l * 0.8))))
                xc = xe + rng.randint(-max(2, int(round(3 * sc_l))), max(4, int(round(8 * sc_l))))
            fz[:] = fg
        else:
            by0 = py1 - int(ph_p * rng.uniform(0.16, 0.36))
            r_lo = max(7, int(round(s_ref * 0.04)))
            r_hi = max(r_lo + 4, int(round(s_ref * 0.11)))
            for _ in range(rng.randint(10, 18)):
                cv2.circle(fg, (rng.randint(px0, px1), rng.randint(by0, py1)), rng.randint(r_lo, r_hi), 255, -1, lineType=cv2.LINE_AA)
            fz[:] = fg

    cnts, _ = cv2.findContours((fg > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ink, cnts, -1, 0, max(1, int(round(rng.uniform(1.8, 3.0) * sc_l))), lineType=cv2.LINE_AA)
    return fg.astype(np.float32) / 255.0, fz.astype(np.float32) / 255.0, fw.astype(np.float32) / 255.0, ink.astype(np.float32)


def _render_effect_native(h: int, w: int, rng: random.Random, prefer_ink: bool = False) -> tuple[float, np.ndarray, bool]:
    """Synthesize a fresh anti-aliased manga effect at arbitrary native resolution (h, w)."""
    s_ref = math.sqrt(float(h * w))
    sc_l = max(0.85, s_ref / 256.0)
    diag = math.hypot(h, w)
    alpha = np.zeros((h, w), dtype=np.uint8)
    kinds = ["tapered_shuchusen", "tapered_motion", "cross_hatch", "dark_vignette", "white_flare", "tone_fade_cloud"]
    wts = [0.30, 0.25, 0.22, 0.15, 0.04, 0.04] if prefer_ink else [0.24, 0.20, 0.16, 0.12, 0.16, 0.12]
    kind = rng.choices(kinds, weights=wts)[0]

    if kind == "tapered_shuchusen":
        is_ink = rng.random() < 0.78
        val = 0.0 if is_ink else 255.0
        fx, fy = w * rng.uniform(0.15, 0.85), h * rng.uniform(0.15, 0.85)
        r_out = diag * 1.15
        for _ in range(rng.randint(32, 76)):
            a = rng.uniform(0.0, 2.0 * math.pi)
            r_in = s_ref * rng.uniform(0.22, 0.58)
            hw = rng.uniform(0.005, 0.024)
            poly = np.array([
                [int(fx + math.cos(a) * r_in), int(fy + math.sin(a) * r_in)],
                [int(fx + math.cos(a - hw) * r_out), int(fy + math.sin(a - hw) * r_out)],
                [int(fx + math.cos(a + hw) * r_out), int(fy + math.sin(a + hw) * r_out)],
            ], dtype=np.int32)
            cv2.fillPoly(alpha, [poly], 255, lineType=cv2.LINE_AA)
        return val, alpha.astype(np.float32) / 255.0, is_ink
    elif kind == "tapered_motion":
        is_ink = rng.random() < 0.72
        val = 0.0 if is_ink else 255.0
        ang = rng.uniform(0.0, math.pi)
        ca, sa = math.cos(ang), math.sin(ang)
        px, py = -sa, ca
        for _ in range(rng.randint(20, 52)):
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            L = s_ref * rng.uniform(0.25, 0.88)
            wm = rng.uniform(0.7, 2.4) * sc_l
            poly = np.array([
                [int(cx - ca * L * 0.5), int(cy - sa * L * 0.5)],
                [int(cx + px * wm), int(cy + py * wm)],
                [int(cx + ca * L * 0.5), int(cy + sa * L * 0.5)],
                [int(cx - px * wm), int(cy - py * wm)],
            ], dtype=np.int32)
            cv2.fillPoly(alpha, [poly], 255, lineType=cv2.LINE_AA)
        return val, alpha.astype(np.float32) / 255.0, is_ink
    elif kind == "cross_hatch":
        cx, cy = rng.randint(w // 5, 4 * w // 5), rng.randint(h // 5, 4 * h // 5)
        rx, ry = rng.randint(w // 5, w // 2), rng.randint(h // 5, h // 2)
        pm = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(pm, (cx, cy), (rx, ry), rng.randint(0, 180), 0, 360, 255, -1)
        span = int(diag)
        for _ in range(rng.randint(1, 2)):
            ang = rng.uniform(0.0, math.pi)
            step = max(3, int(round(rng.uniform(4.0, 8.0) * sc_l)))
            ca, sa = math.cos(ang), math.sin(ang)
            for off in range(-span, span * 2, step):
                cv2.line(alpha, (int(off * (-sa) - ca * span), int(off * ca - sa * span)), (int(off * (-sa) + ca * span), int(off * ca + sa * span)), 255, max(1, int(round(sc_l))), lineType=cv2.LINE_AA)
        alpha &= pm
        return 0.0, alpha.astype(np.float32) / 255.0, True
    elif kind == "dark_vignette":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
        band = min(h, w) * rng.uniform(0.07, 0.22)
        af = np.clip(1.0 - d / max(1.0, band), 0.0, 1.0) ** 1.7 * rng.uniform(0.55, 0.90)
        for _ in range(rng.randint(18, 40)):
            x0 = rng.randint(0, w - 1)
            cv2.line(alpha, (x0, 0), (x0 + rng.randint(-int(5 * sc_l), int(5 * sc_l)), rng.randint(h // 10, h // 3)), 255, max(1, int(round(rng.uniform(1.0, 2.0) * sc_l))), lineType=cv2.LINE_AA)
        af = np.maximum(af, alpha.astype(np.float32) / 255.0)
        return 0.0, af, True
    elif kind == "tone_fade_cloud":
        cm = np.zeros((h, w), dtype=np.uint8)
        cy0 = rng.randint(int(h * 0.15), int(h * 0.85))
        r_lo = max(10, int(round(s_ref * 0.06)))
        r_hi = max(r_lo + 4, int(round(s_ref * 0.18)))
        for _ in range(rng.randint(5, 12)):
            cv2.circle(cm, (rng.randint(0, w - 1), max(0, min(h - 1, cy0 + rng.randint(-h // 5, h // 5)))), rng.randint(r_lo, r_hi), 255, -1)
        af = cv2.GaussianBlur(cm.astype(np.float32) / 255.0, (0, 0), max(2.0, s_ref * rng.uniform(0.02, 0.045)))
        return 255.0, af, False
    else:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sub = rng.choice(["sun_flare", "light_beam", "sparkles"])
        if sub == "sun_flare":
            cx, cy = rng.uniform(w * 0.1, w * 0.9), rng.uniform(h * 0.1, h * 0.9)
            rad = s_ref * rng.uniform(0.14, 0.32)
            af = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad))) * rng.uniform(0.55, 0.92)
            for _ in range(rng.randint(4, 8)):
                a = rng.uniform(0.0, math.pi)
                L = rad * rng.uniform(1.2, 2.0)
                cv2.line(alpha, (int(cx - math.cos(a) * L), int(cy - math.sin(a) * L)), (int(cx + math.cos(a) * L), int(cy + math.sin(a) * L)), 240, max(1, int(round(rng.uniform(1.8, 3.0) * sc_l))), lineType=cv2.LINE_AA)
            af = np.maximum(af, alpha.astype(np.float32) / 255.0)
        elif sub == "light_beam":
            ang = rng.uniform(-0.8, 0.8)
            c0 = rng.uniform(w * 0.2, w * 0.8)
            dist = np.abs((xx - c0) * math.cos(ang) + (yy - h * 0.5) * math.sin(ang))
            af = np.exp(-((dist / max(4.0, s_ref * rng.uniform(0.08, 0.20))) ** 2)) * rng.uniform(0.50, 0.88)
        else:
            pad = max(8, int(round(s_ref * 0.04)))
            sr_lo, sr_hi = max(4, int(round(s_ref * 0.02))), max(8, int(round(s_ref * 0.065)))
            for _ in range(rng.randint(6, 16)):
                sx, sy = rng.randint(pad, max(pad, w - pad - 1)), rng.randint(pad, max(pad, h - pad - 1))
                sr = rng.randint(sr_lo, sr_hi)
                if rng.random() < 0.55:
                    pts = np.array([[sx, sy - sr], [sx + sr // 4, sy - sr // 4], [sx + sr, sy], [sx + sr // 4, sy + sr // 4], [sx, sy + sr], [sx - sr // 4, sy + sr // 4], [sx - sr, sy], [sx - sr // 4, sy - sr // 4]], dtype=np.int32)
                    cv2.fillPoly(alpha, [pts], 255, lineType=cv2.LINE_AA)
                else:
                    cv2.circle(alpha, (sx, sy), max(2, sr // 2), rng.randint(150, 255), -1, lineType=cv2.LINE_AA)
            af = cv2.GaussianBlur(alpha.astype(np.float32) / 255.0, (3, 3), 0.6)
        return 255.0, af, False


# ---------------------------------------------------------------------------
# Dynamic Real-Manga Panel Layout Synthesizer (Relative H, W)
# ---------------------------------------------------------------------------
def _poly_mask(h: int, w: int, poly: np.ndarray) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [poly.astype(np.int32)], 1)
    return m


def _draw_panel_border(target: np.ndarray, gt_dens: np.ndarray, mask: np.ndarray, bw: int, rng: random.Random, open_sides: int = 0) -> np.ndarray:
    """Draw crisp black panel border (optionally leaving 1-2 sides open/bleed as measured in real manga)."""
    h, w = target.shape[:2]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bm = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(bm, cnts, -1, 1, bw)
    if open_sides > 0:
        for side in rng.sample(["top", "bottom", "left", "right"], min(open_sides, 4)):
            if side == "top": bm[: bw + 2, :] = 0
            elif side == "bottom": bm[h - bw - 2 :, :] = 0
            elif side == "left": bm[:, : bw + 2] = 0
            else: bm[:, w - bw - 2 :] = 0
    target[bm > 0] = 0.0
    gt_dens[bm > 0] = 0.0
    return bm


def _make_slanted_multipanel_masks(h: int, w: int, rng: random.Random) -> tuple[np.ndarray, list[np.ndarray], float]:
    """Generate dynamic slanted/trapezoidal/diagonal/inset manga panel polygons at arbitrary (h, w)!"""
    s_ref = math.sqrt(float(h * w))
    gutter_col = 0.0 if rng.random() < 0.08 else 255.0
    gut = max(4, int(round(s_ref * rng.uniform(0.020, 0.085))))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    topo = rng.choices(
        ["slanted_split_2", "slanted_grid_3", "inset_over_bleed", "diagonal_action_wedge", "staggered_t_split"],
        weights=[0.24, 0.24, 0.22, 0.16, 0.14],
    )[0]

    if topo == "slanted_split_2":
        base_ang = rng.choice([0.0, math.pi / 2.0])
        ang = base_ang + math.radians(rng.uniform(6.0, 26.0) * rng.choice([-1, 1]))
        off = rng.uniform(-s_ref * 0.14, s_ref * 0.18)
        proj = (xx - w * 0.5) * math.cos(ang) + (yy - h * 0.5) * math.sin(ang) - off
        p1 = (proj < -gut * 0.5).astype(np.uint8)
        p2 = (proj > gut * 0.5).astype(np.uint8)
        if rng.random() < 0.5:
            p1, p2 = p2, p1
        return p1, [p2], gutter_col

    elif topo == "slanted_grid_3":
        a1 = rng.choice([0.0, math.pi / 2.0]) + math.radians(rng.uniform(5.0, 22.0) * rng.choice([-1, 1]))
        o1 = rng.uniform(-s_ref * 0.10, s_ref * 0.14)
        proj1 = (xx - w * 0.5) * math.cos(a1) + (yy - h * 0.5) * math.sin(a1) - o1
        a2 = a1 + math.pi / 2.0 + math.radians(rng.uniform(-16.0, 16.0))
        o2 = rng.uniform(-s_ref * 0.12, s_ref * 0.12)
        proj2 = (xx - w * 0.5) * math.cos(a2) + (yy - h * 0.5) * math.sin(a2) - o2
        p_big = (proj1 < -gut * 0.5).astype(np.uint8)
        p_s1 = ((proj1 > gut * 0.5) & (proj2 < -gut * 0.5)).astype(np.uint8)
        p_s2 = ((proj1 > gut * 0.5) & (proj2 > gut * 0.5)).astype(np.uint8)
        if rng.random() < 0.25 and int(p_s1.sum()) > int(h * w * 0.24):
            return p_s1, [p_big, p_s2], gutter_col
        return p_big, [p_s1, p_s2], gutter_col

    elif topo == "inset_over_bleed":
        p_bg = np.ones((h, w), dtype=np.uint8)
        insets = []
        pad = max(4, int(round(s_ref * 0.025)))
        for _ in range(rng.randint(1, 2)):
            iw = rng.randint(int(w * 0.24), int(w * 0.44))
            ih = rng.randint(int(h * 0.24), int(h * 0.48))
            ix = rng.randint(pad, max(pad + 2, w - iw - pad))
            iy = rng.randint(pad, max(pad + 2, h - ih - pad))
            tilt = rng.randint(-int(w * 0.05), int(w * 0.05)) if rng.random() < 0.45 else 0
            poly = np.array([[ix + max(0, tilt), iy], [ix + iw, iy], [ix + iw + min(0, tilt), iy + ih], [ix, iy + ih]], dtype=np.int32)
            ins_m = _poly_mask(h, w, poly)
            halo = cv2.dilate(ins_m, np.ones((gut, gut), np.uint8))
            p_bg &= (1 - halo)
            insets.append(ins_m)
        return p_bg, insets, gutter_col

    elif topo == "diagonal_action_wedge":
        ang = math.radians(rng.uniform(18.0, 36.0) * rng.choice([-1, 1])) + rng.choice([0.0, math.pi / 2.0])
        proj = (xx - w * 0.5) * math.cos(ang) + (yy - h * 0.5) * math.sin(ang)
        c1 = rng.uniform(-s_ref * 0.30, -s_ref * 0.12)
        c2 = rng.uniform(s_ref * 0.12, s_ref * 0.30)
        p_mid = ((proj > c1 + gut * 0.5) & (proj < c2 - gut * 0.5)).astype(np.uint8)
        p_l = (proj < c1 - gut * 0.5).astype(np.uint8)
        p_r = (proj > c2 + gut * 0.5).astype(np.uint8)
        cands = [(int(m.sum()), idx, m) for idx, m in enumerate([p_mid, p_l, p_r])]
        cands.sort(reverse=True)
        prim = cands[0][2]
        others = [c[2] for c in cands[1:] if c[0] > int(h * w * 0.012)]
        return prim, others, gutter_col

    else:
        ml = rng.randint(int(w * 0.03), int(w * 0.10)) if rng.random() < 0.7 else 0
        mt = rng.randint(int(h * 0.03), int(h * 0.10)) if rng.random() < 0.7 else 0
        mr = rng.randint(int(w * 0.03), int(w * 0.10)) if rng.random() < 0.7 else 0
        mb = rng.randint(int(h * 0.03), int(h * 0.10)) if rng.random() < 0.5 else 0
        outer_in = np.zeros((h, w), dtype=np.uint8)
        outer_in[mt : max(mt + 16, h - mb), ml : max(ml + 16, w - mr)] = 1
        cy = rng.randint(int(h * 0.38), int(h * 0.62))
        tilt = math.radians(rng.uniform(-12.0, 12.0))
        split_y = (yy - cy) * math.cos(tilt) + (xx - w * 0.5) * math.sin(tilt)
        p_top = (outer_in & (split_y < -gut * 0.5)).astype(np.uint8)
        cx = rng.randint(int(w * 0.35), int(w * 0.65))
        p_bl = (outer_in & (split_y > gut * 0.5) & (xx < cx - gut * 0.5)).astype(np.uint8)
        p_br = (outer_in & (split_y > gut * 0.5) & (xx > cx + gut * 0.5)).astype(np.uint8)
        return p_top, [p_bl, p_br], gutter_col


# ---------------------------------------------------------------------------
# Main Continuous-Manifold Relative-(H, W) Scene Composer
# ---------------------------------------------------------------------------
class StatisticalMangaSceneComposer:
    """100% on-the-fly continuous statistical manifold + relative-(H, W) manga scene composer."""

    def __init__(self, bank_dir: str | Path):
        self.bank_dir = Path(bank_dir)
        stats_p = self.bank_dir / "stats_model.json"
        if not stats_p.exists():
            raise FileNotFoundError(f"stats_model.json not found in {self.bank_dir}. Run scripts/build_manga_bank.py first.")
        self.stats = json.loads(stats_p.read_text(encoding="utf-8"))
        self.styles = self.stats["styles"]
        self.n_styles = len(self.styles)
        raw_w = [max(0.005, float(s["weight"])) ** 0.55 for s in self.styles]
        s_sum = sum(raw_w)
        self.style_weights = [w / s_sum for w in raw_w]

        # Preload spatial prior fields + continuous parameter vectors per mode
        self.style_ink_hms = [np.asarray(s["ink_hm"], dtype=np.float32) for s in self.styles]
        self.style_tone_hms = [np.asarray(s["tone_hm"], dtype=np.float32) for s in self.styles]
        self.style_bub_hms = [np.asarray(s["bub_hm"], dtype=np.float32) for s in self.styles]
        self.style_white_hms = [
            np.asarray(s["white_hm"], dtype=np.float32)
            if "white_hm" in s
            else np.clip(1.0 - self.style_ink_hms[i] - self.style_tone_hms[i], 0.0, 1.0)
            for i, s in enumerate(self.styles)
        ]

        # Continuous 14-dim vectors for hyperplane walks (with clean fallback for v1 stats_model.json)
        self.mode_vecs = []
        self.mode_stds = []
        for s in self.styles:
            if "vec" in s:
                self.mode_vecs.append(np.asarray(s["vec"], dtype=np.float32))
                self.mode_stds.append(np.asarray(s.get("vec_std", [0.08] * len(s["vec"])), dtype=np.float32))
            else:
                ar_med = float(s["ar_q"][2]) if "ar_q" in s else 1.0
                v = np.array([
                    s["white_q"][2], s["white_q"][2] * 0.75, s["black_q"][2], s["black_q"][2] * 0.6,
                    s["tone_q"][2], s["edge_q"][2], s.get("tone_std_mean", 0.5), s.get("ink_bot_bias", 0.0),
                    s.get("grad_str_mean", 0.5), math.log(max(0.2, min(5.0, ar_med))), s.get("bleed_prob", 0.3),
                    0.03, 0.08, 1.2,
                ], dtype=np.float32)
                self.mode_vecs.append(v)
                self.mode_stds.append(np.full_like(v, 0.08))
        self.mode_vecs_arr = np.stack(self.mode_vecs, axis=0)

        pca_d = self.stats.get("manifold_pca", None)
        if pca_d is not None:
            self.pca_comps = np.asarray(pca_d["components"], dtype=np.float32)
            self.pca_stds = np.asarray(pca_d["stds"], dtype=np.float32)
        else:
            self.pca_comps = None
            self.pca_stds = None

        # Empirical real-manga scan/web degradation GMM modes
        self.deg_modes = self.stats.get("degradation_modes", [])
        if self.deg_modes:
            dw = [max(0.02, float(m["weight"])) ** 0.75 for m in self.deg_modes]
            ds = sum(dw)
            self.deg_weights = [v / ds for v in dw]
        else:
            self.deg_weights = []

        lb_p = self.bank_dir / "layout_bank.npz"
        if lb_p.exists():
            lb = np.load(lb_p)
            self.l_frames = lb["frames"]
            self.l_foff = lb["frame_offsets"]
            self.l_texts = lb["texts"]
            self.l_toff = lb["text_offsets"]
            self.l_ars = lb["page_ars"] if "page_ars" in lb else np.full(len(self.l_foff) - 1, 0.70, dtype=np.float32)
            self.n_layouts = len(self.l_foff) - 1
        else:
            self.n_layouts = 0

    def _sample_continuous_style(self, rng: random.Random) -> dict:
        """Sample a continuous style point from the K-mode composition manifold via:
          - 45% local generative perturbation around a mode's empirical covariance
          - 35% geodesic / simplex interpolation across 2-3 modes (scalars + spatial prior fields)
          - 20% controlled hyperplane extrapolation beyond observed centroids to discover novel distributions!"""
        idxs = list(range(self.n_styles))
        walk_roll = rng.random()

        if walk_roll < 0.45 or self.n_styles < 2:
            k = rng.choices(idxs, weights=self.style_weights)[0]
            eps = np.array([rng.gauss(0.0, 0.55) for _ in range(len(self.mode_vecs[k]))], dtype=np.float32)
            z = self.mode_vecs[k] + self.mode_stds[k] * eps
            ink_hm = self.style_ink_hms[k].copy()
            tone_hm = self.style_tone_hms[k].copy()
            white_hm = self.style_white_hms[k].copy()
            bub_hm = self.style_bub_hms[k].copy()
            cats = [self.styles[k]["bubble_catalog"]]
            walk_tag = f"loc{k}"
        elif walk_roll < 0.80:
            n_m = 2 if rng.random() < 0.70 else min(3, self.n_styles)
            chosen = []
            while len(chosen) < n_m:
                c = rng.choices(idxs, weights=self.style_weights)[0]
                if c not in chosen:
                    chosen.append(c)
            raw_l = [rng.gammavariate(1.2, 1.0) for _ in range(n_m)]
            lsum = sum(raw_l)
            lam = [v / lsum for v in raw_l]
            z = sum(l * self.mode_vecs[c] for l, c in zip(lam, chosen))
            ink_hm = sum(l * self.style_ink_hms[c] for l, c in zip(lam, chosen))
            tone_hm = sum(l * self.style_tone_hms[c] for l, c in zip(lam, chosen))
            white_hm = sum(l * self.style_white_hms[c] for l, c in zip(lam, chosen))
            bub_hm = sum(l * self.style_bub_hms[c] for l, c in zip(lam, chosen))
            cats = [self.styles[c]["bubble_catalog"] for c in chosen if self.styles[c]["bubble_catalog"]]
            walk_tag = f"int{chosen[0]}_{chosen[1]}"
        else:
            # Controlled hyperplane extrapolation beyond the convex hull of observed clusters!
            k1 = rng.choices(idxs, weights=self.style_weights)[0]
            k2 = rng.choices(idxs, weights=self.style_weights)[0]
            if k2 == k1:
                k2 = (k1 + rng.randint(1, self.n_styles - 1)) % self.n_styles
            alpha = rng.uniform(1.15, 1.48) if rng.random() < 0.55 else rng.uniform(-0.45, -0.12)
            z = self.mode_vecs[k1] + alpha * (self.mode_vecs[k2] - self.mode_vecs[k1])
            if self.pca_comps is not None:
                beta = rng.uniform(0.25, 0.70)
                pca_eps = np.array([rng.gauss(0.0, 1.0) for _ in range(len(self.pca_stds))], dtype=np.float32)
                z = z + beta * ((pca_eps * self.pca_stds) @ self.pca_comps)
            ink_hm = np.clip(self.style_ink_hms[k1] + alpha * (self.style_ink_hms[k2] - self.style_ink_hms[k1]), 0.0, 1.0)
            tone_hm = np.clip(self.style_tone_hms[k1] + alpha * (self.style_tone_hms[k2] - self.style_tone_hms[k1]), 0.0, 1.0)
            white_hm = np.clip(self.style_white_hms[k1] + alpha * (self.style_white_hms[k2] - self.style_white_hms[k1]), 0.0, 1.0)
            bub_hm = np.clip(self.style_bub_hms[k1] + alpha * (self.style_bub_hms[k2] - self.style_bub_hms[k1]), 0.0, 1.0)
            cats = [self.styles[c]["bubble_catalog"] for c in (k1, k2) if self.styles[c]["bubble_catalog"]]
            walk_tag = f"ext{k1}_{k2}"

        # Optional spatial horizontal mirror of priors for extra symmetry diversity
        if rng.random() < 0.35:
            ink_hm = ink_hm[:, ::-1].copy()
            tone_hm = tone_hm[:, ::-1].copy()
            white_hm = white_hm[:, ::-1].copy()
            bub_hm = bub_hm[:, ::-1].copy()

        return {
            "walk_tag": walk_tag,
            "white_f": float(np.clip(z[0], 0.05, 0.96)),
            "pure_white_f": float(np.clip(z[1], 0.02, 0.92)),
            "black_f": float(np.clip(z[2], 0.0, 0.65)),
            "pure_black_f": float(np.clip(z[3], 0.0, 0.55)),
            "tone_f": float(np.clip(z[4], 0.04, 0.85)),
            "edge_f": float(np.clip(z[5], 0.02, 0.45)),
            "tone_std": float(np.clip(z[6], 0.05, 1.80)),
            "ink_bot_bias": float(np.clip(z[7], -0.40, 0.40)),
            "grad_str": float(np.clip(z[8], 0.05, 2.50)),
            "ar": float(math.exp(np.clip(z[9], -1.3, 1.3))),
            "bleed_prob": float(np.clip(z[10], 0.0, 0.95)),
            "cutoff_adj": float(np.clip(z[11], 0.0, 0.25)),
            "inv_dark_prob": float(np.clip(z[12], 0.0, 0.70)),
            "avg_n_texts": float(np.clip(z[13], 0.0, 4.5)),
            "ink_hm": ink_hm,
            "tone_hm": tone_hm,
            "white_hm": white_hm,
            "bub_hm": bub_hm,
            "bubble_catalogs": cats,
        }

    def apply_empirical_degradation(
        self,
        img: np.ndarray,
        gt_dens: np.ndarray,
        rng: random.Random,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply statistically fitted real-manga scan/web degradation to BOTH `target` and `gt_dens` consistently.
        Spans:
          - ~28% crisp digital manga (untouched pure 0..255)
          - ~72% empirical modes sampled/interpolated from `degradation_modes` fitted on 154 real series:
              * print->web fractional resampling aliasing (reproduces 37-49% real mid-gray tones!)
              * Gaussian PSF blur, black-floor lift, white-ceiling drop, JPEG compression, subtle grain."""
        if rng.random() < 0.36:
            return img, gt_dens

        h, w = img.shape[:2]
        out = img.copy()
        dens = gt_dens.copy()

        # Sample empirical degradation parameters (with 30% continuous interpolation between 2 modes!)
        if self.deg_modes:
            m1 = rng.choices(self.deg_modes, weights=self.deg_weights)[0]
            mu = np.asarray(m1["mean"], dtype=np.float32)
            sd = np.asarray(m1["std"], dtype=np.float32)
            if len(self.deg_modes) >= 2 and rng.random() < 0.30:
                m2 = rng.choices(self.deg_modes, weights=self.deg_weights)[0]
                t = rng.uniform(-0.2, 1.2)
                mu = mu + t * (np.asarray(m2["mean"], dtype=np.float32) - mu)
            v = mu + np.array([rng.gauss(0.0, 0.55) for _ in range(5)], dtype=np.float32) * sd
            blk_fl = float(np.clip(v[0], 0.0, 32.0))
            wht_cl = float(np.clip(v[1], 232.0, 255.0))
            mid_gf = float(np.clip(v[2], 0.05, 0.85))
            hf_sh = float(np.clip(v[3], 0.35, 2.2))
            jpg_bk = float(np.clip(v[4], 0.95, 1.45))
        else:
            blk_fl = rng.uniform(0.0, 20.0) if rng.random() < 0.5 else 0.0
            wht_cl = rng.uniform(242.0, 255.0) if rng.random() < 0.5 else 255.0
            mid_gf = rng.uniform(0.15, 0.65)
            hf_sh = rng.uniform(0.6, 1.5)
            jpg_bk = rng.uniform(0.98, 1.18)

        # 1. Print->web fractional downscale resampling aliasing OR optical PSF blur (mutually exclusive -> zero double-mush!)
        if mid_gf > 0.30 and rng.random() < 0.45:
            sc_down = rng.uniform(0.72, 0.93)
            nh, nw = max(32, int(round(h * sc_down))), max(32, int(round(w * sc_down)))
            i_dn = rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR])
            i_up = rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC])
            out = cv2.resize(cv2.resize(out, (nw, nh), interpolation=i_dn), (w, h), interpolation=i_up)
        elif (mid_gf > 0.36 or hf_sh < 2.85) and rng.random() < 0.45:
            sig = float(np.clip((mid_gf - 0.22) * rng.uniform(0.75, 1.85), 0.22, 0.90))
            out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), sig)

        # 3. Linear black-floor lift & white-ceiling drop applied IDENTICALLY to BOTH target and gt_dens!
        # (Exact expectation preservation for both binary halftones AND soft gray tones!)
        if blk_fl > 1.5 or wht_cl < 253.5:
            lo = blk_fl if rng.random() < 0.75 else 0.0
            hi = wht_cl if rng.random() < 0.75 else 255.0
            if hi > lo + 120.0:
                out = lo + (out / 255.0) * (hi - lo)
                dens = lo + (dens / 255.0) * (hi - lo)

        # 4. JPEG compression calibrated to empirical 8x8 blockiness
        if jpg_bk > 1.01 or rng.random() < 0.55:
            q_base = int(round(96.0 - np.clip(jpg_bk - 1.0, 0.0, 0.35) * 145.0))
            q = max(46, min(95, q_base + rng.randint(-10, 8)))
            ok, enc = cv2.imencode(".jpg", np.clip(out, 0, 255).round().astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
                if dec is not None:
                    out = dec.astype(np.float32)

        # 5. Subtle zero-mean scan grain (only on degraded modes; zero-mean preserves gt_dens!)
        if mid_gf > 0.42 and rng.random() < 0.30:
            g_sig = rng.uniform(0.8, 2.8)
            np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
            out = out + np_rng.normal(0.0, g_sig, size=out.shape).astype(np.float32)

        return np.clip(out, 0.0, 255.0), np.clip(dens, 0.0, 255.0)

    def _sample_hm_point(self, hm: np.ndarray, rng: random.Random) -> tuple[float, float]:
        flat = np.maximum(hm.ravel(), 1e-4)
        flat = flat / flat.sum()
        idx = min(int(np.searchsorted(np.cumsum(flat), rng.random())), len(flat) - 1)
        gh, gw = hm.shape
        r, c = divmod(idx, gw)
        return (c + rng.random()) / float(gw), (r + rng.random()) / float(gh)

    def _composite_bubble(
        self,
        target: np.ndarray,
        gt_dens: np.ndarray,
        tone_mask: np.ndarray,
        box_px: tuple[int, int, int, int],
        rng: random.Random,
        allow_soft_glow: bool = True,
    ) -> None:
        h, w = target.shape[:2]
        g, a = _render_bubble_native(h, w, box_px, rng, allow_soft_glow=allow_soft_glow)
        occ = a > 0.35
        if int((tone_mask & (~occ)).sum()) < int(h * w * 0.12):
            return
        target[:] = target * (1.0 - a) + g * a
        bub_dens = np.where((g < 20.0) & (a > 0.9), 0.0, 255.0)
        gt_dens[:] = gt_dens * (1.0 - a) + bub_dens * a
        tone_mask[a > 0.25] = 0

    def _composite_character(
        self,
        target: np.ndarray,
        gt_dens: np.ndarray,
        tone_mask: np.ndarray,
        panel_mask: np.ndarray,
        style: dict,
        s_gen,
        rng: random.Random,
        allow_frame_break: bool = False,
    ) -> None:
        h, w = target.shape[:2]
        s_ref = math.sqrt(float(h * w))
        ys, xs = np.where(panel_mask > 0)
        if len(ys) < int(h * w * 0.06):
            return
        py0, py1, px0, px1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        pw, ph = max(24, px1 - px0), max(24, py1 - py0)

        u, v = self._sample_hm_point(style["ink_hm"], rng)
        ax, ay = px0 + int(u * pw), py0 + int(v * ph)
        scale_px = int(min(pw, ph) * rng.uniform(0.55, 1.02))
        fg, fz, fw, ink = _render_character_native(h, w, (ax, ay), scale_px, (px0, py0, px1, py1), rng)

        if not (allow_frame_break and rng.random() < 0.24):
            pm_f = panel_mask.astype(np.float32)
            fg *= pm_f
            fz *= pm_f
            fw *= pm_f

        fg_bin = (fg > 0.35).astype(np.uint8)
        if int((tone_mask & (1 - fg_bin)).sum()) < int(h * w * 0.16):
            return

        if rng.random() < 0.62:
            rw = max(2, int(round(s_ref * rng.uniform(0.012, 0.036))))
            dil = cv2.dilate(fg_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rw * 2 + 1, rw * 2 + 1)))
            rim_a = cv2.GaussianBlur(((dil > 0) & (fg_bin == 0)).astype(np.float32), (3, 3), 0.7)
            if not allow_frame_break:
                rim_a *= panel_mask.astype(np.float32)
            target[:] = target * (1.0 - rim_a) + 255.0 * rim_a
            gt_dens[:] = gt_dens * (1.0 - rim_a) + 255.0 * rim_a
            tone_mask[rim_a > 0.25] = 0

        b_med = style["black_f"]
        roll = rng.random()
        if roll < (0.50 if b_med > 0.14 else 0.34):
            fill_rgb = np.zeros((h, w), dtype=np.float32)
            fill_d = np.zeros((h, w), dtype=np.float32)
            if fz.sum() > 80 and rng.random() < 0.55:
                if rng.random() < 0.55:
                    ft, fd = s_gen.sample_field_with_density(h, w, rng, allow_noise=True)
                    fill_rgb = fill_rgb * (1.0 - fz) + ft * fz
                    fill_d = fill_d * (1.0 - fz) + fd * fz
                else:
                    fill_rgb = fill_rgb * (1.0 - fz) + 255.0 * fz
                    fill_d = fill_d * (1.0 - fz) + 255.0 * fz
        elif roll < 0.76:
            fill_rgb = np.full((h, w), 255.0, dtype=np.float32)
            fill_d = np.full((h, w), 255.0, dtype=np.float32)
        else:
            ft, fd = s_gen.sample_field_with_density(h, w, rng, allow_noise=True)
            fill_rgb, fill_d = ft, fd

        if fw.sum() > 30:
            fill_rgb = fill_rgb * (1.0 - fw) + 255.0 * fw
            fill_d = fill_d * (1.0 - fw) + 255.0 * fw

        ink_a = np.clip((255.0 - ink) / 255.0, 0.0, 1.0)
        fill_rgb = fill_rgb * (1.0 - ink_a)
        fill_d = fill_d * (1.0 - ink_a * 0.85)
        target[:] = target * (1.0 - fg) + fill_rgb * fg
        gt_dens[:] = gt_dens * (1.0 - fg) + fill_d * fg
        tone_mask[fg > 0.25] = 0

    def _apply_tone_cutoff_straddle(
        self,
        target: np.ndarray,
        gt_dens: np.ndarray,
        panel_mask: np.ndarray,
        tone_a_mask: np.ndarray,
        style: dict,
        rng: random.Random,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Carve a clean tone <-> pure-white (255) / pure-black (0) cutoff inside `panel_mask`.
        Zero-contradiction contract:
          - Curved sharp cutoffs: excluded from `tone_a_mask` (unrecoverable if straddled).
          - Straight (horiz/diag) sharp cutoffs: 65% kept inside `tone_a_mask` and returns
            `(dist, t_along)` so `mask_neg` is ONLY allowed to straddle the cutoff if BOTH
            entering & exiting straight-line flanks (>=24px each) are clearly visible!
          - Smooth fades: pure-white core excluded, smooth ramp kept in `tone_a_mask`."""
        h, w = target.shape[:2]
        s_ref = math.sqrt(float(h * w))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        kind = rng.choices(["horiz", "diag", "curved"], weights=[0.38, 0.44, 0.18])[0]
        is_white = rng.random() < (0.90 - 0.20 * style.get("inv_dark_prob", 0.08))
        val = 255.0 if is_white else 0.0

        u_w, v_w = self._sample_hm_point(style["white_hm"], rng) if is_white else (rng.uniform(0.25, 0.75), rng.uniform(0.25, 0.75))

        t_along = None
        if kind == "horiz":
            cy = h * (0.5 * v_w + 0.5 * rng.uniform(0.26, 0.74))
            sgn = rng.choice([-1.0, 1.0])
            dist = (yy - cy) * sgn
            t_along = xx
        elif kind == "diag":
            th = math.radians(rng.uniform(12.0, 78.0) + rng.choice([0.0, 90.0]))
            cx0, cy0 = w * (0.5 * u_w + 0.25), h * (0.5 * v_w + 0.25)
            dist = (xx - cx0) * math.cos(th) + (yy - cy0) * math.sin(th)
            t_along = -(xx - cx0) * math.sin(th) + (yy - cy0) * math.cos(th)
        else:
            cy = h * (0.5 * v_w + 0.5 * rng.uniform(0.28, 0.72))
            amp = h * rng.uniform(0.04, 0.12)
            ph = rng.uniform(0.0, 6.28)
            dist = (yy - (cy + amp * np.sin(xx / max(1.0, w) * math.pi * rng.uniform(0.7, 1.4) + ph))) * rng.choice([-1.0, 1.0])

        is_sharp = rng.random() < 0.70
        if is_sharp:
            alpha = (dist > 0.0).astype(np.float32)
        else:
            w_t = s_ref * rng.uniform(0.08, 0.18)
            t = np.clip((dist + w_t * 0.5) / max(1.0, w_t), 0.0, 1.0)
            alpha = t * t * (3.0 - 2.0 * t)
        alpha *= (panel_mask > 0).astype(np.float32)
        tot_p = max(1, int(panel_mask.sum()))
        cov = float((alpha > 0.5).sum()) / float(tot_p)
        if not (0.14 <= cov <= 0.58):
            return None
        target[:] = target * (1.0 - alpha) + val * alpha
        gt_dens[:] = gt_dens * (1.0 - alpha) + val * alpha
        if is_sharp:
            if t_along is not None and rng.random() < 0.82:
                return (dist, t_along)
            cut_bin = (alpha > 0.5).astype(np.uint8)
            cut_dil = cv2.dilate(cut_bin, np.ones((7, 7), np.uint8))
            tone_a_mask[cut_dil > 0] = 0
            return None
        else:
            tone_a_mask[alpha > 0.96] = 0
            return None

    def _sloppy_human_mask_from_boxes(
        self,
        target_boxes: list[tuple[int, int, int, int]],
        tone_a_mask: np.ndarray,
        rng: random.Random,
        allow_gutter_spill: bool = True,
        gutter_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        h, w = tone_a_mask.shape[:2]
        s_ref = math.sqrt(float(h * w))
        m = np.zeros((h, w), dtype=np.uint8)
        for bx1, by1, bx2, by2 in target_boxes:
            cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
            rx = max(6, int((bx2 - bx1) * 0.5 * rng.uniform(0.95, 1.24)))
            ry = max(6, int((by2 - by1) * 0.5 * rng.uniform(0.95, 1.24)))
            shape_roll = rng.random()
            if shape_roll < 0.52:
                n_lobes = rng.choice([2, 2, 3])
                ang_l = rng.uniform(-0.6, 0.6)
                for li in range(n_lobes):
                    off = (li - (n_lobes - 1) * 0.5)
                    lx = int(cx + off * rx * 0.85 * math.sin(ang_l) + rng.randint(-max(2, rx // 6), max(2, rx // 6)))
                    ly = int(cy + off * ry * 0.85 * math.cos(ang_l) + rng.randint(-max(2, ry // 6), max(2, ry // 6)))
                    cv2.ellipse(m, (lx, ly), (max(6, int(rx * rng.uniform(0.65, 1.05))), max(6, int(ry * rng.uniform(0.65, 1.05)))), rng.randint(-15, 15), 0, 360, 1, -1)
                if rng.random() < 0.65:
                    tx_d = -1 if cx > w // 2 else 1
                    ty_d = 1 if cy < h // 2 else -1
                    tip = (max(0, min(w - 1, cx + tx_d * int(rx + s_ref * rng.uniform(0.04, 0.11)))), max(0, min(h - 1, cy + ty_d * int(ry + s_ref * rng.uniform(0.03, 0.10)))))
                    pts = np.array([[cx, cy + ty_d * (ry // 2)], [cx + tx_d * (rx // 2), cy + ty_d * (ry // 3)], tip], dtype=np.int32)
                    cv2.fillPoly(m, [pts], 1)
            elif shape_roll < 0.78:
                cv2.ellipse(m, (cx, cy), (rx, ry), rng.randint(-10, 10), 0, 360, 1, -1)
            else:
                n_sp = rng.randint(10, 16)
                pts = [[int(cx + math.cos(math.pi * k / n_sp) * rx * (rng.uniform(0.95, 1.25) if k % 2 == 0 else rng.uniform(0.65, 0.85))), int(cy + math.sin(math.pi * k / n_sp) * ry * (rng.uniform(0.95, 1.25) if k % 2 == 0 else rng.uniform(0.65, 0.85)))] for k in range(n_sp * 2)]
                cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 1)

            if rng.random() < 0.45:
                for _ in range(rng.randint(1, 3)):
                    sx = max(0, min(w - 1, cx + rng.randint(-rx, rx)))
                    sy = max(0, min(h - 1, cy + rng.randint(-ry, ry)))
                    cv2.circle(m, (sx, sy), max(4, int(round(s_ref * rng.uniform(0.03, 0.08)))), 1, -1)

        if rng.random() < 0.65:
            dk = max(3, int(round(s_ref * rng.uniform(0.015, 0.045))) | 1)
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk)))

        # Keep mask_neg cleanly inside tone_a_mask (no jumping across borders into huge white gutters),
        # while allowing large speech-bubble holes up to 78% of tone_a_mask as long as visible context remains!
        allowed = (tone_a_mask > 0).astype(np.uint8)
        m &= allowed

        reg_a = max(1, int(allowed.sum()))
        min_vis = max(350, int(h * w * 0.015))
        max_hole = min(int(reg_a * 0.78), max(int(h * w * 0.005), reg_a - min_vis))
        if int(m.sum()) > max_hole:
            ek = max(5, int(round(s_ref * 0.045)) | 1)
            m = cv2.erode(m, np.ones((ek, ek), np.uint8))
            if int(m.sum()) > max_hole:
                m[:] = 0
        return m.astype(np.uint8)

    def _sample_decoupled_human_pos(
        self,
        tone_a_mask: np.ndarray,
        gt_dens: np.ndarray,
        mask_neg: np.ndarray,
        rng: random.Random,
        sample_pos_fn: Callable,
        allow_zero_prob: float = 0.40,
    ) -> np.ndarray:
        """Sample human mask_pos strictly on actual DOTTED pixels (7 < gt_dens < 248), with 38%
        adversarial dark/light-end dabs on gradients so the model learns frequency-only conditioning."""
        h, w = tone_a_mask.shape[:2]
        min_dot = max(120, int(h * w * 0.0025))
        if rng.random() < allow_zero_prob:
            return np.zeros((h, w), dtype=np.uint8)
        dotted = ((tone_a_mask > 0) & (mask_neg == 0) & (gt_dens < 248.0) & (gt_dens > 7.0)).astype(np.uint8)
        if int(dotted.sum()) < min_dot:
            dotted = ((tone_a_mask > 0) & (mask_neg == 0)).astype(np.uint8)
        if int(dotted.sum()) < min_dot:
            return np.zeros((h, w), dtype=np.uint8)

        d_vals = gt_dens[dotted > 0]
        if float(d_vals.std()) > 18.0 and rng.random() < 0.38:
            if rng.random() < 0.65:
                thr = float(np.percentile(d_vals, rng.uniform(22.0, 42.0)))
                cand = ((dotted > 0) & (gt_dens <= thr)).astype(np.uint8)
            else:
                thr = float(np.percentile(d_vals, rng.uniform(58.0, 78.0)))
                cand = ((dotted > 0) & (gt_dens >= thr)).astype(np.uint8)
            if int(cand.sum()) >= min_dot:
                return sample_pos_fn(cand, mask_neg, rng, force_active=True, allow_zero_prob=0.0)
        return sample_pos_fn(dotted, mask_neg, rng, force_active=True, allow_zero_prob=0.0)

    def _apply_effects_and_hint_lines(
        self,
        target: np.ndarray,
        gt_dens: np.ndarray,
        panel_mask: np.ndarray,
        tone_a_mask: np.ndarray,
        mask_neg: np.ndarray,
        mask_pos: np.ndarray,
        style: dict,
        rng: random.Random,
        draw_lines_fn: Callable,
        tag: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Airtight effect & hint-line contract at arbitrary (h, w):
        - NEVER clip a soft white flare/cloud sharply at the `mask_neg` border (that creates a fake
          intensity cliff right at the mask boundary!) and NEVER paint flares on top of `mask_pos`!
        - In hint mode: black ink effects crossing `mask_neg` appear identically in BOTH `img_in` and `target`.
        - In blank mode: only ink effects strictly outside a 13px padded moat around `mask_neg` & `mask_pos`."""
        h, w = target.shape[:2]
        is_hint_mode = rng.random() < 0.40
        e_med = style["edge_f"]
        b_med = style["black_f"]
        eff_prob = 0.42 if (e_med > 0.16 or b_med > 0.18 or style["bleed_prob"] > 0.55) else 0.22

        hint_ink = np.full((h, w), 255.0, dtype=np.float32)
        if rng.random() < eff_prob:
            # Prefer crisp ink effects (shuchusen/motion/hatch/vignette); avoid contradictory white clouds!
            val, alp, is_ink = _render_effect_native(h, w, rng, prefer_ink=True)
            alp = alp * (panel_mask > 0).astype(np.float32) * rng.uniform(0.65, 1.0)
            if is_hint_mode and is_ink:
                # Keep black ink strokes cleanly in BOTH img_in and target (zero gt_dens contradiction!)
                target[:] = target * (1.0 - alp) + val * alp
                alp_out = alp * (mask_neg == 0).astype(np.float32)
                gt_dens[:] = gt_dens * (1.0 - alp_out) + val * alp_out
                hint_ink = np.minimum(hint_ink, 255.0 * (1.0 - alp))
            elif is_ink:
                # Blank mode: keep ink effects strictly outside padded mask_neg + mask_pos (zero border seam!)
                forbid = cv2.dilate(((mask_neg > 0) | (mask_pos > 0)).astype(np.uint8), np.ones((15, 15), np.uint8))
                alp_safe = alp * (forbid == 0).astype(np.float32)
                target[:] = target * (1.0 - alp_safe) + val * alp_safe
                gt_dens[:] = gt_dens * (1.0 - alp_safe) + val * alp_safe
            else:
                # Smooth white flare/cloud: ONLY apply if it does NOT touch mask_neg or mask_pos at all!
                forbid = cv2.dilate(((mask_neg > 0) | (mask_pos > 0)).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
                if float(alp[forbid].max()) < 0.08 if forbid.any() else True:
                    target[:] = target * (1.0 - alp) + val * alp
                    gt_dens[:] = gt_dens * (1.0 - alp) + val * alp

        # Empirical real-manga scan/web degradation model (clean digital + soft web downscale + wild scan!)
        target, gt_dens = self.apply_empirical_degradation(target, gt_dens, rng)

        if is_hint_mode:
            if float((hint_ink[mask_neg > 0] < 180.0).mean()) < 0.015 or rng.random() < 0.65:
                lines = draw_lines_fn(h, w, rng).astype(np.float32)
                panel_clip = (tone_a_mask > 0) | (mask_neg > 0)
                lines = np.where(panel_clip, lines, 255.0)
                hint_ink = np.minimum(hint_ink, lines)
                target = np.minimum(target, lines)
            img_in = np.where(mask_neg > 0, hint_ink, target)
            tag += "+hint"
        else:
            img_in = np.where(mask_neg > 0, 255.0, target)
            tag += "+blank"
        return img_in, target, gt_dens, tag

    # ------------------------------------------------------------------
    # Mode A: Continuous High-K Manifold Single/Framed Panel (Arbitrary H, W)
    # ------------------------------------------------------------------
    def compose_style_panel(
        self,
        h: int,
        w: int,
        s_gen,
        rng: random.Random,
        hard_mode: bool,
        punch_hole_fn: Callable,
        sample_pos_fn: Callable,
        frame_fn: Callable,
        draw_lines_fn: Callable,
        scan_fn: Callable | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        style = self._sample_continuous_style(rng)
        tone_a, dens_a = s_gen.sample_field_with_density(h, w, rng, apply_scan=False)
        target = tone_a.copy()
        gt_dens = dens_a.copy()
        tone_a_mask = np.ones((h, w), dtype=np.uint8)

        if rng.random() > style["bleed_prob"] * 0.80:
            frame_fn(target, gt_dens, tone_a_mask, s_gen, rng)
        panel_mask = tone_a_mask.copy()
        white_gutter_m = ((panel_mask == 0) & (gt_dens > 250.0)).astype(np.uint8)

        # Tone <-> pure-white/black cutoff guided by manifold's cutoff_adj & white_f
        cutoff_line = None
        p_cut = min(0.36, max(0.14, 0.18 + style["cutoff_adj"] * 2.0 + (0.10 if style["white_f"] > 0.65 else 0.0)))
        if rng.random() < p_cut:
            cutoff_line = self._apply_tone_cutoff_straddle(target, gt_dens, panel_mask, tone_a_mask, style, rng)
        elif rng.random() < (0.34 if (style["tone_f"] > 0.34 or style["tone_std"] > 0.55) else 0.14):
            tone_b, dens_b = s_gen.sample_field_with_density(h, w, rng, allow_noise=True, apply_scan=False)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            th = rng.uniform(0.0, math.pi)
            cut = rng.uniform(-min(h, w) * 0.22, min(h, w) * 0.22)
            bg_b = (((xx - w * 0.5) * math.cos(th) + (yy - h * 0.5) * math.sin(th)) > cut) & (panel_mask > 0)
            if int((tone_a_mask & (~bg_b)).sum()) > int(panel_mask.sum() * 0.45):
                target[bg_b] = tone_b[bg_b]
                gt_dens[bg_b] = dens_b[bg_b]
                tone_a_mask[bg_b] = 0

        b_med = style["black_f"]
        n_chars = rng.choices([0, 1, 2], weights=[0.18, 0.56, 0.26] if b_med > 0.14 else [0.32, 0.54, 0.14])[0]
        for _ in range(n_chars):
            self._composite_character(target, gt_dens, tone_a_mask, panel_mask, style, s_gen, rng, allow_frame_break=True)

        ys_p, xs_p = np.where(panel_mask > 0)
        py0, py1, px0, px1 = (int(ys_p.min()), int(ys_p.max()), int(xs_p.min()), int(xs_p.max())) if len(ys_p) > 0 else (0, h - 1, 0, w - 1)
        pw, ph = max(24, px1 - px0), max(24, py1 - py0)
        min_bx_w, min_bx_h = max(14, int(w * 0.06)), max(16, int(h * 0.07))
        min_ov = max(180, int(h * w * 0.003))

        cats = style["bubble_catalogs"]
        target_boxes, untouched_boxes = [], []
        if cats and rng.random() < 0.80:
            cat = rng.choice(cats)
            if cat:
                px_boxes = []
                for bx1, by1, bx2, by2 in rng.choice(cat):
                    x1, y1 = px0 + int(bx1 * pw), py0 + int(by1 * ph)
                    x2, y2 = px0 + int(bx2 * pw), py0 + int(by2 * ph)
                    if (x2 - x1) >= min_bx_w and (y2 - y1) >= min_bx_h:
                        px_boxes.append((x1, y1, x2, y2))
                if px_boxes:
                    scored = sorted([(int(tone_a_mask[b[1] : b[3], b[0] : b[2]].sum()), b) for b in px_boxes], key=lambda t: t[0], reverse=True)
                    if scored[0][0] >= min_ov:
                        target_boxes.append(scored[0][1])
                        for ov, b in scored[1:]:
                            if rng.random() < 0.35 and ov >= min_ov and len(target_boxes) < 3:
                                target_boxes.append(b)
                            else:
                                untouched_boxes.append(b)

        pad_ub = max(6, int(round(math.sqrt(h * w) * 0.045)))
        for ub in untouched_boxes[:2]:
            if rng.random() < 0.12:
                ux1, uy1, ux2, uy2 = ub
                ub = (max(0, ux1 - pad_ub), max(0, uy1 - pad_ub), min(w, ux2 + pad_ub), min(h, uy2 + pad_ub))
            self._composite_bubble(target, gt_dens, tone_a_mask, ub, rng, allow_soft_glow=True)

        # If a straight sharp cutoff is active, 75% place a clean bubble across its middle (guaranteed >=24px flanks on both sides!)
        if cutoff_line is not None and rng.random() < 0.75:
            mask_neg = self._punch_recoverable_cutoff_bubble(tone_a_mask, cutoff_line, gt_dens, rng)
        else:
            mask_neg = (
                self._sloppy_human_mask_from_boxes(target_boxes, tone_a_mask, rng, allow_gutter_spill=False, gutter_mask=white_gutter_m)
                if (target_boxes and rng.random() < 0.72)
                else np.zeros((h, w), dtype=np.uint8)
            )
        # Ensure mask_neg is non-empty, recoverable (no hidden extremum, two-sided flanking line if straddling cutoff!), and not mostly pure white!
        if int(mask_neg.sum()) < min_ov or not self._is_mask_recoverable(mask_neg, tone_a_mask, gt_dens, cutoff_line=cutoff_line):
            mask_neg = punch_hole_fn(tone_a_mask, rng, hard_mode=hard_mode, gt_dens=gt_dens, cutoff_line=cutoff_line)

        mask_pos = self._sample_decoupled_human_pos(tone_a_mask, gt_dens, mask_neg, rng, sample_pos_fn, allow_zero_prob=0.38)
        tag = f"mf_{style['walk_tag']}_{'1m' if mask_pos.sum() == 0 else '2m'}"
        img_in, target, gt_dens, tag = self._apply_effects_and_hint_lines(
            target, gt_dens, panel_mask, tone_a_mask, mask_neg, mask_pos, style, rng, draw_lines_fn, tag,
        )
        return img_in, mask_neg, mask_pos, target, gt_dens, tag

    @staticmethod
    def _punch_recoverable_cutoff_bubble(
        tone_a_mask: np.ndarray,
        cutoff_line: tuple[np.ndarray, np.ndarray],
        gt_dens: np.ndarray,
        rng: random.Random,
    ) -> np.ndarray:
        """Place a 1-2 lobe speech bubble across the middle of a visible straight cutoff segment so
        BOTH entering & exiting flanking line segments (>=24px each) stay clearly visible!"""
        h, w = tone_a_mask.shape
        dist, t_along = cutoff_line
        on_line = (tone_a_mask > 0) & (np.abs(dist) <= 3.0)
        ys, xs = np.where(on_line)
        if len(ys) < 60:
            return np.zeros((h, w), dtype=np.uint8)
        ts = t_along[ys, xs]
        t_min, t_max = float(ts.min()), float(ts.max())
        span = t_max - t_min
        if span < 96.0:
            return np.zeros((h, w), dtype=np.uint8)
        # Pick center strictly in the interior [t_min+38, t_max-38] so >=24px flanks survive on BOTH sides!
        mid_ok = (ts >= t_min + max(38.0, span * 0.28)) & (ts <= t_max - max(38.0, span * 0.28))
        idxs = np.where(mid_ok)[0]
        if len(idxs) == 0:
            return np.zeros((h, w), dtype=np.uint8)
        k = int(idxs[rng.randint(0, len(idxs) - 1)])
        cy, cx = int(ys[k]), int(xs[k])
        max_r = max(14, min(int(span * 0.18), int(min(h, w) * 0.20)))
        rx = rng.randint(max(12, max_r // 2), max(14, max_r))
        ry = rng.randint(max(12, max_r // 2), max(14, max_r))
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(m, (cx, cy), (rx, ry), rng.randint(-15, 15), 0, 360, 1, -1)
        if rng.random() < 0.50:
            cv2.ellipse(m, (cx + rng.randint(-rx // 3, rx // 3), cy + rng.randint(-ry // 3, ry // 3)), (max(10, int(rx * 0.75)), max(10, int(ry * 0.75))), rng.randint(-15, 15), 0, 360, 1, -1)
        m &= (tone_a_mask > 0).astype(np.uint8)
        return m

    @staticmethod
    def _is_mask_recoverable(
        mask_neg: np.ndarray,
        tone_a_mask: np.ndarray,
        gt_dens: np.ndarray,
        cutoff_line: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> bool:
        """Verify hole obeys our tone model's assumptions (giant single-tone holes are WELCOME!):
          1. Not mostly pure white (<= 48% pure white inside mask_neg).
          2. Leaves enough visible dotted tone outside mask_neg to identify the tone (>= 350px / 1.5%).
          3. No hidden unobservable density extremum inside mask_neg (ring-vs-interior check).
          4. If `cutoff_line=(dist, t_along)` is active and `mask_neg` straddles the straight line,
             BOTH entering & exiting flanking line segments (>=24px each) MUST be visible outside `mask_neg`!"""
        h, w = mask_neg.shape
        mn = mask_neg > 0
        area = int(mn.sum())
        reg_a = max(1, int(tone_a_mask.sum()))
        if area < max(160, int(h * w * 0.0025)) or area > int(reg_a * 0.80):
            return False
        gd_in = gt_dens[mn]
        is_straddle = False
        if cutoff_line is not None:
            dist, t_along = cutoff_line
            d_in = dist[mn]
            if float((d_in > 0.0).mean()) > 0.05 and float((d_in <= 0.0).mean()) > 0.05:
                is_straddle = True
                on_in = mn & (np.abs(dist) <= 5.0)
                if not on_in.any():
                    return False
                t_in = t_along[on_in]
                t_lo, t_hi = float(t_in.min()), float(t_in.max())
                vis_line = (~mn) & (tone_a_mask > 0) & (np.abs(dist) <= 4.0)
                if not vis_line.any():
                    return False
                t_vis = t_along[vis_line]
                left_f = t_vis[t_vis < t_lo - 4.0]
                right_f = t_vis[t_vis > t_hi + 4.0]
                if len(left_f) < 12 or len(right_f) < 12:
                    return False
                if (t_lo - float(left_f.min())) < 24.0 or (float(right_f.max()) - t_hi) < 24.0:
                    return False
        if float((gd_in > 250.0).mean()) > (0.62 if is_straddle else 0.48) or float((gd_in < 5.0).mean()) > (0.62 if is_straddle else 0.48):
            return False
        vis_dot = ((tone_a_mask > 0) & (~mn) & (gt_dens >= 8.0) & (gt_dens <= 245.0))
        if int(vis_dot.sum()) < max(350, int(h * w * 0.015)):
            return False
        ring = (cv2.dilate(mask_neg, np.ones((21, 21), np.uint8)) > 0) & (~mn) & (tone_a_mask > 0)
        if int(ring.sum()) < 48:
            return False
        r_vals = gt_dens[ring]
        if float(gd_in.min()) < float(r_vals.min()) - 22.0 or float(gd_in.max()) > float(r_vals.max()) + 22.0:
            return False
        return True

    # ------------------------------------------------------------------
    # Mode B: Dynamic Real Multi-Panel Layouts (Relative H, W, Aspect-Preserving!)
    # ------------------------------------------------------------------
    def compose_dynamic_multipanel(
        self,
        h: int,
        w: int,
        s_gen,
        rng: random.Random,
        hard_mode: bool,
        punch_hole_fn: Callable,
        sample_pos_fn: Callable,
        draw_lines_fn: Callable,
        scan_fn: Callable | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        style = self._sample_continuous_style(rng)
        s_ref = math.sqrt(float(h * w))
        sc_l = max(0.85, s_ref / 256.0)
        bw = max(2, int(round(rng.uniform(2.0, 4.8) * sc_l)))
        p1_tboxes: list[tuple[int, int, int, int]] = []
        neighbor_tboxes: list[tuple[int, int, int, int]] = []
        gutter_col = 255.0
        target_ar = float(w) / float(max(1, h))

        use_real_bank = (self.n_layouts > 0) and (rng.random() < 0.38)
        panel1_m, others = None, []
        if use_real_bank:
            min_f_area = max(400, int(h * w * 0.01))
            for _ in range(10):
                li = rng.randint(0, self.n_layouts - 1)
                frames = self.l_frames[self.l_foff[li] : self.l_foff[li + 1]]
                texts = self.l_texts[self.l_toff[li] : self.l_toff[li + 1]]
                if len(frames) < 2:
                    continue
                pi = rng.randint(0, len(frames) - 1)
                fx1, fy1, fx2, fy2 = [float(v) for v in frames[pi]]
                p_ar = float(self.l_ars[li]) if li < len(self.l_ars) else 0.70
                fw_a, fh_a = (fx2 - fx1) * p_ar, (fy2 - fy1)
                if fw_a < 0.12 or fh_a < 0.12:
                    continue
                # True aspect-preserving window matching target canvas AR (w/h) in physical page coords!
                win_h = min(0.98, max(0.28, max(fh_a, fw_a / max(0.4, target_ar)) * rng.uniform(1.15, 1.60)))
                win_w = min(0.98, win_h * target_ar / max(0.35, p_ar))
                wx1 = max(0.0, min(1.0 - win_w, (fx1 + fx2) * 0.5 + rng.uniform(-win_w * 0.22, win_w * 0.22) - win_w * 0.5))
                wy1 = max(0.0, min(1.0 - win_h, (fy1 + fy2) * 0.5 + rng.uniform(-win_h * 0.22, win_h * 0.22) - win_h * 0.5))
                proj = []
                for k, fr in enumerate(frames):
                    cx1, cy1 = max(0, int(round((float(fr[0]) - wx1) / win_w * w))), max(0, int(round((float(fr[1]) - wy1) / win_h * h)))
                    cx2, cy2 = min(w, int(round((float(fr[2]) - wx1) / win_w * w))), min(h, int(round((float(fr[3]) - wy1) / win_h * h)))
                    area = max(0, cx2 - cx1) * max(0, cy2 - cy1)
                    if area >= min_f_area:
                        m = np.zeros((h, w), dtype=np.uint8)
                        if rng.random() < 0.45 and (cx2 - cx1) > int(w * 0.15) and (cy2 - cy1) > int(h * 0.15):
                            dt = int(round(w * rng.uniform(0.025, 0.075))) * rng.choice([-1, 1])
                            poly = np.array([[max(0, cx1 + max(0, dt)), cy1], [min(w - 1, cx2 + min(0, dt)), cy1], [cx2, cy2], [cx1, cy2]], dtype=np.int32)
                            cv2.fillPoly(m, [poly], 1)
                        else:
                            m[cy1:cy2, cx1:cx2] = 1
                        proj.append((k == pi, m, int(m.sum())))
                pr = [p for p in proj if p[0]]
                ot = [p for p in proj if not p[0]]
                if pr and ot and pr[0][2] >= int(h * w * 0.26):
                    panel1_m = pr[0][1]
                    others = [p[1] for p in ot]
                    gutter_col = 0.0 if rng.random() < 0.06 else 255.0
                    min_tw, min_th = max(14, int(w * 0.06)), max(16, int(h * 0.07))
                    for tb in texts:
                        tx1, ty1 = max(0, int(round((float(tb[0]) - wx1) / win_w * w))), max(0, int(round((float(tb[1]) - wy1) / win_h * h)))
                        tx2, ty2 = min(w, int(round((float(tb[2]) - wx1) / win_w * w))), min(h, int(round((float(tb[3]) - wy1) / win_h * h)))
                        if (tx2 - tx1) < min_tw or (ty2 - ty1) < min_th:
                            continue
                        if int(panel1_m[ty1:ty2, tx1:tx2].sum()) > int((tx2 - tx1) * (ty2 - ty1) * 0.5):
                            p1_tboxes.append((tx1, ty1, tx2, ty2))
                        else:
                            neighbor_tboxes.append((tx1, ty1, tx2, ty2))
                    break

        if panel1_m is None or int(panel1_m.sum()) < int(h * w * 0.22):
            panel1_m, others, gutter_col = _make_slanted_multipanel_masks(h, w, rng)

        target = np.full((h, w), gutter_col, dtype=np.float32)
        gt_dens = np.full((h, w), gutter_col, dtype=np.float32)
        tone_a, dens_a = s_gen.sample_field_with_density(h, w, rng, apply_scan=False)
        target[panel1_m > 0] = tone_a[panel1_m > 0]
        gt_dens[panel1_m > 0] = dens_a[panel1_m > 0]
        tone_a_mask = panel1_m.copy()

        for om in others:
            om_c = (om & (1 - panel1_m)).astype(np.uint8)
            if int(om_c.sum()) < int(h * w * 0.004):
                continue
            r_o = rng.random()
            if r_o < 0.58:
                ot, od = s_gen.sample_field_with_density(h, w, rng, allow_noise=True, apply_scan=False)
                target[om_c > 0] = ot[om_c > 0]
                gt_dens[om_c > 0] = od[om_c > 0]
            elif r_o < 0.80:
                target[om_c > 0] = 255.0
                gt_dens[om_c > 0] = 255.0
            else:
                target[om_c > 0] = 0.0
                gt_dens[om_c > 0] = 0.0
            if rng.random() < 0.35 and int(om_c.sum()) > int(h * w * 0.05):
                dummy_t = om_c.copy()
                self._composite_character(target, gt_dens, dummy_t, om_c, style, s_gen, rng, allow_frame_break=False)
            _draw_panel_border(target, gt_dens, om_c, max(2, bw - 1), rng, open_sides=rng.choices([0, 1], weights=[0.75, 0.25])[0])

        open_s = rng.choices([0, 1, 2], weights=[0.68, 0.22, 0.10])[0]
        bm1 = _draw_panel_border(target, gt_dens, panel1_m, bw, rng, open_sides=open_s)
        tone_a_mask[bm1 > 0] = 0

        if rng.random() < 0.68:
            self._composite_character(target, gt_dens, tone_a_mask, panel1_m, style, s_gen, rng, allow_frame_break=True)

        for nb in neighbor_tboxes[:1]:
            if rng.random() < 0.60:
                dummy = np.ones((h, w), dtype=np.uint8)
                self._composite_bubble(target, gt_dens, dummy, nb, rng, allow_soft_glow=False)

        cutoff_line = None
        if rng.random() < 0.20:
            cutoff_line = self._apply_tone_cutoff_straddle(target, gt_dens, panel1_m, tone_a_mask, style, rng)

        min_ov = max(180, int(h * w * 0.003))
        target_boxes = []
        if p1_tboxes:
            p1_tboxes.sort(key=lambda b: int(tone_a_mask[b[1] : b[3], b[0] : b[2]].sum()), reverse=True)
            if int(tone_a_mask[p1_tboxes[0][1] : p1_tboxes[0][3], p1_tboxes[0][0] : p1_tboxes[0][2]].sum()) >= min_ov:
                target_boxes.append(p1_tboxes[0])
                for ub in p1_tboxes[1:3]:
                    if rng.random() < 0.30 and len(target_boxes) < 2 and int(tone_a_mask[ub[1] : ub[3], ub[0] : ub[2]].sum()) >= min_ov:
                        target_boxes.append(ub)
                    else:
                        self._composite_bubble(target, gt_dens, tone_a_mask, ub, rng, allow_soft_glow=True)

        white_gut_mp = ((panel1_m == 0) & (gt_dens > 250.0)).astype(np.uint8)
        if cutoff_line is not None and rng.random() < 0.75:
            mask_neg = self._punch_recoverable_cutoff_bubble(tone_a_mask, cutoff_line, gt_dens, rng)
        else:
            mask_neg = (
                self._sloppy_human_mask_from_boxes(target_boxes, tone_a_mask, rng, allow_gutter_spill=False, gutter_mask=white_gut_mp)
                if (target_boxes and rng.random() < 0.78)
                else np.zeros((h, w), dtype=np.uint8)
            )
        if int(mask_neg.sum()) < min_ov or not self._is_mask_recoverable(mask_neg, tone_a_mask, gt_dens, cutoff_line=cutoff_line):
            mask_neg = punch_hole_fn(tone_a_mask, rng, hard_mode=hard_mode, gt_dens=gt_dens, cutoff_line=cutoff_line)

        mask_pos = self._sample_decoupled_human_pos(tone_a_mask, gt_dens, mask_neg, rng, sample_pos_fn, allow_zero_prob=0.42)
        tag = f"mp{len(others)+1}_{style['walk_tag']}_{'1m' if mask_pos.sum() == 0 else '2m'}"
        img_in, target, gt_dens, tag = self._apply_effects_and_hint_lines(
            target, gt_dens, panel1_m, tone_a_mask, mask_neg, mask_pos, style, rng, draw_lines_fn, tag,
        )
        return img_in, mask_neg, mask_pos, target, gt_dens, tag
