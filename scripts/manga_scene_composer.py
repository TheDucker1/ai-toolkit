"""On-the-Fly Statistical & Parametric Manga Scene Composer (zero fixed raster sprites!).

Loads ONLY pure statistical distributions & layout geometry from `output/manga_composition_bank/`:
  - `stats_model.json`: K=16 GMM style archetypes fitted on 23,552 real panels across 154 series
    (24x24 empirical spatial priors for bubbles, ink, tone + empirical multi-bubble catalogs).
  - `layout_bank.npz`: 2,052 real multi-panel page layouts (normalized frames + nested text boxes).

Every speech bubble, organic Bézier character/foreground, dynamic slanted/inset/overlapping panel
layout, and tapered manga effect is synthesized FRESH ON THE FLY at native resolution (cs, cs)
with sub-pixel anti-aliasing (`cv2.LINE_AA`) — zero `INTER_NEAREST` blockiness and zero sprite overfit!

Effect contract (airtight, zero contradiction):
  - Blank-hole mode (60%, user wants REMOVE): effects/ink are masked strictly OUTSIDE `mask_neg`,
    so `img_in = 255` inside `mask_neg` always maps to pure continuous screentone.
  - Hint-line mode (40%, user wants KEEP): drafted contours AND/OR black ink effects (speedlines,
    shūchūsen, hatching) crossing `mask_neg` appear in BOTH `img_in` (on white) AND `target`.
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
# Smooth Anti-Aliased Parametric Drawing Primitives (Native Resolution)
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
    lw = rng.randint(2, 3) if bold else 1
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
    cs: int,
    box_px: tuple[int, int, int, int],
    rng: random.Random,
    allow_soft_glow: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a fresh anti-aliased manga speech bubble directly at native canvas coords (cs, cs)."""
    x1, y1, x2, y2 = box_px
    bw, bh = max(18, x2 - x1), max(20, y2 - y1)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    rx, ry = max(9, bw // 2), max(10, bh // 2)

    gray = np.full((cs, cs), 255, dtype=np.uint8)
    alpha = np.zeros((cs, cs), dtype=np.uint8)
    kinds = ["oval_tail", "double_merged", "cloud_thought", "spiky_shout", "narration_box", "wavy_nervous", "soft_glow"]
    weights = [0.32, 0.14, 0.11, 0.14, 0.13, 0.08, 0.08 if allow_soft_glow else 0.0]
    kind = rng.choices(kinds, weights=weights)[0]

    if kind == "oval_tail":
        t = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
        exp = rng.uniform(1.75, 2.55)
        xs = cx + rx * np.sign(np.cos(t)) * (np.abs(np.cos(t)) ** (2.0 / exp))
        ys = cy + ry * np.sign(np.sin(t)) * (np.abs(np.sin(t)) ** (2.0 / exp))
        poly = np.stack([xs, ys], axis=1).round().astype(np.int32)
        cv2.fillPoly(alpha, [poly], 255, lineType=cv2.LINE_AA)
        if rng.random() < 0.72:
            # Smooth curved speech tail aiming toward panel interior
            tx_dir = -1 if cx > cs // 2 else 1
            ty_dir = 1 if cy < cs // 2 else -1
            p_a = (cx + tx_dir * int(rx * 0.25), cy + ty_dir * int(ry * 0.65))
            p_b = (cx + tx_dir * int(rx * 0.60), cy + ty_dir * int(ry * 0.48))
            tip = (
                max(2, min(cs - 3, cx + tx_dir * (rx + rng.randint(10, 26)))),
                max(2, min(cs - 3, cy + ty_dir * (ry + rng.randint(8, 22)))),
            )
            m1 = ((p_a[0] + tip[0]) // 2 + rng.randint(-5, 5), (p_a[1] + tip[1]) // 2 + rng.randint(-5, 5))
            m2 = ((p_b[0] + tip[0]) // 2 + rng.randint(-5, 5), (p_b[1] + tip[1]) // 2 + rng.randint(-5, 5))
            tail = np.array(_quad_bezier(p_a, m1, tip, 8) + _quad_bezier(tip, m2, p_b, 8), dtype=np.int32)
            cv2.fillPoly(alpha, [tail], 255, lineType=cv2.LINE_AA)
        cnts, _ = cv2.findContours((alpha > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lw = rng.randint(1, 3)
        cv2.drawContours(gray, cnts, -1, 0, lw, lineType=cv2.LINE_AA)
        cv2.drawContours(alpha, cnts, -1, 255, lw, lineType=cv2.LINE_AA)
    elif kind == "double_merged":
        ox = int(rx * rng.uniform(0.30, 0.55)) * rng.choice([-1, 1])
        oy = int(ry * rng.uniform(0.25, 0.50)) * rng.choice([-1, 1])
        cv2.ellipse(alpha, (cx - ox // 2, cy - oy // 2), (max(8, int(rx * 0.78)), max(8, int(ry * 0.78))), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
        cv2.ellipse(alpha, (cx + ox // 2, cy + oy // 2), (max(8, int(rx * 0.65)), max(8, int(ry * 0.65))), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
        cnts, _ = cv2.findContours((alpha > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lw = rng.randint(1, 3)
        cv2.drawContours(gray, cnts, -1, 0, lw, lineType=cv2.LINE_AA)
        cv2.drawContours(alpha, cnts, -1, 255, lw, lineType=cv2.LINE_AA)
    elif kind == "cloud_thought":
        cv2.ellipse(alpha, (cx, cy), (max(6, int(rx * 0.78)), max(6, int(ry * 0.78))), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
        n_l = rng.randint(9, 15)
        for k in range(n_l):
            a = 2.0 * math.pi * k / n_l + rng.uniform(-0.14, 0.14)
            lx, ly = int(cx + math.cos(a) * rx * 0.75), int(cy + math.sin(a) * ry * 0.75)
            cv2.circle(alpha, (lx, ly), max(5, int(min(rx, ry) * rng.uniform(0.28, 0.45))), 255, -1, lineType=cv2.LINE_AA)
        cnts, _ = cv2.findContours((alpha > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(gray, cnts, -1, 0, 2, lineType=cv2.LINE_AA)
        cv2.drawContours(alpha, cnts, -1, 255, 2, lineType=cv2.LINE_AA)
        dx = -1 if cx > cs // 2 else 1
        for rr, off in ((5, 1.05), (3, 1.25)):
            tx, ty = max(rr, min(cs - rr - 1, cx + dx * int(rx * off * 0.55))), max(rr, min(cs - rr - 1, cy + int(ry * off)))
            cv2.circle(alpha, (tx, ty), rr, 255, -1, lineType=cv2.LINE_AA)
            cv2.circle(gray, (tx, ty), rr, 0, 1, lineType=cv2.LINE_AA)
    elif kind == "spiky_shout":
        n_sp = rng.randint(14, 24)
        pts = []
        for k in range(n_sp * 2):
            a = math.pi * k / n_sp + rng.uniform(-0.07, 0.07)
            sr = rng.uniform(0.98, 1.28) if k % 2 == 0 else rng.uniform(0.60, 0.80)
            pts.append([int(cx + math.cos(a) * rx * sr), int(cy + math.sin(a) * ry * sr)])
        poly = np.array(pts, dtype=np.int32)
        cv2.fillPoly(alpha, [poly], 255, lineType=cv2.LINE_AA)
        lw = rng.randint(1, 3)
        cv2.polylines(gray, [poly], True, 0, lw, lineType=cv2.LINE_AA)
        cv2.polylines(alpha, [poly], True, 255, lw, lineType=cv2.LINE_AA)
    elif kind == "narration_box":
        if rng.random() < 0.45:
            sh = rng.randint(3, 5)
            cv2.rectangle(alpha, (x1 + sh, y1 + sh), (min(cs - 1, x2 + sh), min(cs - 1, y2 + sh)), 255, -1)
            cv2.rectangle(gray, (x1 + sh, y1 + sh), (min(cs - 1, x2 + sh), min(cs - 1, y2 + sh)), 0, -1)
        cv2.rectangle(alpha, (x1, y1), (x2, y2), 255, -1)
        cv2.rectangle(gray, (x1, y1), (x2, y2), 255, -1)
        cv2.rectangle(gray, (x1, y1), (x2, y2), 0, rng.randint(1, 3))
        if rng.random() < 0.40 and bw > 24 and bh > 24:
            cv2.rectangle(gray, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), 0, 1)
    elif kind == "wavy_nervous":
        t = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
        nw = rng.randint(10, 18)
        wob = 1.0 + 0.08 * np.sin(nw * t + rng.uniform(0, 6.28)) + 0.04 * np.cos((nw + 5) * t)
        poly = np.stack([cx + rx * wob * np.cos(t), cy + ry * wob * np.sin(t)], axis=1).round().astype(np.int32)
        cv2.fillPoly(alpha, [poly], 255, lineType=cv2.LINE_AA)
        cv2.polylines(gray, [poly], True, 0, rng.randint(1, 2), lineType=cv2.LINE_AA)
        cv2.polylines(alpha, [poly], True, 255, 2, lineType=cv2.LINE_AA)
    else:
        cv2.ellipse(alpha, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
        alpha = cv2.GaussianBlur(alpha, (0, 0), rng.uniform(4.0, 9.0))

    # Populate interior with crisp native-resolution vertical manga glyphs
    inner = cv2.erode((alpha > 180).astype(np.uint8), np.ones((7, 7), np.uint8))
    ys, xs = np.where(inner > 0)
    if len(ys) > 40:
        ix0, ix1, iy0, iy1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        g_sz = max(5, min(11, min(ix1 - ix0, iy1 - iy0) // 3))
        col_step = g_sz + rng.randint(2, 4)
        n_cols = max(1, min(5, (ix1 - ix0) // max(1, col_step)))
        bold = (kind in ("spiky_shout", "soft_glow")) or (rng.random() < 0.25)
        sx = (ix0 + ix1) // 2 + ((n_cols - 1) * col_step) // 2
        for ci in range(n_cols):
            tx = sx - ci * col_step
            yc = iy0 + g_sz // 2 + rng.randint(0, 4)
            ye = iy1 - g_sz // 2
            while yc < ye:
                if 0 <= tx < cs and 0 <= yc < cs and inner[yc, tx] > 0:
                    _draw_pseudo_manga_glyph(gray, tx, yc, g_sz, rng, bold=bold)
                yc += g_sz + rng.randint(1, 3)
        if kind == "soft_glow":
            alpha[gray < 120] = 255
    return gray.astype(np.float32), alpha.astype(np.float32) / 255.0


def _render_character_native(
    cs: int,
    anchor_px: tuple[int, int],
    scale_px: int,
    panel_bbox: tuple[int, int, int, int],
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a completely fresh, anti-aliased Bézier manga foreground silhouette directly at (cs, cs).
    Returns float32 anti-aliased masks in [0, 1]: (fg_alpha, fill_zone_alpha, face_white_alpha, ink_gray[0..255])."""
    fg = np.zeros((cs, cs), dtype=np.uint8)
    fz = np.zeros((cs, cs), dtype=np.uint8)
    fw = np.zeros((cs, cs), dtype=np.uint8)
    ink = np.full((cs, cs), 255, dtype=np.uint8)

    px0, py0, px1, py1 = panel_bbox
    ax, ay = anchor_px
    sz = max(48, scale_px)
    kind = rng.choices(
        ["anime_closeup", "flowing_profile", "crowd_heads", "hand_arm", "draped_garment", "arch_foliage"],
        weights=[0.28, 0.18, 0.14, 0.14, 0.14, 0.12],
    )[0]

    if kind == "anime_closeup":
        cx = max(px0 + 20, min(px1 - 20, ax))
        rh = int(sz * rng.uniform(0.24, 0.34))
        rw = int(rh * rng.uniform(0.84, 1.08))
        cy = min(py1 - int(rh * 0.45), max(py0 + rh + 12, py1 - int(sz * rng.uniform(0.22, 0.42))))
        # Curved shoulders
        sh_pts = np.array([
            [cx - int(rw * 1.9), py1 + 10],
            [cx - int(rw * 1.35), cy + int(rh * 0.82)],
            [cx - int(rw * 0.42), cy + int(rh * 0.62)],
            [cx + int(rw * 0.42), cy + int(rh * 0.62)],
            [cx + int(rw * 1.35), cy + int(rh * 0.82)],
            [cx + int(rw * 1.9), py1 + 10],
        ], dtype=np.int32)
        cv2.fillPoly(fg, [sh_pts], 255, lineType=cv2.LINE_AA)
        cv2.fillPoly(fz, [sh_pts], 255, lineType=cv2.LINE_AA)
        cv2.ellipse(fg, (cx, cy - int(rh * 0.10)), (int(rw * 1.05), int(rh * 0.96)), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
        # Organic curved Bézier hair locks radiating smoothly around crown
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
        # Face cutout + bangs + expressive manga eyes
        face = np.array([
            [cx - int(rw * 0.72), cy - int(rh * 0.10)],
            [cx - int(rw * 0.68), cy + int(rh * 0.46)],
            [cx, cy + int(rh * 0.86)],
            [cx + int(rw * 0.68), cy + int(rh * 0.46)],
            [cx + int(rw * 0.72), cy - int(rh * 0.10)],
        ], dtype=np.int32)
        cv2.fillPoly(fw, [face], 255, lineType=cv2.LINE_AA)
        for _ in range(rng.randint(3, 7)):
            bx = cx + rng.randint(-int(rw * 0.58), int(rw * 0.58))
            bbw = max(3, int(rw * rng.uniform(0.12, 0.24)))
            bl = int(rh * rng.uniform(0.24, 0.56))
            bang = np.array([[bx - bbw, cy - int(rh * 0.22)], [bx + rng.randint(-5, 5), cy - int(rh * 0.10) + bl], [bx + bbw, cy - int(rh * 0.22)]], dtype=np.int32)
            cv2.fillPoly(fw, [bang], 0, lineType=cv2.LINE_AA)
        fw = np.minimum(fw, fg)
        ey = cy + int(rh * 0.28)
        ex_o = max(6, int(rw * 0.30))
        er_x = max(3, int(rw * 0.15))
        for sgn in (-1, 1):
            ex = cx + sgn * ex_o
            cv2.line(ink, (ex - er_x - 2, ey - er_x - 2), (ex + er_x + 2, ey - er_x), 0, 2, lineType=cv2.LINE_AA)
            cv2.ellipse(ink, (ex, ey), (er_x, max(2, int(er_x * 0.65))), 0, 0, 360, 0, 1, lineType=cv2.LINE_AA)
            cv2.circle(ink, (ex, ey), max(1, er_x // 2), 0, -1, lineType=cv2.LINE_AA)
        cv2.line(ink, (cx - max(4, rw // 5), cy + int(rh * 0.62)), (cx + max(4, rw // 5), cy + int(rh * 0.60)), 0, 1, lineType=cv2.LINE_AA)
    elif kind == "flowing_profile":
        side = rng.choice(["left", "right"])
        xb = px0 if side == "left" else px1
        sgn = 1 if side == "left" else -1
        yt = max(py0 + 8, ay - sz // 2)
        reach = int(sz * rng.uniform(0.32, 0.56))
        p0, p1, p2 = (xb, yt), (xb + sgn * int(reach * 1.15), (yt + py1) // 2), (xb + sgn * int(reach * 0.72), py1 + 8)
        pts = [(xb, py1 + 8)] + _quad_bezier(p0, p1, p2, 18)
        cv2.fillPoly(fg, [np.array(pts, dtype=np.int32)], 255, lineType=cv2.LINE_AA)
        for _ in range(rng.randint(5, 9)):
            py = rng.randint(yt, max(yt + 4, py1 - 12))
            px = xb + sgn * int(reach * rng.uniform(0.45, 0.88))
            tip = (px + sgn * rng.randint(12, 34), py + rng.randint(-24, 28))
            c1 = ((px + tip[0]) // 2, py + rng.randint(-12, 12))
            strand = np.array(_quad_bezier((px, py - 6), c1, tip, 8) + _quad_bezier(tip, (c1[0], c1[1] + 5), (px, py + 6), 8), dtype=np.int32)
            cv2.fillPoly(fg, [strand], 255, lineType=cv2.LINE_AA)
        fz[:] = fg
        for _ in range(rng.randint(4, 8)):
            ys_l = rng.randint(yt, max(yt + 4, py1 - 8))
            cv2.polylines(ink, [np.array(_quad_bezier((xb, ys_l), (xb + sgn * reach // 2, ys_l + rng.randint(-20, 20)), (xb + sgn * reach, ys_l + rng.randint(-15, 25)), 10), dtype=np.int32)], False, 0, 1, lineType=cv2.LINE_AA)
    elif kind == "crowd_heads":
        n_h = rng.randint(2, 3)
        pw = max(60, px1 - px0)
        for hi in range(n_h):
            hcx = px0 + int(pw * (hi + 0.5) / n_h) + rng.randint(-14, 14)
            hr = int(sz * rng.uniform(0.12, 0.21))
            hcy = py1 - int(hr * rng.uniform(1.1, 2.2))
            cv2.ellipse(fg, (hcx, hcy), (hr, int(hr * 1.15)), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
            cv2.ellipse(fg, (hcx, py1 + 6), (int(hr * 1.7), int(hr * 1.4)), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
            if rng.random() < 0.65:
                cv2.ellipse(fw, (hcx, hcy + int(hr * 0.14)), (int(hr * 0.66), int(hr * 0.72)), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
        fz[:] = fg
        fw = np.minimum(fw, fg)
    elif kind == "hand_arm":
        side = rng.choice(["bl", "br", "l", "r"])
        p0 = (px0, py1) if side == "bl" else ((px1, py1) if side == "br" else ((px0, (py0 + py1) // 2) if side == "l" else (px1, (py0 + py1) // 2)))
        p2 = (max(px0 + 16, min(px1 - 16, ax)), max(py0 + 16, min(py1 - 16, ay)))
        p1 = ((p0[0] + p2[0]) // 2 + rng.randint(-26, 26), (p0[1] + p2[1]) // 2 + rng.randint(-26, 26))
        spine = _quad_bezier(p0, p1, p2, 14)
        wa = max(16, int(sz * rng.uniform(0.12, 0.22)))
        for j in range(len(spine) - 1):
            cv2.line(fg, spine[j], spine[j + 1], 255, wa, lineType=cv2.LINE_AA)
        cv2.circle(fg, p2, int(wa * 0.65), 255, -1, lineType=cv2.LINE_AA)
        ang0 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
        for fi in range(-1, 3):
            fa = ang0 + fi * 0.25
            ft = (int(p2[0] + math.cos(fa) * wa * 0.95), int(p2[1] + math.sin(fa) * wa * 0.95))
            cv2.line(fg, p2, ft, 255, max(5, wa // 4), lineType=cv2.LINE_AA)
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
            cv2.polylines(ink, [np.array(pts_f, dtype=np.int32)], False, 0, 1, lineType=cv2.LINE_AA)
    else:
        if rng.random() < 0.55:
            xc = px0
            while xc < px1:
                bw = rng.randint(24, max(30, (px1 - px0) // 3))
                bh = rng.randint(28, max(36, int((py1 - py0) * 0.48)))
                xe = min(px1, xc + bw)
                cv2.rectangle(fg, (xc, py1 - bh), (xe, py1 + 4), 255, -1)
                cv2.rectangle(ink, (xc, py1 - bh), (xe, py1 + 4), 0, 2)
                for wy in range(py1 - bh + 8, py1 - 6, 13):
                    for wx in range(xc + 5, xe - 6, 11):
                        cv2.rectangle(ink, (wx, wy), (wx + 5, wy + 7), 0, 1)
                xc = xe + rng.randint(-3, 8)
            fz[:] = fg
        else:
            by0 = py1 - int((py1 - py0) * rng.uniform(0.16, 0.36))
            for _ in range(rng.randint(10, 18)):
                cv2.circle(fg, (rng.randint(px0, px1), rng.randint(by0, py1)), rng.randint(10, 28), 255, -1, lineType=cv2.LINE_AA)
            fz[:] = fg

    cnts, _ = cv2.findContours((fg > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ink, cnts, -1, 0, rng.randint(2, 3), lineType=cv2.LINE_AA)
    return fg.astype(np.float32) / 255.0, fz.astype(np.float32) / 255.0, fw.astype(np.float32) / 255.0, ink.astype(np.float32)


def _render_effect_native(cs: int, rng: random.Random, prefer_ink: bool = False) -> tuple[float, np.ndarray, bool]:
    """Synthesize a fresh anti-aliased manga effect at native resolution (cs, cs).
    Returns (val [0.0=black or 255.0=white], alpha [0..1 float32], is_black_ink: bool)."""
    alpha = np.zeros((cs, cs), dtype=np.uint8)
    kinds = ["tapered_shuchusen", "tapered_motion", "cross_hatch", "dark_vignette", "white_flare", "tone_fade_cloud"]
    w = [0.30, 0.25, 0.22, 0.15, 0.04, 0.04] if prefer_ink else [0.24, 0.20, 0.16, 0.12, 0.16, 0.12]
    kind = rng.choices(kinds, weights=w)[0]

    if kind == "tapered_shuchusen":
        is_ink = rng.random() < 0.78
        val = 0.0 if is_ink else 255.0
        fx, fy = cs * rng.uniform(0.15, 0.85), cs * rng.uniform(0.15, 0.85)
        r_out = cs * 1.45
        for _ in range(rng.randint(32, 76)):
            a = rng.uniform(0.0, 2.0 * math.pi)
            r_in = cs * rng.uniform(0.22, 0.58)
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
            cx, cy = rng.uniform(0, cs), rng.uniform(0, cs)
            L = rng.uniform(cs * 0.25, cs * 0.88)
            wm = rng.uniform(0.7, 2.4)
            poly = np.array([
                [int(cx - ca * L * 0.5), int(cy - sa * L * 0.5)],
                [int(cx + px * wm), int(cy + py * wm)],
                [int(cx + ca * L * 0.5), int(cy + sa * L * 0.5)],
                [int(cx - px * wm), int(cy - py * wm)],
            ], dtype=np.int32)
            cv2.fillPoly(alpha, [poly], 255, lineType=cv2.LINE_AA)
        return val, alpha.astype(np.float32) / 255.0, is_ink
    elif kind == "cross_hatch":
        cx, cy = rng.randint(cs // 5, 4 * cs // 5), rng.randint(cs // 5, 4 * cs // 5)
        rx, ry = rng.randint(cs // 5, cs // 2), rng.randint(cs // 5, cs // 2)
        pm = np.zeros((cs, cs), dtype=np.uint8)
        cv2.ellipse(pm, (cx, cy), (rx, ry), rng.randint(0, 180), 0, 360, 255, -1)
        for _ in range(rng.randint(1, 2)):
            ang = rng.uniform(0.0, math.pi)
            step = rng.randint(4, 8)
            ca, sa = math.cos(ang), math.sin(ang)
            for off in range(-cs, cs * 2, step):
                cv2.line(alpha, (int(off * (-sa) - ca * cs), int(off * ca - sa * cs)), (int(off * (-sa) + ca * cs), int(off * ca + sa * cs)), 255, 1, lineType=cv2.LINE_AA)
        alpha &= pm
        return 0.0, alpha.astype(np.float32) / 255.0, True
    elif kind == "dark_vignette":
        yy, xx = np.mgrid[0:cs, 0:cs].astype(np.float32)
        d = np.minimum(np.minimum(xx, cs - 1 - xx), np.minimum(yy, cs - 1 - yy))
        band = rng.uniform(cs * 0.07, cs * 0.22)
        af = np.clip(1.0 - d / band, 0.0, 1.0) ** 1.7 * rng.uniform(0.55, 0.90)
        for _ in range(rng.randint(18, 40)):
            x0 = rng.randint(0, cs - 1)
            cv2.line(alpha, (x0, 0), (x0 + rng.randint(-5, 5), rng.randint(cs // 10, cs // 3)), 255, rng.randint(1, 2), lineType=cv2.LINE_AA)
        af = np.maximum(af, alpha.astype(np.float32) / 255.0)
        return 0.0, af, True
    elif kind == "tone_fade_cloud":
        cm = np.zeros((cs, cs), dtype=np.uint8)
        cy0 = rng.randint(int(cs * 0.15), int(cs * 0.85))
        for _ in range(rng.randint(5, 12)):
            cv2.circle(cm, (rng.randint(0, cs - 1), max(0, min(cs - 1, cy0 + rng.randint(-cs // 5, cs // 5)))), rng.randint(16, 44), 255, -1)
        af = cv2.GaussianBlur(cm.astype(np.float32) / 255.0, (0, 0), rng.uniform(5.0, 11.0))
        return 255.0, af, False
    else:
        yy, xx = np.mgrid[0:cs, 0:cs].astype(np.float32)
        sub = rng.choice(["sun_flare", "light_beam", "sparkles"])
        if sub == "sun_flare":
            cx, cy = rng.uniform(cs * 0.1, cs * 0.9), rng.uniform(cs * 0.1, cs * 0.9)
            rad = rng.uniform(cs * 0.14, cs * 0.32)
            af = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad))) * rng.uniform(0.55, 0.92)
            for _ in range(rng.randint(4, 8)):
                a = rng.uniform(0.0, math.pi)
                L = rad * rng.uniform(1.2, 2.0)
                cv2.line(alpha, (int(cx - math.cos(a) * L), int(cy - math.sin(a) * L)), (int(cx + math.cos(a) * L), int(cy + math.sin(a) * L)), 240, rng.randint(2, 3), lineType=cv2.LINE_AA)
            af = np.maximum(af, alpha.astype(np.float32) / 255.0)
        elif sub == "light_beam":
            ang = rng.uniform(-0.8, 0.8)
            c0 = rng.uniform(cs * 0.2, cs * 0.8)
            dist = np.abs((xx - c0) * math.cos(ang) + (yy - cs * 0.5) * math.sin(ang))
            af = np.exp(-((dist / rng.uniform(cs * 0.08, cs * 0.20)) ** 2)) * rng.uniform(0.50, 0.88)
        else:
            for _ in range(rng.randint(6, 16)):
                sx, sy = rng.randint(10, cs - 11), rng.randint(10, cs - 11)
                sr = rng.randint(5, 16)
                if rng.random() < 0.55:
                    pts = np.array([[sx, sy - sr], [sx + sr // 4, sy - sr // 4], [sx + sr, sy], [sx + sr // 4, sy + sr // 4], [sx, sy + sr], [sx - sr // 4, sy + sr // 4], [sx - sr, sy], [sx - sr // 4, sy - sr // 4]], dtype=np.int32)
                    cv2.fillPoly(alpha, [pts], 255, lineType=cv2.LINE_AA)
                else:
                    cv2.circle(alpha, (sx, sy), max(2, sr // 2), rng.randint(150, 255), -1, lineType=cv2.LINE_AA)
            af = cv2.GaussianBlur(alpha.astype(np.float32) / 255.0, (3, 3), 0.6)
        return 255.0, af, False


# ---------------------------------------------------------------------------
# Dynamic Real-Manga Panel Layout Synthesizer (Slanted, Inset, Overlapping, Broken)
# ---------------------------------------------------------------------------
def _poly_mask(cs: int, poly: np.ndarray) -> np.ndarray:
    m = np.zeros((cs, cs), dtype=np.uint8)
    cv2.fillPoly(m, [poly.astype(np.int32)], 1)
    return m


def _draw_panel_border(target: np.ndarray, gt_dens: np.ndarray, mask: np.ndarray, bw: int, rng: random.Random, open_sides: int = 0) -> np.ndarray:
    """Draw crisp black panel border (optionally leaving 1-2 sides open/bleed as measured in real manga)."""
    cs = target.shape[0]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bm = np.zeros((cs, cs), dtype=np.uint8)
    cv2.drawContours(bm, cnts, -1, 1, bw)
    # Remove borders lying flush against crop edges when simulating bleed/open sides
    if open_sides > 0:
        for side in rng.sample(["top", "bottom", "left", "right"], min(open_sides, 4)):
            if side == "top": bm[: bw + 2, :] = 0
            elif side == "bottom": bm[cs - bw - 2 :, :] = 0
            elif side == "left": bm[:, : bw + 2] = 0
            else: bm[:, cs - bw - 2 :] = 0
    target[bm > 0] = 0.0
    gt_dens[bm > 0] = 0.0
    return bm


def _make_slanted_multipanel_masks(cs: int, rng: random.Random) -> tuple[np.ndarray, list[np.ndarray], float]:
    """Generate dynamic slanted/trapezoidal/diagonal/inset manga panel polygons!
    Angle distribution calibrated to mangads_flat Hough analysis (p25=6.9d, p50=11.2d, p75=18.9d).
    Returns (primary_panel_mask, list_of_neighbor_panel_masks, gutter_color)."""
    gutter_col = 0.0 if rng.random() < 0.08 else 255.0  # 8% dramatic black-gutter flashbacks!
    gut = rng.randint(5, 22)
    yy, xx = np.mgrid[0:cs, 0:cs].astype(np.float32)
    topo = rng.choices(
        ["slanted_split_2", "slanted_grid_3", "inset_over_bleed", "diagonal_action_wedge", "staggered_t_split"],
        weights=[0.24, 0.24, 0.22, 0.16, 0.14],
    )[0]

    if topo == "slanted_split_2":
        # One angled gutter cutting across at 6..26 deg off horizontal or vertical!
        base_ang = rng.choice([0.0, math.pi / 2.0])
        ang = base_ang + math.radians(rng.uniform(6.0, 26.0) * rng.choice([-1, 1]))
        off = rng.uniform(-cs * 0.14, cs * 0.18)
        proj = (xx - cs * 0.5) * math.cos(ang) + (yy - cs * 0.5) * math.sin(ang) - off
        p1 = (proj < -gut * 0.5).astype(np.uint8)
        p2 = (proj > gut * 0.5).astype(np.uint8)
        if rng.random() < 0.5:
            p1, p2 = p2, p1
        return p1, [p2], gutter_col

    elif topo == "slanted_grid_3":
        # Main slanted cut + second slanted/orthogonal sub-cut creating 3 dynamic trapezoidal panels!
        a1 = rng.choice([0.0, math.pi / 2.0]) + math.radians(rng.uniform(5.0, 22.0) * rng.choice([-1, 1]))
        o1 = rng.uniform(-cs * 0.10, cs * 0.14)
        proj1 = (xx - cs * 0.5) * math.cos(a1) + (yy - cs * 0.5) * math.sin(a1) - o1
        a2 = a1 + math.pi / 2.0 + math.radians(rng.uniform(-16.0, 16.0))
        o2 = rng.uniform(-cs * 0.12, cs * 0.12)
        proj2 = (xx - cs * 0.5) * math.cos(a2) + (yy - cs * 0.5) * math.sin(a2) - o2
        p_big = (proj1 < -gut * 0.5).astype(np.uint8)
        p_s1 = ((proj1 > gut * 0.5) & (proj2 < -gut * 0.5)).astype(np.uint8)
        p_s2 = ((proj1 > gut * 0.5) & (proj2 > gut * 0.5)).astype(np.uint8)
        if rng.random() < 0.25 and int(p_s1.sum()) > int(cs * cs * 0.24):
            return p_s1, [p_big, p_s2], gutter_col
        return p_big, [p_s1, p_s2], gutter_col

    elif topo == "inset_over_bleed":
        # Full-bleed/framed background panel with 1-2 floating bordered inset reaction panels on top!
        p_bg = np.ones((cs, cs), dtype=np.uint8)
        insets = []
        for _ in range(rng.randint(1, 2)):
            iw = rng.randint(int(cs * 0.26), int(cs * 0.44))
            ih = rng.randint(int(cs * 0.26), int(cs * 0.48))
            ix = rng.randint(6, max(8, cs - iw - 6))
            iy = rng.randint(6, max(8, cs - ih - 6))
            # Optional slight trapezoidal tilt on inset panel!
            tilt = rng.randint(-12, 12) if rng.random() < 0.45 else 0
            poly = np.array([[ix + max(0, tilt), iy], [ix + iw, iy], [ix + iw + min(0, tilt), iy + ih], [ix, iy + ih]], dtype=np.int32)
            ins_m = _poly_mask(cs, poly)
            # Clear white/black halo margin around inset panel from p_bg
            halo = cv2.dilate(ins_m, np.ones((gut, gut), np.uint8))
            p_bg &= (1 - halo)
            insets.append(ins_m)
        return p_bg, insets, gutter_col

    elif topo == "diagonal_action_wedge":
        # Dramatic action Z-cut / sharp diagonal wedge panels (18..36 deg)!
        ang = math.radians(rng.uniform(18.0, 36.0) * rng.choice([-1, 1])) + rng.choice([0.0, math.pi / 2.0])
        proj = (xx - cs * 0.5) * math.cos(ang) + (yy - cs * 0.5) * math.sin(ang)
        c1 = rng.uniform(-cs * 0.30, -cs * 0.12)
        c2 = rng.uniform(cs * 0.12, cs * 0.30)
        p_mid = ((proj > c1 + gut * 0.5) & (proj < c2 - gut * 0.5)).astype(np.uint8)
        p_l = (proj < c1 - gut * 0.5).astype(np.uint8)
        p_r = (proj > c2 + gut * 0.5).astype(np.uint8)
        cands = [(int(m.sum()), idx, m) for idx, m in enumerate([p_mid, p_l, p_r])]
        cands.sort(reverse=True)
        prim = cands[0][2]
        others = [c[2] for c in cands[1:] if c[0] > 800]
        return prim, others, gutter_col

    else:
        # Staggered T-split with outer page margins on 1-2 sides + slanted inner divider
        ml = rng.randint(10, 26) if rng.random() < 0.7 else 0
        mt = rng.randint(10, 26) if rng.random() < 0.7 else 0
        mr = rng.randint(10, 26) if rng.random() < 0.7 else 0
        mb = rng.randint(10, 26) if rng.random() < 0.5 else 0
        outer_in = np.zeros((cs, cs), dtype=np.uint8)
        outer_in[mt : cs - mb, ml : cs - mr] = 1
        cy = rng.randint(int(cs * 0.38), int(cs * 0.62))
        tilt = math.radians(rng.uniform(-12.0, 12.0))
        split_y = (yy - cy) * math.cos(tilt) + (xx - cs * 0.5) * math.sin(tilt)
        p_top = (outer_in & (split_y < -gut * 0.5)).astype(np.uint8)
        cx = rng.randint(int(cs * 0.35), int(cs * 0.65))
        p_bl = (outer_in & (split_y > gut * 0.5) & (xx < cx - gut * 0.5)).astype(np.uint8)
        p_br = (outer_in & (split_y > gut * 0.5) & (xx > cx + gut * 0.5)).astype(np.uint8)
        return p_top, [p_bl, p_br], gutter_col


# ---------------------------------------------------------------------------
# Main Statistical On-the-Fly Composer
# ---------------------------------------------------------------------------
class StatisticalMangaSceneComposer:
    """100% on-the-fly statistical/parametric manga scene composer (zero fixed raster sprites!)."""

    def __init__(self, bank_dir: str | Path):
        self.bank_dir = Path(bank_dir)
        stats_p = self.bank_dir / "stats_model.json"
        if not stats_p.exists():
            raise FileNotFoundError(f"stats_model.json not found in {self.bank_dir}. Run scripts/build_manga_bank.py first.")
        self.stats = json.loads(stats_p.read_text(encoding="utf-8"))
        self.styles = self.stats["styles"]
        raw_w = [max(0.015, float(s["weight"])) ** 0.60 for s in self.styles]
        s_sum = sum(raw_w)
        self.style_weights = [w / s_sum for w in raw_w]
        self.style_ink_hms = [np.asarray(s["ink_hm"], dtype=np.float32) for s in self.styles]
        self.style_bub_hms = [np.asarray(s["bub_hm"], dtype=np.float32) for s in self.styles]

        lb_p = self.bank_dir / "layout_bank.npz"
        if lb_p.exists():
            lb = np.load(lb_p)
            self.l_frames = lb["frames"]
            self.l_foff = lb["frame_offsets"]
            self.l_texts = lb["texts"]
            self.l_toff = lb["text_offsets"]
            self.n_layouts = len(self.l_foff) - 1
        else:
            self.n_layouts = 0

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
        cs = target.shape[0]
        g, a = _render_bubble_native(cs, box_px, rng, allow_soft_glow=allow_soft_glow)
        occ = a > 0.35
        if int((tone_mask & (~occ)).sum()) < int(cs * cs * 0.14):
            return
        target[:] = target * (1.0 - a) + g * a
        gt_dens[:] = gt_dens * (1.0 - a) + 255.0 * a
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
        cs = target.shape[0]
        ys_p, xs_p = np.where(panel_mask > 0)
        if len(ys_p) < 400:
            return
        px0, py0, px1, py1 = int(xs_p.min()), int(ys_p.min()), int(xs_p.max()), int(ys_p.max())
        pw, ph = max(40, px1 - px0), max(40, py1 - py0)

        u, v = self._sample_hm_point(self.style_ink_hms[style["id"]], rng)
        ax, ay = int(px0 + u * pw), int(py0 + v * ph)
        b_med = style["black_q"][2]
        sc = int(min(pw, ph) * (rng.uniform(0.58, 1.08) if b_med > 0.14 else rng.uniform(0.45, 0.88)))

        fg_a, fz_a, fw_a, ink_g = _render_character_native(cs, (ax, ay), sc, (px0, py0, px1, py1), rng)
        # Allow character to break OUT across the panel border 18% of the time (real manga pop-out!)
        clip_m = np.ones((cs, cs), dtype=np.float32) if (allow_frame_break and rng.random() < 0.18) else panel_mask.astype(np.float32)
        fg_a = fg_a * clip_m
        fz_a = fz_a * clip_m
        fw_a = fw_a * clip_m
        fg_b = fg_a > 0.35

        if int((tone_mask & (~fg_b)).sum()) < max(1400, int(panel_mask.sum() * 0.22)):
            return

        # Smooth anti-aliased white manga rim/halo (70%!)
        if rng.random() < 0.70:
            rim_w = rng.randint(3, 10)
            fg_u8 = (fg_a > 0.5).astype(np.uint8)
            dil = cv2.dilate(fg_u8, np.ones((rim_w * 2 + 1, rim_w * 2 + 1), np.uint8))
            rim_a = cv2.GaussianBlur(dil.astype(np.float32), (3, 3), 0.7) * (1.0 - fg_a) * clip_m
            target[:] = target * (1.0 - rim_a) + 255.0 * rim_a
            gt_dens[:] = gt_dens * (1.0 - rim_a) + 255.0 * rim_a
            tone_mask[rim_a > 0.25] = 0

        # Pick foreground fill conditioned on style's black_q
        fill_roll = rng.random()
        p_black = min(0.68, 0.30 + b_med * 1.4)
        fg_col = np.zeros((cs, cs), dtype=np.float32)
        fg_dens = np.zeros((cs, cs), dtype=np.float32)
        if fill_roll < p_black:
            if (fz_a > 0.5).any() and rng.random() < 0.40:
                ct, cd = s_gen.sample_field_with_density(cs, cs, rng)
                fg_col = fg_col * (1.0 - fz_a) + ct * fz_a
                fg_dens = fg_dens * (1.0 - fz_a) + cd * fz_a
            fg_col = fg_col * (1.0 - fw_a) + 255.0 * fw_a
            fg_dens = fg_dens * (1.0 - fw_a) + 255.0 * fw_a
        elif fill_roll < p_black + 0.24:
            fg_col[:] = 255.0
            fg_dens[:] = 255.0
        else:
            ct, cd = s_gen.sample_field_with_density(cs, cs, rng)
            fg_col = ct * (1.0 - fw_a) + 255.0 * fw_a
            fg_dens = cd * (1.0 - fw_a) + 255.0 * fw_a

        # Apply crisp anti-aliased ink lines onto foreground layer
        fg_col = np.minimum(fg_col, ink_g)
        fg_dens = np.where(ink_g < 120.0, 0.0, fg_dens)

        target[:] = target * (1.0 - fg_a) + fg_col * fg_a
        gt_dens[:] = gt_dens * (1.0 - fg_a) + fg_dens * fg_a
        tone_mask[fg_a > 0.25] = 0

    def _sloppy_human_mask_from_boxes(
        self,
        boxes_px: list[tuple[int, int, int, int]],
        tone_mask: np.ndarray,
        rng: random.Random,
    ) -> np.ndarray:
        cs = tone_mask.shape[0]
        m = np.zeros((cs, cs), dtype=np.uint8)
        for x1, y1, x2, y2 in boxes_px:
            bw, bh = max(14, x2 - x1), max(14, y2 - y1)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            sp_x = int(bw * rng.uniform(0.08, 0.35)) + rng.randint(2, 10)
            sp_y = int(bh * rng.uniform(0.08, 0.30)) + rng.randint(2, 10)
            if rng.random() < 0.65:
                cv2.ellipse(m, (cx, cy), (bw // 2 + sp_x, bh // 2 + sp_y), rng.randint(-10, 10), 0, 360, 1, -1)
            else:
                cv2.rectangle(m, (max(0, x1 - sp_x), max(0, y1 - sp_y)), (min(cs - 1, x2 + sp_x), min(cs - 1, y2 + sp_y)), 1, -1)
            if rng.random() < 0.65:
                for _ in range(rng.randint(1, 2)):
                    lx = max(0, min(cs - 1, cx + rng.randint(-bw // 2, bw // 2)))
                    ly = max(0, min(cs - 1, cy + rng.randint(-bh // 2, bh // 2)))
                    cv2.ellipse(m, (lx, ly), (max(12, int(bw * rng.uniform(0.30, 0.65))), max(12, int(bh * rng.uniform(0.28, 0.60)))), rng.randint(0, 180), 0, 360, 1, -1)
            if x1 < 22: m[max(0, y1 - sp_y) : min(cs, y2 + sp_y), 0:cx] = 1
            if x2 > cs - 22: m[max(0, y1 - sp_y) : min(cs, y2 + sp_y), cx:cs] = 1
            if y1 < 22: m[0:cy, max(0, x1 - sp_x) : min(cs, x2 + sp_x)] = 1
            if y2 > cs - 22: m[cy:cs, max(0, x1 - sp_x) : min(cs, x2 + sp_x)] = 1
        if rng.random() < 0.60:
            m = (cv2.GaussianBlur(m.astype(np.float32), (13, 13), 0) > 0.38).astype(np.uint8)
        out = (m & (tone_mask > 0)).astype(np.uint8)
        t_area = max(1, int(tone_mask.sum()))
        if int(out.sum()) > int(t_area * 0.72):
            er = (cv2.erode(out, np.ones((15, 15), np.uint8)) & (tone_mask > 0)).astype(np.uint8)
            if int(er.sum()) >= 128:
                out = er
        return out

    def _sample_opposite_human_pos(
        self,
        tone_mask: np.ndarray,
        mask_neg: np.ndarray,
        rng: random.Random,
        sample_pos_fn: Callable,
        allow_zero_prob: float = 0.38,
    ) -> np.ndarray:
        avail = ((tone_mask > 0) & (mask_neg == 0)).astype(np.uint8)
        if int(avail.sum()) < 200 or rng.random() < allow_zero_prob:
            return np.zeros_like(tone_mask)
        if rng.random() < 0.50 and int(mask_neg.sum()) > 32:
            ys_n, xs_n = np.where(mask_neg > 0)
            ny, nx = float(ys_n.mean()), float(xs_n.mean())
            ys_a, xs_a = np.where(avail > 0)
            dist = (ys_a - ny) ** 2 + (xs_a - nx) ** 2
            far_m = np.zeros_like(avail)
            keep = dist >= float(np.median(dist)) * 0.85
            far_m[ys_a[keep], xs_a[keep]] = 1
            if int(far_m.sum()) >= 600:
                return sample_pos_fn(far_m, mask_neg, rng, force_active=True, allow_zero_prob=0.0)
        return sample_pos_fn(avail, mask_neg, rng, force_active=True, allow_zero_prob=0.0)

    def _apply_effects_and_hint_lines(
        self,
        target: np.ndarray,
        gt_dens: np.ndarray,
        panel_mask: np.ndarray,
        tone_a_mask: np.ndarray,
        mask_neg: np.ndarray,
        style: dict,
        rng: random.Random,
        draw_lines_fn: Callable,
        scan_fn: Callable,
        tag: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Airtight effect & hint-line contract:
          - Blank mode (60%): effects sit STRICTLY OUTSIDE mask_neg (never hallucinated inside a white hole!).
          - Hint-line mode (40%): drafted lines AND/OR black ink effects crossing mask_neg are KEPT in both img_in & target!"""
        cs = target.shape[0]
        is_hint_mode = rng.random() < 0.40
        e_med = style["edge_q"][2]
        b_med = style["black_q"][2]
        eff_prob = 0.58 if (e_med > 0.16 or b_med > 0.18 or float(style["bleed_prob"]) > 0.55) else 0.28

        hint_ink = np.full((cs, cs), 255.0, dtype=np.float32)
        if rng.random() < eff_prob:
            val, alp, is_ink = _render_effect_native(cs, rng, prefer_ink=(b_med > 0.18 or is_hint_mode))
            alp = alp * (panel_mask > 0).astype(np.float32) * rng.uniform(0.65, 1.0)
            if is_hint_mode and is_ink:
                # Black ink effect (speedlines/shuchusen/hatching) allowed to cross mask_neg AND preserved as hint!
                target[:] = target * (1.0 - alp) + val * alp
                gt_dens[:] = gt_dens * (1.0 - alp) + val * alp
                hint_ink = np.minimum(hint_ink, 255.0 * (1.0 - alp))
            else:
                # Blank-hole mode or white flare/cloud: strictly OUTSIDE mask_neg!
                alp_out = alp * (mask_neg == 0).astype(np.float32)
                target[:] = target * (1.0 - alp_out) + val * alp_out
                gt_dens[:] = gt_dens * (1.0 - alp_out) + val * alp_out

        if rng.random() < 0.30:
            target = scan_fn(target, rng)

        if is_hint_mode:
            # Add drafted Bézier ink contours clipped to active panel (unless heavy ink effect already hints mask_neg)
            if float((hint_ink[mask_neg > 0] < 180.0).mean()) < 0.015 or rng.random() < 0.65:
                lines = draw_lines_fn(cs, cs, rng).astype(np.float32)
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
    # Mode A: 16-Style Statistical Single/Framed Panel
    # ------------------------------------------------------------------
    def compose_style_panel(
        self,
        cs: int,
        s_gen,
        rng: random.Random,
        hard_mode: bool,
        punch_hole_fn: Callable,
        sample_pos_fn: Callable,
        frame_fn: Callable,
        draw_lines_fn: Callable,
        scan_fn: Callable,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        style = rng.choices(self.styles, weights=self.style_weights)[0]
        sid = style["id"]
        tone_a, dens_a = s_gen.sample_field_with_density(cs, cs, rng)
        target = tone_a.copy()
        gt_dens = dens_a.copy()
        tone_a_mask = np.ones((cs, cs), dtype=np.uint8)

        if rng.random() > float(style["bleed_prob"]) * 0.80:
            frame_fn(target, gt_dens, tone_a_mask, s_gen, rng)
        panel_mask = tone_a_mask.copy()

        # Optional 2nd background tone zone on rich/multi-tone styles
        if rng.random() < (0.36 if (style["tone_q"][2] > 0.34 or float(style.get("tone_std_mean", 0.5)) > 0.55) else 0.16):
            tone_b, dens_b = s_gen.sample_field_with_density(cs, cs, rng)
            yy, xx = np.mgrid[0:cs, 0:cs].astype(np.float32)
            th = rng.uniform(0.0, math.pi)
            cut = rng.uniform(-cs * 0.22, cs * 0.22)
            bg_b = (((xx - cs * 0.5) * math.cos(th) + (yy - cs * 0.5) * math.sin(th)) > cut) & (panel_mask > 0)
            if int((tone_a_mask & (~bg_b)).sum()) > int(panel_mask.sum() * 0.45):
                target[bg_b] = tone_b[bg_b]
                gt_dens[bg_b] = dens_b[bg_b]
                tone_a_mask[bg_b] = 0

        # Fresh on-the-fly anti-aliased character(s) guided by style's ink prior
        b_med = style["black_q"][2]
        n_chars = rng.choices([0, 1, 2], weights=[0.16, 0.56, 0.28] if b_med > 0.14 else [0.30, 0.55, 0.15])[0]
        for _ in range(n_chars):
            self._composite_character(target, gt_dens, tone_a_mask, panel_mask, style, s_gen, rng, allow_frame_break=True)

        # Real empirical bubble slots from style's bubble_catalog
        ys_p, xs_p = np.where(panel_mask > 0)
        py0, py1, px0, px1 = (int(ys_p.min()), int(ys_p.max()), int(xs_p.min()), int(xs_p.max())) if len(ys_p) > 0 else (0, cs - 1, 0, cs - 1)
        pw, ph = max(32, px1 - px0), max(32, py1 - py0)

        cat = style["bubble_catalog"]
        target_boxes, untouched_boxes = [], []
        if cat and rng.random() < 0.78:
            px_boxes = []
            for bx1, by1, bx2, by2 in rng.choice(cat):
                x1, y1 = px0 + int(bx1 * pw), py0 + int(by1 * ph)
                x2, y2 = px0 + int(bx2 * pw), py0 + int(by2 * ph)
                if (x2 - x1) >= 18 and (y2 - y1) >= 20:
                    px_boxes.append((x1, y1, x2, y2))
            if px_boxes:
                scored = sorted([(int(tone_a_mask[b[1] : b[3], b[0] : b[2]].sum()), b) for b in px_boxes], key=lambda t: t[0], reverse=True)
                if scored[0][0] >= 200:
                    target_boxes.append(scored[0][1])
                    for ov, b in scored[1:]:
                        if rng.random() < 0.22 and ov >= 250 and len(target_boxes) < 2:
                            target_boxes.append(b)
                        else:
                            untouched_boxes.append(b)

        for ub in untouched_boxes[:2]:
            # 12% frame-breaking untouched bubble crossing slightly across panel border!
            if rng.random() < 0.12:
                ux1, uy1, ux2, uy2 = ub
                ub = (max(0, ux1 - 12), max(0, uy1 - 12), min(cs, ux2 + 12), min(cs, uy2 + 12))
            self._composite_bubble(target, gt_dens, tone_a_mask, ub, rng, allow_soft_glow=True)

        mask_neg = self._sloppy_human_mask_from_boxes(target_boxes, tone_a_mask, rng) if (target_boxes and rng.random() < 0.75) else np.zeros((cs, cs), dtype=np.uint8)
        if int(mask_neg.sum()) < 220:
            mask_neg = punch_hole_fn(tone_a_mask, rng, hard_mode=hard_mode)

        mask_pos = self._sample_opposite_human_pos(tone_a_mask, mask_neg, rng, sample_pos_fn, allow_zero_prob=0.38)
        tag = f"stat_S{sid}_{'1m' if mask_pos.sum() == 0 else '2m'}"
        img_in, target, gt_dens, tag = self._apply_effects_and_hint_lines(
            target, gt_dens, panel_mask, tone_a_mask, mask_neg, style, rng, draw_lines_fn, scan_fn, tag,
        )
        return img_in, mask_neg, mask_pos, target, gt_dens, tag

    # ------------------------------------------------------------------
    # Mode B: Dynamic Real Multi-Panel Layouts (Slanted / Inset / Wedge / Real Bank)
    # ------------------------------------------------------------------
    def compose_dynamic_multipanel(
        self,
        cs: int,
        s_gen,
        rng: random.Random,
        hard_mode: bool,
        punch_hole_fn: Callable,
        sample_pos_fn: Callable,
        draw_lines_fn: Callable,
        scan_fn: Callable,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        style = rng.choices(self.styles, weights=self.style_weights)[0]
        bw = rng.randint(2, 5)
        p1_tboxes: list[tuple[int, int, int, int]] = []
        neighbor_tboxes: list[tuple[int, int, int, int]] = []
        gutter_col = 255.0

        # 65% dynamic slanted / inset / overlapping / diagonal wedge panels; 35% real layout_bank.npz w/ optional slant!
        use_real_bank = (self.n_layouts > 0) and (rng.random() < 0.35)
        panel1_m, others = None, []
        if use_real_bank:
            for _ in range(10):
                li = rng.randint(0, self.n_layouts - 1)
                frames = self.l_frames[self.l_foff[li] : self.l_foff[li + 1]]
                texts = self.l_texts[self.l_toff[li] : self.l_toff[li + 1]]
                if len(frames) < 2:
                    continue
                pi = rng.randint(0, len(frames) - 1)
                fx1, fy1, fx2, fy2 = [float(v) for v in frames[pi]]
                fw, fh = fx2 - fx1, fy2 - fy1
                if fw < 0.15 or fh < 0.12:
                    continue
                win = min(0.98, max(0.32, max(fw, fh) * rng.uniform(1.18, 1.65)))
                wx1 = max(0.0, min(1.0 - win, (fx1 + fx2) * 0.5 + rng.uniform(-win * 0.22, win * 0.22) - win * 0.5))
                wy1 = max(0.0, min(1.0 - win, (fy1 + fy2) * 0.5 + rng.uniform(-win * 0.22, win * 0.22) - win * 0.5))
                proj = []
                for k, fr in enumerate(frames):
                    cx1, cy1 = max(0, int(round((float(fr[0]) - wx1) / win * cs))), max(0, int(round((float(fr[1]) - wy1) / win * cs)))
                    cx2, cy2 = min(cs, int(round((float(fr[2]) - wx1) / win * cs))), min(cs, int(round((float(fr[3]) - wy1) / win * cs)))
                    area = max(0, cx2 - cx1) * max(0, cy2 - cy1)
                    if area >= 600:
                        m = np.zeros((cs, cs), dtype=np.uint8)
                        # Apply realistic 5..14 deg trapezoidal slant to 45% of real bank panels!
                        if rng.random() < 0.45 and (cx2 - cx1) > 40 and (cy2 - cy1) > 40:
                            dt = rng.randint(6, 18) * rng.choice([-1, 1])
                            poly = np.array([[max(0, cx1 + max(0, dt)), cy1], [min(cs - 1, cx2 + min(0, dt)), cy1], [cx2, cy2], [cx1, cy2]], dtype=np.int32)
                            cv2.fillPoly(m, [poly], 1)
                        else:
                            m[cy1:cy2, cx1:cx2] = 1
                        proj.append((k == pi, m, int(m.sum())))
                pr = [p for p in proj if p[0]]
                ot = [p for p in proj if not p[0]]
                if pr and ot and pr[0][2] >= int(cs * cs * 0.26):
                    panel1_m = pr[0][1]
                    others = [p[1] for p in ot]
                    gutter_col = 0.0 if rng.random() < 0.06 else 255.0
                    for tb in texts:
                        tx1, ty1 = max(0, int(round((float(tb[0]) - wx1) / win * cs))), max(0, int(round((float(tb[1]) - wy1) / win * cs)))
                        tx2, ty2 = min(cs, int(round((float(tb[2]) - wx1) / win * cs))), min(cs, int(round((float(tb[3]) - wy1) / win * cs)))
                        if (tx2 - tx1) < 16 or (ty2 - ty1) < 18:
                            continue
                        if int(panel1_m[ty1:ty2, tx1:tx2].sum()) > int((tx2 - tx1) * (ty2 - ty1) * 0.5):
                            p1_tboxes.append((tx1, ty1, tx2, ty2))
                        else:
                            neighbor_tboxes.append((tx1, ty1, tx2, ty2))
                    break

        if panel1_m is None or int(panel1_m.sum()) < int(cs * cs * 0.22):
            panel1_m, others, gutter_col = _make_slanted_multipanel_masks(cs, rng)

        target = np.full((cs, cs), gutter_col, dtype=np.float32)
        gt_dens = np.full((cs, cs), gutter_col, dtype=np.float32)
        tone_a, dens_a = s_gen.sample_field_with_density(cs, cs, rng)
        target[panel1_m > 0] = tone_a[panel1_m > 0]
        gt_dens[panel1_m > 0] = dens_a[panel1_m > 0]
        tone_a_mask = panel1_m.copy()

        # Fill each neighboring panel (slanted/inset/adjacent) with distinct foreign tone, white+art, or black!
        for om in others:
            om_c = (om & (1 - panel1_m)).astype(np.uint8)
            if int(om_c.sum()) < 200:
                continue
            r_o = rng.random()
            if r_o < 0.58:
                ot, od = s_gen.sample_field_with_density(cs, cs, rng)
                target[om_c > 0] = ot[om_c > 0]
                gt_dens[om_c > 0] = od[om_c > 0]
            elif r_o < 0.80:
                target[om_c > 0] = 255.0
                gt_dens[om_c > 0] = 255.0
            else:
                target[om_c > 0] = 0.0
                gt_dens[om_c > 0] = 0.0
            # Optional mini foreground silhouette inside neighboring panel!
            if rng.random() < 0.35 and int(om_c.sum()) > 3000:
                dummy_t = om_c.copy()
                self._composite_character(target, gt_dens, dummy_t, om_c, style, s_gen, rng, allow_frame_break=False)
            _draw_panel_border(target, gt_dens, om_c, max(2, bw - 1), rng, open_sides=rng.choices([0, 1], weights=[0.75, 0.25])[0])

        # Draw crisp frame around Primary Panel (with realistic open-side bleed probability ~30%)
        open_s = rng.choices([0, 1, 2], weights=[0.68, 0.22, 0.10])[0]
        bm1 = _draw_panel_border(target, gt_dens, panel1_m, bw, rng, open_sides=open_s)
        tone_a_mask[bm1 > 0] = 0

        # Foreground character inside Panel 1 (can break OUT over the panel frame into gutter!)
        if rng.random() < 0.68:
            self._composite_character(target, gt_dens, tone_a_mask, panel1_m, style, s_gen, rng, allow_frame_break=True)

        # Untouched bubble(s) in neighboring panels or breaking across panel border
        for nb in neighbor_tboxes[:1]:
            if rng.random() < 0.60:
                dummy = np.ones((cs, cs), dtype=np.uint8)
                self._composite_bubble(target, gt_dens, dummy, nb, rng, allow_soft_glow=False)

        # Pick target bubble slot in Panel 1 + optional untouched bubble
        target_boxes = []
        if p1_tboxes:
            p1_tboxes.sort(key=lambda b: int(tone_a_mask[b[1] : b[3], b[0] : b[2]].sum()), reverse=True)
            if int(tone_a_mask[p1_tboxes[0][1] : p1_tboxes[0][3], p1_tboxes[0][0] : p1_tboxes[0][2]].sum()) >= 180:
                target_boxes.append(p1_tboxes[0])
                for ub in p1_tboxes[1:2]:
                    self._composite_bubble(target, gt_dens, tone_a_mask, ub, rng, allow_soft_glow=True)

        mask_neg = self._sloppy_human_mask_from_boxes(target_boxes, tone_a_mask, rng) if (target_boxes and rng.random() < 0.80) else np.zeros((cs, cs), dtype=np.uint8)
        if int(mask_neg.sum()) < 220:
            mask_neg = punch_hole_fn(tone_a_mask, rng, hard_mode=hard_mode)

        mask_pos = self._sample_opposite_human_pos(tone_a_mask, mask_neg, rng, sample_pos_fn, allow_zero_prob=0.42)
        tag = f"dyn_mp{len(others)+1}_{'1m' if mask_pos.sum() == 0 else '2m'}"
        img_in, target, gt_dens, tag = self._apply_effects_and_hint_lines(
            target, gt_dens, panel1_m, tone_a_mask, mask_neg, style, rng, draw_lines_fn, scan_fn, tag,
        )
        return img_in, mask_neg, mask_pos, target, gt_dens, tag
