"""Build the K-Style Statistical Manga Composition Model & Real Page Layout Bank.

Outputs (saved to --out-dir, default `output/manga_composition_bank`):
  1. `stats_model.json`:
     - K=16 GMM style archetypes fitted across all series in `mangads_flat` (14 structural/visual features)
     - Per-style 24x24 empirical spatial prior heatmaps: P(bubble|u,v,c), P(ink|u,v,c), P(tone|u,v,c)
     - Per-style empirical distributions (tone/white/black/edge quantiles, bleed prob, text count PMF, AR)
     - Per-style empirical normalized text/bubble box catalogs (preserving real corner-trap & multi-bubble layout)
  2. `layout_bank.npz`:
     - Real multi-panel page layouts (normalized panel frames + nested text boxes)
       extracted via `leoxs22/manga-panel-detector-yolo26n`.
     - Zero copyrighted image pixels stored — purely statistical parameters & normalized coordinates.

All visual assets (bubbles, organic Bézier characters, dynamic slanted/inset panels, tapered effects)
are synthesized fresh on the fly at native resolution by `scripts/manga_scene_composer.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sklearn.mixture import GaussianMixture


def build_statistical_model(
    manga_dir: Path,
    out_dir: Path,
    pages_per_series: int = 20,
    n_styles: int = 16,
    hm_size: int = 24,
    seed: int = 42,
) -> dict:
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO

    t0 = time.time()
    rng = random.Random(seed)
    series_dirs = sorted([d for d in manga_dir.iterdir() if d.is_dir()])
    pages: list[tuple[str, Path]] = []
    for sd in series_dirs:
        imgs = sorted([f for f in sd.iterdir() if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")])
        if len(imgs) > 6:
            imgs = imgs[3:-3]  # skip cover/credits/ToC
        rng.shuffle(imgs)
        for im_p in imgs[:pages_per_series]:
            pages.append((sd.name, im_p))
    rng.shuffle(pages)
    print(f"[Stats] Scanning {len(pages)} pages across {len(series_dirs)} distinct manga series...", flush=True)

    model_p = hf_hub_download("leoxs22/manga-panel-detector-yolo26n", "manga_panel_detector_fp32.pt")
    yolo = YOLO(model_p)

    feats: list[list[float]] = []
    panel_meta: list[dict] = []
    layout_frames_list: list[np.ndarray] = []
    layout_texts_list: list[np.ndarray] = []
    layout_ar_list: list[float] = []

    bs = 16
    for i in range(0, len(pages), bs):
        batch = pages[i : i + bs]
        res_list = yolo.predict([str(p) for _, p in batch], imgsz=640, conf=0.35, device=0, verbose=False)
        for (_, p), res in zip(batch, res_list):
            H, W = res.orig_shape
            if H < 256 or W < 256:
                continue
            boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) else np.zeros((0, 4), np.float32)
            clss = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None and len(res.boxes) else np.zeros((0,), int)
            frames = boxes[clss == 0]
            texts = boxes[clss == 1]
            if len(frames) == 0:
                continue

            if 2 <= len(frames) <= 10:
                nf = np.stack([frames[:, 0] / W, frames[:, 1] / H, frames[:, 2] / W, frames[:, 3] / H], axis=1).astype(np.float32)
                nt = (
                    np.stack([texts[:, 0] / W, texts[:, 1] / H, texts[:, 2] / W, texts[:, 3] / H], axis=1).astype(np.float32)
                    if len(texts) > 0
                    else np.zeros((0, 4), dtype=np.float32)
                )
                layout_frames_list.append(nf)
                layout_texts_list.append(nt)
                layout_ar_list.append(float(W) / float(H))

            im_gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im_gray is None:
                continue

            for fb in frames:
                x1, y1, x2, y2 = [float(v) for v in fb]
                pw, ph = x2 - x1, y2 - y1
                if pw < 110 or ph < 110:
                    continue
                ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
                crop = im_gray[iy1:iy2, ix1:ix2]
                if crop.size < 10000:
                    continue

                is_bleed = float(x1 < W * 0.02 or y1 < H * 0.02 or x2 > W * 0.98 or y2 > H * 0.98)
                c_f = crop.astype(np.float32)
                blur = cv2.GaussianBlur(c_f, (7, 7), 1.5)
                hp = np.abs(c_f - blur)
                white_m = crop > 225
                black_m = crop < 35
                tone_m = (hp > 18.0) & (blur > 28.0) & (blur < 232.0)
                edges = cv2.Canny(crop, 60, 160) > 0

                wf = float(white_m.mean())
                bf = float(black_m.mean())
                tf = float(tone_m.mean())
                ef = float(edges.mean())
                tone_std = float(blur[tone_m].std()) / 64.0 if tone_m.sum() > 200 else 0.0

                p_texts = []
                for tb in texts:
                    tx1, ty1, tx2, ty2 = [float(v) for v in tb]
                    ox1, oy1, ox2, oy2 = max(x1, tx1), max(y1, ty1), min(x2, tx2), min(y2, ty2)
                    if ox2 > ox1 and oy2 > oy1:
                        inter = (ox2 - ox1) * (oy2 - oy1)
                        tarea = max(1.0, (tx2 - tx1) * (ty2 - ty1))
                        if inter / tarea >= 0.45:
                            p_texts.append([
                                round((ox1 - x1) / pw, 4),
                                round((oy1 - y1) / ph, 4),
                                round((ox2 - x1) / pw, 4),
                                round((oy2 - y1) / ph, 4),
                            ])

                t_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in p_texts)
                n_corner_t, n_edge_t = 0, 0
                for bx1, by1, bx2, by2 in p_texts:
                    ne = int(bx1 < 0.08) + int(bx2 > 0.92) + int(by1 < 0.08) + int(by2 > 0.92)
                    if ne >= 2:
                        n_corner_t += 1
                    if ne >= 1:
                        n_edge_t += 1
                nt_den = max(1, len(p_texts))
                corner_t_f = float(n_corner_t) / nt_den
                edge_t_f = float(n_edge_t) / nt_den
                rel_area = float(pw * ph) / float(max(1, W * H))

                ink_hm = cv2.resize(black_m.astype(np.float32), (hm_size, hm_size), interpolation=cv2.INTER_AREA)
                tone_hm = cv2.resize(tone_m.astype(np.float32), (hm_size, hm_size), interpolation=cv2.INTER_AREA)
                bub_hm = np.zeros((hm_size, hm_size), dtype=np.float32)
                for bx1, by1, bx2, by2 in p_texts:
                    ux1, ux2 = max(0, int(bx1 * hm_size)), min(hm_size, int(math.ceil(bx2 * hm_size)))
                    uy1, uy2 = max(0, int(by1 * hm_size)), min(hm_size, int(math.ceil(by2 * hm_size)))
                    bub_hm[uy1:uy2, ux1:ux2] = 1.0

                ink_bot_bias = float(ink_hm[hm_size // 2 :, :].mean() - ink_hm[: hm_size // 2, :].mean())
                b_small = cv2.resize(blur, (hm_size, hm_size), interpolation=cv2.INTER_AREA)
                grad_str = float(np.abs(np.diff(b_small, axis=1)).mean() + np.abs(np.diff(b_small, axis=0)).mean()) / 32.0

                feats.append([
                    wf, bf, tf, tone_std, min(len(p_texts), 5) / 5.0, min(t_area, 0.5),
                    corner_t_f, edge_t_f, math.log(pw / ph), rel_area, ef, is_bleed, ink_bot_bias, grad_str,
                ])
                panel_meta.append({
                    "wf": wf, "bf": bf, "tf": tf, "tone_std": tone_std, "ef": ef,
                    "bleed": is_bleed, "ar": pw / ph, "rel_area": rel_area,
                    "ink_bot_bias": ink_bot_bias, "grad_str": grad_str,
                    "texts": p_texts, "ink_hm": ink_hm, "tone_hm": tone_hm, "bub_hm": bub_hm,
                })

        if (i // bs + 1) % 25 == 0:
            print(f"  processed {min(i + bs, len(pages))}/{len(pages)} pages | panels={len(feats)} | layouts={len(layout_frames_list)}", flush=True)

    X = np.asarray(feats, dtype=np.float32)
    Xn = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
    gmm = GaussianMixture(n_components=n_styles, covariance_type="full", random_state=seed, n_init=3, max_iter=200)
    labels = gmm.fit_predict(Xn)

    cluster_order = []
    for c in range(n_styles):
        idx = np.where(labels == c)[0]
        score = float(X[idx, 1].mean() * 2.0 + X[idx, 10].mean() * 2.0 + X[idx, 3].mean() * 0.5 - X[idx, 0].mean() * 0.4)
        cluster_order.append((score, c))
    cluster_order.sort()

    styles = []
    for new_id, (_, old_c) in enumerate(cluster_order):
        idx = np.where(labels == old_c)[0]
        sub = [panel_meta[k] for k in idx]
        wf_a = np.array([m["wf"] for m in sub], dtype=np.float32)
        bf_a = np.array([m["bf"] for m in sub], dtype=np.float32)
        tf_a = np.array([m["tf"] for m in sub], dtype=np.float32)
        ef_a = np.array([m["ef"] for m in sub], dtype=np.float32)
        ar_a = np.array([m["ar"] for m in sub], dtype=np.float32)
        ts_a = np.array([m["tone_std"] for m in sub], dtype=np.float32)
        ib_a = np.array([m["ink_bot_bias"] for m in sub], dtype=np.float32)
        gs_a = np.array([m["grad_str"] for m in sub], dtype=np.float32)
        nt_a = np.array([min(4, len(m["texts"])) for m in sub], dtype=np.int32)
        bleed_p = float(np.mean([m["bleed"] for m in sub]))

        ink_hm = np.mean([m["ink_hm"] for m in sub], axis=0)
        tone_hm = np.mean([m["tone_hm"] for m in sub], axis=0)
        bub_hm = np.mean([m["bub_hm"] for m in sub], axis=0)

        rng.shuffle(sub)
        bubble_catalog = [m["texts"] for m in sub if len(m["texts"]) >= 1][:500]

        ar_med = float(np.median(ar_a))
        txt_p = float((nt_a > 0).mean())
        if bf_a.mean() > 0.30:
            s_name = f"noir_heavy_black_s{new_id}"
        elif txt_p < 0.15 and bleed_p > 0.55:
            s_name = f"silent_bleed_art_s{new_id}"
        elif txt_p < 0.15:
            s_name = f"silent_framed_art_s{new_id}"
        elif ar_med < 0.62:
            s_name = f"tall_strip_s{new_id}"
        elif ar_med > 1.75:
            s_name = f"wide_banner_s{new_id}"
        elif bleed_p > 0.65 and bf_a.mean() > 0.15:
            s_name = f"bleed_dramatic_s{new_id}"
        elif bleed_p > 0.65:
            s_name = f"bleed_dialogue_s{new_id}"
        elif bf_a.mean() > 0.18:
            s_name = f"dark_action_ink_s{new_id}"
        elif wf_a.mean() > 0.70:
            s_name = f"white_sparse_s{new_id}"
        elif float((nt_a >= 2).mean()) > 0.65:
            s_name = f"crowded_multibub_s{new_id}"
        elif tf_a.mean() > 0.36:
            s_name = f"rich_multitone_s{new_id}"
        else:
            s_name = f"classic_dialogue_s{new_id}"

        nt_pmf = [float((nt_a == k).mean()) for k in range(5)]
        st_entry = {
            "id": new_id,
            "name": s_name,
            "weight": float(len(sub)) / float(len(panel_meta)),
            "count": len(sub),
            "white_q": [float(np.percentile(wf_a, q)) for q in (10, 25, 50, 75, 90)],
            "black_q": [float(np.percentile(bf_a, q)) for q in (10, 25, 50, 75, 90)],
            "tone_q": [float(np.percentile(tf_a, q)) for q in (10, 25, 50, 75, 90)],
            "edge_q": [float(np.percentile(ef_a, q)) for q in (10, 25, 50, 75, 90)],
            "tone_std_mean": float(ts_a.mean()),
            "ink_bot_bias": float(ib_a.mean()),
            "grad_str_mean": float(gs_a.mean()),
            "ar_q": [float(np.percentile(ar_a, q)) for q in (10, 25, 50, 75, 90)],
            "bleed_prob": bleed_p,
            "n_texts_pmf": nt_pmf,
            "hm_size": hm_size,
            "ink_hm": np.round(ink_hm, 4).tolist(),
            "tone_hm": np.round(tone_hm, 4).tolist(),
            "bub_hm": np.round(bub_hm, 4).tolist(),
            "bubble_catalog": bubble_catalog,
        }
        styles.append(st_entry)
        print(
            f"  Style {new_id:2d} [{s_name:24s}] n={len(sub):4d} ({100*st_entry['weight']:4.1f}%) | "
            f"W={wf_a.mean():.2f} B={bf_a.mean():.2f} T={tf_a.mean():.2f} E={ef_a.mean():.2f} "
            f"bleed={bleed_p:.2f} AR_med={ar_med:.2f} txt>0={100*txt_p:.0f}%",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    model_data = {
        "n_pages": len(pages),
        "n_series": len(series_dirs),
        "n_panels": len(panel_meta),
        "n_layouts": len(layout_frames_list),
        "hm_size": hm_size,
        "styles": styles,
    }
    (out_dir / "stats_model.json").write_text(json.dumps(model_data), encoding="utf-8")

    f_offsets, t_offsets = [0], [0]
    all_f, all_t = [], []
    for nf, nt in zip(layout_frames_list, layout_texts_list):
        all_f.append(nf)
        f_offsets.append(f_offsets[-1] + len(nf))
        if len(nt) > 0:
            all_t.append(nt)
        t_offsets.append(t_offsets[-1] + len(nt))
    np.savez_compressed(
        out_dir / "layout_bank.npz",
        frames=np.concatenate(all_f, axis=0) if all_f else np.zeros((0, 4), np.float32),
        frame_offsets=np.asarray(f_offsets, dtype=np.int32),
        texts=np.concatenate(all_t, axis=0) if all_t else np.zeros((0, 4), np.float32),
        text_offsets=np.asarray(t_offsets, dtype=np.int32),
        page_ars=np.asarray(layout_ar_list, dtype=np.float32),
    )
    print(f"[Stats] Saved stats_model.json & layout_bank.npz ({len(layout_frames_list)} multi-panel pages) in {time.time()-t0:.1f}s", flush=True)
    return model_data


def save_heatmaps_preview(out_dir: Path, preview_path: Path) -> None:
    """Save a diagnostic sheet of all learned K-style spatial prior heatmaps."""
    stats = json.loads((out_dir / "stats_model.json").read_text(encoding="utf-8"))
    n_st = len(stats["styles"])
    cols = 8
    hm_rows = (n_st + cols - 1) // cols
    cw = 156
    canvas = Image.new("RGB", (cw * cols + 20, 34 + hm_rows * 172), (22, 22, 22))
    dr = ImageDraw.Draw(canvas)
    dr.text(
        (8, 6),
        f"LEARNED {n_st}-STYLE SPATIAL PRIORS (R=Bubble/Text, G=Screentone, B=Black Ink/Hair) — {stats['n_panels']} panels / {stats['n_series']} series",
        fill=(245, 245, 245),
    )
    for i, st in enumerate(stats["styles"]):
        r, c = divmod(i, cols)
        b_hm = np.array(st["bub_hm"], dtype=np.float32)
        t_hm = np.array(st["tone_hm"], dtype=np.float32)
        i_hm = np.array(st["ink_hm"], dtype=np.float32)
        rgb = np.stack([
            np.clip(b_hm / (b_hm.max() + 1e-5) * 255.0, 0, 255),
            np.clip(t_hm / (t_hm.max() + 1e-5) * 255.0, 0, 255),
            np.clip(i_hm / (i_hm.max() + 1e-5) * 255.0, 0, 255),
        ], axis=-1).astype(np.uint8)
        im = Image.fromarray(rgb).resize((138, 138), Image.Resampling.BICUBIC)
        x0, y0 = 10 + c * cw, 30 + r * 172
        canvas.paste(im, (x0, y0 + 20))
        dr.text((x0, y0 + 2), f"S{i}:{st['name'][:13]} {100*st['weight']:.0f}%", fill=(220, 220, 220))
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(preview_path)
    print(f"[Preview] Saved style heatmaps -> {preview_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit MangaTone K-style statistical composition model & real layout bank")
    ap.add_argument("--manga-dir", type=str, default=r"C:\Users\d\playground\sd-scripts\mangads_flat")
    ap.add_argument("--out-dir", type=str, default="output/manga_composition_bank")
    ap.add_argument("--pages-per-series", type=int, default=20)
    ap.add_argument("--n-styles", type=int, default=16)
    ap.add_argument("--preview-out", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    build_statistical_model(
        Path(args.manga_dir), out_dir,
        pages_per_series=args.pages_per_series,
        n_styles=args.n_styles,
        seed=args.seed,
    )
    if args.preview_out:
        save_heatmaps_preview(out_dir, Path(args.preview_out))


if __name__ == "__main__":
    main()
