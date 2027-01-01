"""Build the High-K Continuous Statistical Manga Composition & Degradation Manifold.

Analyzes real manga pages across a directory of series using YOLO panel/text detection
plus pixel/spectral statistics, and fits:
  1. `stats_model.json`:
     - High-K (default K=64) continuous GMM composition manifold over 22 structural, tonal, fade,
       and layout features + 4 spatial 24x24 prior density fields (bubble, tone, ink, white-void).
     - Global PCA eigenbasis `(pca_mean, pca_components, pca_stds)` over the K modes so the
       composer can perform:
         * Local in-mode generative sampling (around any mode's empirical covariance)
         * Geodesic / simplex interpolation across 2-3 modes (blending both scalars & spatial priors)
         * Controlled hyperplane extrapolation beyond observed centroids to discover novel distributions!
     - Empirical Scan / Print Degradation GMM (`degradation_modes`, K=8): fitted directly on real
       manga pages (black-floor lift, white-ceiling drop, mid-gray soft resampling fraction,
       high-frequency sharpness / MTF rolloff, JPEG blockiness, paper noise) so synthetic data spans
       both crisp digital manga AND realistic in-the-wild scans.
  2. `layout_bank.npz`:
     - Real multi-panel page layouts (normalized panel frames + nested text boxes + true page ARs).
     - Zero copyrighted image pixels stored — purely statistical parameters & normalized coordinates.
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
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


def _measure_degradation_features(crop_u8: np.ndarray, tone_m: np.ndarray) -> tuple[float, float, float, float, float]:
    """Measure real-manga scan/web degradation statistics on a panel crop:
      - black_floor: 2nd percentile intensity (digital=0, scanned=8..35)
      - white_ceil:  98th percentile intensity (digital=255, scanned=232..255)
      - mid_gray_f:  fraction of tone pixels in [40, 215] (binary=0.05..0.20, soft web-downscale=0.35..0.85)
      - hf_sharp:    high-frequency sharpness ratio (Laplacian std / local contrast; sharp binary ~1.2..2.2, soft blur ~0.3..0.8)
      - jpeg_block:  8x8 boundary discontinuity ratio (>1.05 indicates strong JPEG quantization)
    """
    arr = crop_u8.astype(np.float32)
    # Only estimate black_floor if dark pixels exist; else 0.0
    dark_px = arr[arr < 80.0]
    black_floor = float(np.percentile(dark_px, 5)) if len(dark_px) >= 64 else 0.0
    bright_px = arr[arr > 180.0]
    white_ceil = float(np.percentile(bright_px, 95)) if len(bright_px) >= 64 else 255.0

    if int(tone_m.sum()) >= 120:
        t_vals = arr[tone_m]
        mid_gray_f = float(((t_vals > 40.0) & (t_vals < 215.0)).mean())
        lap = np.abs(cv2.Laplacian(arr, cv2.CV_32F, ksize=3))
        t_std = float(t_vals.std()) + 1e-3
        hf_sharp = float(lap[tone_m].mean() / t_std)
    else:
        mid_gray_f = float(((arr > 40.0) & (arr < 215.0)).mean())
        hf_sharp = 1.0

    # 8x8 JPEG block boundary ratio (horizontal + vertical)
    h, w = arr.shape
    if h >= 32 and w >= 32:
        dx = np.abs(np.diff(arr, axis=1))
        dy = np.abs(np.diff(arr, axis=0))
        bx = dx[:, 7::8].mean() if dx.shape[1] >= 16 else 1.0
        ix = dx.mean() + 1e-4
        by = dy[7::8, :].mean() if dy.shape[0] >= 16 else 1.0
        iy = dy.mean() + 1e-4
        jpeg_block = float(0.5 * (bx / ix + by / iy))
    else:
        jpeg_block = 1.0

    return black_floor, white_ceil, mid_gray_f, min(3.0, hf_sharp), min(2.0, jpeg_block)


def build_statistical_model(
    manga_dir: Path,
    out_dir: Path,
    pages_per_series: int = 50,
    n_styles: int = 64,
    n_deg_modes: int = 8,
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
        if len(imgs) > 8:
            imgs = imgs[3:-3]  # skip cover/credits/ToC
        rng.shuffle(imgs)
        for im_p in imgs[:pages_per_series]:
            pages.append((sd.name, im_p))
    rng.shuffle(pages)
    print(f"[Manifold] Scanning {len(pages)} pages across {len(series_dirs)} manga series (K={n_styles} styles, K_deg={n_deg_modes})...", flush=True)

    model_p = hf_hub_download("leoxs22/manga-panel-detector-yolo26n", "manga_panel_detector_fp32.pt")
    yolo = YOLO(model_p)

    feats: list[list[float]] = []
    deg_feats: list[list[float]] = []
    panel_meta: list[dict] = []
    layout_frames_list: list[np.ndarray] = []
    layout_texts_list: list[np.ndarray] = []
    layout_ar_list: list[float] = []

    bs = 24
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

            if 2 <= len(frames) <= 12:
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
                white_m = crop > 228
                pure_white_m = blur > 246.0
                black_m = crop < 32
                pure_black_m = blur < 12.0
                tone_m = (hp > 14.0) & (blur > 22.0) & (blur < 238.0)
                edges = cv2.Canny(crop, 60, 160) > 0

                wf = float(white_m.mean())
                pwf = float(pure_white_m.mean())
                bf = float(black_m.mean())
                pbf = float(pure_black_m.mean())
                tf = float(tone_m.mean())
                ef = float(edges.mean())
                if tone_m.sum() > 200:
                    tone_std = float(blur[tone_m].std()) / 64.0
                    inv_dark = float(blur[tone_m].mean() < 115.0)
                else:
                    tone_std = 0.0
                    inv_dark = 0.0

                # Measure tone-to-white cutoff adjacency (how often screentone touches pure white directly!)
                if tf > 0.05 and pwf > 0.08:
                    dil_t = cv2.dilate(tone_m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                    cutoff_adj = float((dil_t & pure_white_m).mean())
                else:
                    cutoff_adj = 0.0

                # Measure scan/web degradation parameters on tone-bearing panels
                blk_fl, wht_cl, mid_gf, hf_sh, jpg_bk = _measure_degradation_features(crop, tone_m)
                if tf > 0.08:
                    deg_feats.append([blk_fl, wht_cl, mid_gf, hf_sh, jpg_bk])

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
                white_hm = cv2.resize(pure_white_m.astype(np.float32), (hm_size, hm_size), interpolation=cv2.INTER_AREA)
                bub_hm = np.zeros((hm_size, hm_size), dtype=np.float32)
                for bx1, by1, bx2, by2 in p_texts:
                    ux1, ux2 = max(0, int(bx1 * hm_size)), min(hm_size, int(math.ceil(bx2 * hm_size)))
                    uy1, uy2 = max(0, int(by1 * hm_size)), min(hm_size, int(math.ceil(by2 * hm_size)))
                    bub_hm[uy1:uy2, ux1:ux2] = 1.0

                ink_bot_bias = float(ink_hm[hm_size // 2 :, :].mean() - ink_hm[: hm_size // 2, :].mean())
                b_small = cv2.resize(blur, (hm_size, hm_size), interpolation=cv2.INTER_AREA)
                grad_str = float(np.abs(np.diff(b_small, axis=1)).mean() + np.abs(np.diff(b_small, axis=0)).mean()) / 32.0

                # 18-dim structural + tonal + fade feature vector for K=64 clustering
                feats.append([
                    wf, bf, tf, tone_std, min(len(p_texts), 5) / 5.0, min(t_area, 0.55),
                    corner_t_f, edge_t_f, math.log(max(0.15, min(6.0, pw / ph))), rel_area,
                    ef, is_bleed, ink_bot_bias, grad_str, pwf, pbf, cutoff_adj, inv_dark,
                ])
                panel_meta.append({
                    "wf": wf, "pwf": pwf, "bf": bf, "pbf": pbf, "tf": tf, "tone_std": tone_std,
                    "ef": ef, "bleed": is_bleed, "ar": pw / ph, "rel_area": rel_area,
                    "ink_bot_bias": ink_bot_bias, "grad_str": grad_str,
                    "cutoff_adj": cutoff_adj, "inv_dark": inv_dark,
                    "texts": p_texts, "ink_hm": ink_hm, "tone_hm": tone_hm, "white_hm": white_hm, "bub_hm": bub_hm,
                })

        if (i // bs + 1) % 30 == 0 or (i + bs >= len(pages)):
            print(f"  processed {min(i + bs, len(pages))}/{len(pages)} pages | panels={len(feats)} | deg={len(deg_feats)} | layouts={len(layout_frames_list)}", flush=True)

    # --- 1. Fit High-K (K=64) Continuous Composition GMM ---
    X = np.asarray(feats, dtype=np.float64)
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0) + 1e-6
    Xn = np.nan_to_num((X - X_mean) / X_std, nan=0.0, posinf=0.0, neginf=0.0)
    gmm = GaussianMixture(
        n_components=n_styles, covariance_type="diag", reg_covar=1e-3,
        random_state=seed, n_init=2, max_iter=200,
    )
    labels = gmm.fit_predict(Xn)

    # Order clusters smoothly from sparse/bright -> dense/dramatic/noir
    cluster_order = []
    for c in range(n_styles):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            continue
        score = float(X[idx, 1].mean() * 2.0 + X[idx, 10].mean() * 2.0 + X[idx, 3].mean() * 0.5 - X[idx, 0].mean() * 0.4)
        cluster_order.append((score, c))
    cluster_order.sort()

    # Continuous scalar parameterization vector stored per style for hyperplane walks!
    # Order of `vec` (14 continuous params):
    # [0:white_med, 1:pure_white_med, 2:black_med, 3:pure_black_med, 4:tone_med, 5:edge_med,
    #  6:tone_std, 7:ink_bot_bias, 8:grad_str, 9:log_ar_med, 10:bleed_prob, 11:cutoff_adj,
    #  12:inv_dark_prob, 13:avg_n_texts]
    styles = []
    mode_vecs = []
    for new_id, (_, old_c) in enumerate(cluster_order):
        idx = np.where(labels == old_c)[0]
        sub = [panel_meta[k] for k in idx]
        wf_a = np.array([m["wf"] for m in sub], dtype=np.float32)
        pwf_a = np.array([m["pwf"] for m in sub], dtype=np.float32)
        bf_a = np.array([m["bf"] for m in sub], dtype=np.float32)
        pbf_a = np.array([m["pbf"] for m in sub], dtype=np.float32)
        tf_a = np.array([m["tf"] for m in sub], dtype=np.float32)
        ef_a = np.array([m["ef"] for m in sub], dtype=np.float32)
        ar_a = np.array([m["ar"] for m in sub], dtype=np.float32)
        ts_a = np.array([m["tone_std"] for m in sub], dtype=np.float32)
        ib_a = np.array([m["ink_bot_bias"] for m in sub], dtype=np.float32)
        gs_a = np.array([m["grad_str"] for m in sub], dtype=np.float32)
        ca_a = np.array([m["cutoff_adj"] for m in sub], dtype=np.float32)
        id_a = np.array([m["inv_dark"] for m in sub], dtype=np.float32)
        nt_a = np.array([min(4, len(m["texts"])) for m in sub], dtype=np.int32)
        bleed_p = float(np.mean([m["bleed"] for m in sub]))

        ink_hm = np.mean([m["ink_hm"] for m in sub], axis=0)
        tone_hm = np.mean([m["tone_hm"] for m in sub], axis=0)
        white_hm = np.mean([m["white_hm"] for m in sub], axis=0)
        bub_hm = np.mean([m["bub_hm"] for m in sub], axis=0)

        rng.shuffle(sub)
        bubble_catalog = [m["texts"] for m in sub if len(m["texts"]) >= 1][:250]

        ar_med = float(np.median(ar_a))
        txt_p = float((nt_a > 0).mean())
        if bf_a.mean() > 0.30:
            s_name = f"noir_s{new_id}"
        elif id_a.mean() > 0.35:
            s_name = f"dark_inv_s{new_id}"
        elif txt_p < 0.15 and bleed_p > 0.55:
            s_name = f"silent_bleed_s{new_id}"
        elif txt_p < 0.15:
            s_name = f"silent_framed_s{new_id}"
        elif ar_med < 0.58:
            s_name = f"tall_strip_s{new_id}"
        elif ar_med > 1.75:
            s_name = f"wide_banner_s{new_id}"
        elif bleed_p > 0.65 and bf_a.mean() > 0.15:
            s_name = f"bleed_drama_s{new_id}"
        elif bleed_p > 0.65:
            s_name = f"bleed_dlg_s{new_id}"
        elif ca_a.mean() > 0.045:
            s_name = f"fade_cutoff_s{new_id}"
        elif float((nt_a >= 2).mean()) > 0.60:
            s_name = f"multibub_s{new_id}"
        elif tf_a.mean() > 0.34:
            s_name = f"rich_tone_s{new_id}"
        elif wf_a.mean() > 0.72:
            s_name = f"white_sparse_s{new_id}"
        else:
            s_name = f"classic_s{new_id}"

        vec = [
            float(np.median(wf_a)), float(np.median(pwf_a)), float(np.median(bf_a)), float(np.median(pbf_a)),
            float(np.median(tf_a)), float(np.median(ef_a)), float(ts_a.mean()), float(ib_a.mean()),
            float(gs_a.mean()), float(math.log(max(0.2, min(5.0, ar_med)))), bleed_p,
            float(ca_a.mean()), float(id_a.mean()), float(nt_a.mean()),
        ]
        vec_std = [
            float(wf_a.std()), float(pwf_a.std()), float(bf_a.std()), float(pbf_a.std()),
            float(tf_a.std()), float(ef_a.std()), float(ts_a.std()), float(ib_a.std()),
            float(gs_a.std()), float(np.log(np.clip(ar_a, 0.2, 5.0)).std()), 0.12,
            float(ca_a.std()), 0.10, float(nt_a.std()),
        ]
        mode_vecs.append(vec)

        nt_pmf = [float((nt_a == k).mean()) for k in range(5)]
        st_entry = {
            "id": new_id,
            "name": s_name,
            "weight": float(len(sub)) / float(len(panel_meta)),
            "count": len(sub),
            "vec": [round(v, 4) for v in vec],
            "vec_std": [round(v, 4) for v in vec_std],
            "white_q": [round(float(np.percentile(wf_a, q)), 4) for q in (10, 25, 50, 75, 90)],
            "black_q": [round(float(np.percentile(bf_a, q)), 4) for q in (10, 25, 50, 75, 90)],
            "tone_q": [round(float(np.percentile(tf_a, q)), 4) for q in (10, 25, 50, 75, 90)],
            "edge_q": [round(float(np.percentile(ef_a, q)), 4) for q in (10, 25, 50, 75, 90)],
            "tone_std_mean": round(float(ts_a.mean()), 4),
            "ink_bot_bias": round(float(ib_a.mean()), 4),
            "grad_str_mean": round(float(gs_a.mean()), 4),
            "cutoff_adj_mean": round(float(ca_a.mean()), 4),
            "inv_dark_prob": round(float(id_a.mean()), 4),
            "ar_q": [round(float(np.percentile(ar_a, q)), 4) for q in (10, 25, 50, 75, 90)],
            "bleed_prob": round(bleed_p, 4),
            "n_texts_pmf": [round(v, 4) for v in nt_pmf],
            "hm_size": hm_size,
            "ink_hm": np.round(ink_hm, 3).tolist(),
            "tone_hm": np.round(tone_hm, 3).tolist(),
            "white_hm": np.round(white_hm, 3).tolist(),
            "bub_hm": np.round(bub_hm, 3).tolist(),
            "bubble_catalog": bubble_catalog,
        }
        styles.append(st_entry)

    # Fit Global PCA over the K mode vectors for orthogonal hyperplane extrapolation walks!
    M_arr = np.asarray(mode_vecs, dtype=np.float32)
    pca_k = min(8, M_arr.shape[0] - 1, M_arr.shape[1])
    pca = PCA(n_components=pca_k, random_state=seed).fit(M_arr)
    manifold_pca = {
        "mean": np.round(pca.mean_, 4).tolist(),
        "components": np.round(pca.components_, 4).tolist(),
        "stds": np.round(np.sqrt(np.maximum(pca.explained_variance_, 1e-6)), 4).tolist(),
        "explained_var_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
    }

    # --- 2. Fit Empirical Scan / Web Degradation GMM directly on real tone panels ---
    # Features: [black_floor, white_ceil, mid_gray_f, hf_sharp, jpeg_block]
    D_arr = np.asarray(deg_feats, dtype=np.float64)
    D_mean = D_arr.mean(axis=0)
    D_std = D_arr.std(axis=0) + 1e-6
    Dn = np.nan_to_num((D_arr - D_mean) / D_std, nan=0.0, posinf=0.0, neginf=0.0)
    deg_gmm = GaussianMixture(
        n_components=n_deg_modes, covariance_type="full", reg_covar=1e-3,
        random_state=seed, n_init=3, max_iter=200,
    ).fit(Dn)
    deg_labels = deg_gmm.predict(Dn)
    deg_modes = []
    for dc in range(n_deg_modes):
        didx = np.where(deg_labels == dc)[0]
        if len(didx) < 20:
            continue
        sub_d = D_arr[didx]
        d_mu = sub_d.mean(axis=0)
        d_sd = sub_d.std(axis=0)
        deg_modes.append({
            "id": len(deg_modes),
            "weight": round(float(len(didx)) / float(len(D_arr)), 4),
            "count": int(len(didx)),
            "mean": [round(float(v), 4) for v in d_mu],
            "std": [round(float(v), 4) for v in d_sd],
            "q25": [round(float(v), 4) for v in np.percentile(sub_d, 25, axis=0)],
            "q75": [round(float(v), 4) for v in np.percentile(sub_d, 75, axis=0)],
        })
    deg_modes.sort(key=lambda m: m["mean"][2])  # sort crisp binary -> soft web-downscale -> heavy degraded
    print(f"\n[Degradation GMM] Fitted {len(deg_modes)} empirical scan/web modes on {len(D_arr)} real tone panels:", flush=True)
    for dm in deg_modes:
        mu = dm["mean"]
        print(
            f"  Deg {dm['id']:2d} (w={100*dm['weight']:4.1f}%) | blk={mu[0]:4.1f} wht={mu[1]:5.1f} "
            f"midGray={mu[2]:.2f} hfSharp={mu[3]:.2f} jpgBlk={mu[4]:.2f}",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    model_data = {
        "version": 2,
        "n_pages": len(pages),
        "n_series": len(series_dirs),
        "n_panels": len(panel_meta),
        "n_layouts": len(layout_frames_list),
        "n_styles": len(styles),
        "hm_size": hm_size,
        "vec_names": [
            "white_med", "pure_white_med", "black_med", "pure_black_med", "tone_med", "edge_med",
            "tone_std", "ink_bot_bias", "grad_str", "log_ar_med", "bleed_prob", "cutoff_adj",
            "inv_dark_prob", "avg_n_texts",
        ],
        "manifold_pca": manifold_pca,
        "degradation_feat_names": ["black_floor", "white_ceil", "mid_gray_f", "hf_sharp", "jpeg_block"],
        "degradation_modes": deg_modes,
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
    print(
        f"[Manifold] Saved K={len(styles)} continuous manifold + {len(deg_modes)} degradation modes + "
        f"{len(layout_frames_list)} layouts ({len(panel_meta)} panels) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return model_data


def save_heatmaps_preview(out_dir: Path, preview_path: Path) -> None:
    """Save a diagnostic sheet of all learned K-style spatial prior heatmaps."""
    stats = json.loads((out_dir / "stats_model.json").read_text(encoding="utf-8"))
    n_st = len(stats["styles"])
    cols = 8
    hm_rows = (n_st + cols - 1) // cols
    cw = 112
    ch = 124
    canvas = Image.new("RGB", (cw * cols + 16, 32 + hm_rows * ch), (20, 20, 20))
    dr = ImageDraw.Draw(canvas)
    dr.text(
        (8, 6),
        f"K={n_st} CONTINUOUS COMPOSITION MANIFOLD PRIORS (R=Bubble, G=Tone, B=Ink) — {stats['n_panels']} panels / {stats['n_series']} series",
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
        im = Image.fromarray(rgb).resize((96, 96), Image.Resampling.BICUBIC)
        x0, y0 = 8 + c * cw, 28 + r * ch
        canvas.paste(im, (x0, y0 + 16))
        dr.text((x0, y0 + 1), f"S{i}:{st['name'][:10]} {100*st['weight']:.1f}%", fill=(220, 220, 220))
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(preview_path)
    print(f"[Preview] Saved K={n_st} manifold heatmaps -> {preview_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit high-K continuous MangaTone statistical composition & degradation manifold")
    ap.add_argument("--manga-dir", type=str, required=True, help="Root directory containing manga series subfolders")
    ap.add_argument("--out-dir", type=str, default="output/manga_composition_bank")
    ap.add_argument("--pages-per-series", type=int, default=50)
    ap.add_argument("--n-styles", type=int, default=64)
    ap.add_argument("--n-deg-modes", type=int, default=8)
    ap.add_argument("--preview-out", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    build_statistical_model(
        Path(args.manga_dir), out_dir,
        pages_per_series=args.pages_per_series,
        n_styles=args.n_styles,
        n_deg_modes=args.n_deg_modes,
        seed=args.seed,
    )
    if args.preview_out:
        save_heatmaps_preview(out_dir, Path(args.preview_out))


if __name__ == "__main__":
    main()
