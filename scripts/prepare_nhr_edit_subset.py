"""Stream and filter a local subset of iitolstykh/NHR-Edit for interleaved edit training.

Streams Parquet shards directly from Hugging Face without downloading the full 700k+
dataset, applies Qwen-style background pixel-consistency filtering, and writes a compact
local folder:
  <out_dir>/
    src/000000.jpg
    dst/000000.jpg
    metadata.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


def prepare_nhr_edit_subset(
    out_dir: str | Path,
    num_samples: int = 2000,
    repo_id: str = "iitolstykh/NHR-Edit",
    split: str = "train",
    min_unchanged_frac: float = 0.45,
    unchanged_tol: float = 6.0,
    min_changed_frac: float = 0.03,
    snap_unchanged_tol: float = 0.0,
    max_side: int = 768,
    jpeg_quality: int = 95,
    seed: int = 42,
    shuffle_buffer: int = 512,
) -> Path:
    from datasets import load_dataset
    from tqdm import tqdm

    out = Path(out_dir)
    src_dir = out / "src"
    dst_dir = out / "dst"
    src_dir.mkdir(parents=True, exist_ok=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out / "metadata.jsonl"

    ds = load_dataset(repo_id, split=split, streaming=True)
    if shuffle_buffer > 0:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)

    kept = 0
    scanned = 0
    rejected_size = 0
    rejected_bg = 0
    rejected_noop = 0

    pbar = tqdm(total=num_samples, desc=f"Streaming {repo_id}")
    with meta_path.open("w", encoding="utf-8") as mf:
        for row in ds:
            if kept >= num_samples:
                break
            scanned += 1

            src_im: Optional[Image.Image] = row.get("source_image")
            dst_im: Optional[Image.Image] = row.get("edited_image")
            instr = str(row.get("edit_instruction") or "").strip()
            if src_im is None or dst_im is None or not instr:
                continue

            src_im = src_im.convert("RGB")
            dst_im = dst_im.convert("RGB")
            if src_im.size != dst_im.size:
                rejected_size += 1
                continue

            # Optional downscale if huge
            if max_side > 0 and max(src_im.size) > max_side:
                scale = max_side / max(src_im.size)
                nw = max(64, int(round(src_im.width * scale)))
                nh = max(64, int(round(src_im.height * scale)))
                src_im = src_im.resize((nw, nh), Image.Resampling.LANCZOS)
                dst_im = dst_im.resize((nw, nh), Image.Resampling.LANCZOS)

            arr_s = np.asarray(src_im, dtype=np.float32)
            arr_d = np.asarray(dst_im, dtype=np.float32)
            px_diff = np.abs(arr_d - arr_s).mean(axis=2)  # (H, W) in [0, 255]

            unchanged_frac = float((px_diff <= unchanged_tol).mean())
            changed_frac = float((px_diff > max(unchanged_tol * 2.0, 16.0)).mean())

            if min_unchanged_frac > 0.0 and unchanged_frac < min_unchanged_frac:
                rejected_bg += 1
                continue
            if min_changed_frac > 0.0 and changed_frac < min_changed_frac:
                rejected_noop += 1
                continue

            # Optional near-identical background snap to guarantee zero drift outside edit
            if snap_unchanged_tol > 0.0:
                keep_src = px_diff <= snap_unchanged_tol
                arr_d_out = np.where(keep_src[:, :, None], arr_s, arr_d).round().clip(0, 255).astype(np.uint8)
                dst_im = Image.fromarray(arr_d_out, mode="RGB")

            fname = f"{kept:06d}.jpg"
            src_rel = f"src/{fname}"
            dst_rel = f"dst/{fname}"
            src_im.save(out / src_rel, quality=jpeg_quality)
            dst_im.save(out / dst_rel, quality=jpeg_quality)

            aug_raw = row.get("augmented_instructions") or []
            if isinstance(aug_raw, str):
                aug_list = [aug_raw.strip()] if aug_raw.strip() else []
            elif isinstance(aug_raw, list):
                aug_list = [str(x).strip() for x in aug_raw if str(x).strip()]
            else:
                aug_list = []

            rec = {
                "src": src_rel,
                "dst": dst_rel,
                "instruction": instr,
                "augmented_instructions": aug_list,
                "category": str(row.get("category") or ""),
                "kind": str(row.get("kind") or ""),
                "unchanged_frac": round(unchanged_frac, 4),
                "changed_frac": round(changed_frac, 4),
            }
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            pbar.update(1)

    pbar.close()
    print(
        f"Prepared {kept} NHR-Edit pairs in {out} (scanned={scanned}, "
        f"rejected_size={rejected_size}, rejected_bg={rejected_bg}, rejected_noop={rejected_noop})"
    )
    return out


def main():
    parser = argparse.ArgumentParser(description="Stream and filter a local NHR-Edit subset.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for src/, dst/, metadata.jsonl")
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--repo-id", type=str, default="iitolstykh/NHR-Edit")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--min-unchanged-frac", type=float, default=0.45, help="Min fraction of pixels within unchanged-tol")
    parser.add_argument("--unchanged-tol", type=float, default=6.0, help="Mean RGB diff threshold [0..255] for unchanged pixel")
    parser.add_argument("--min-changed-frac", type=float, default=0.03, help="Min fraction of visibly edited pixels")
    parser.add_argument("--snap-unchanged-tol", type=float, default=0.0, help="If >0, snap pixels with diff<=tol back to src")
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_nhr_edit_subset(
        out_dir=args.out_dir,
        num_samples=args.num_samples,
        repo_id=args.repo_id,
        split=args.split,
        min_unchanged_frac=args.min_unchanged_frac,
        unchanged_tol=args.unchanged_tol,
        min_changed_frac=args.min_changed_frac,
        snap_unchanged_tol=args.snap_unchanged_tol,
        max_side=args.max_side,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
