"""Fast, non-hanging downloader & pixel-consistency filter for iitolstykh/NHR-Edit.

Features:
  - Reuses any locally cached Parquet shards under Hugging Face cache first (zero re-download / 429s).
  - Writes original raw image bytes directly without JPEG re-encoding whenever no resize/snap is needed.
  - Passes HF_TOKEN for authenticated Hub access.
  - Writes metadata.jsonl atomically so interrupted runs never leave an empty 0-line file behind.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


def _extract_raw_bytes(cell) -> Optional[bytes]:
    if isinstance(cell, dict):
        b = cell.get("bytes")
        if isinstance(b, (bytes, bytearray)):
            return bytes(b)
    elif isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    return None


def _detect_ext(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if raw.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return ".webp"
    return ".png"


def _decode_pil(cell) -> Tuple[Optional[Image.Image], Optional[bytes]]:
    if cell is None:
        return None, None
    raw = _extract_raw_bytes(cell)
    if raw is not None:
        return Image.open(io.BytesIO(raw)).convert("RGB"), raw
    if isinstance(cell, Image.Image):
        return cell.convert("RGB"), None
    if isinstance(cell, dict):
        p = cell.get("path")
        if p and os.path.isfile(p):
            raw_b = Path(p).read_bytes()
            return Image.open(io.BytesIO(raw_b)).convert("RGB"), raw_b
    return None, None


def _process_row(
    row: Dict[str, object],
    min_unchanged_frac: float,
    unchanged_tol: float,
    min_changed_frac: float,
    snap_unchanged_tol: float,
    max_side: int,
) -> Tuple[str, Optional[Tuple[object, object, str, str, dict]]]:
    src_im, src_raw = _decode_pil(row.get("source_image"))
    dst_im, dst_raw = _decode_pil(row.get("edited_image"))
    instr = str(row.get("edit_instruction") or "").strip()
    if src_im is None or dst_im is None or not instr:
        return "invalid", None

    if src_im.size != dst_im.size:
        return "size", None

    modified = False
    if max_side > 0 and max(src_im.size) > max_side:
        scale = max_side / max(src_im.size)
        nw = max(64, int(round(src_im.width * scale)))
        nh = max(64, int(round(src_im.height * scale)))
        src_im = src_im.resize((nw, nh), Image.Resampling.LANCZOS)
        dst_im = dst_im.resize((nw, nh), Image.Resampling.LANCZOS)
        modified = True

    arr_s = np.asarray(src_im, dtype=np.float32)
    arr_d = np.asarray(dst_im, dtype=np.float32)
    px_diff = np.abs(arr_d - arr_s).mean(axis=2)

    unchanged_frac = float((px_diff <= unchanged_tol).mean())
    changed_frac = float((px_diff > max(unchanged_tol * 2.0, 16.0)).mean())

    if min_unchanged_frac > 0.0 and unchanged_frac < min_unchanged_frac:
        return "bg", None
    if min_changed_frac > 0.0 and changed_frac < min_changed_frac:
        return "noop", None

    if snap_unchanged_tol > 0.0:
        keep_src = px_diff <= snap_unchanged_tol
        arr_d_out = np.where(keep_src[:, :, None], arr_s, arr_d).round().clip(0, 255).astype(np.uint8)
        dst_im = Image.fromarray(arr_d_out, mode="RGB")
        modified = True

    aug_raw = row.get("augmented_instructions") or []
    if isinstance(aug_raw, str):
        aug_list = [aug_raw.strip()] if aug_raw.strip() else []
    elif isinstance(aug_raw, list):
        aug_list = [str(x).strip() for x in aug_raw if str(x).strip()]
    else:
        aug_list = []

    meta = {
        "instruction": instr,
        "augmented_instructions": aug_list,
        "category": str(row.get("category") or ""),
        "kind": str(row.get("kind") or ""),
        "unchanged_frac": round(unchanged_frac, 4),
        "changed_frac": round(changed_frac, 4),
    }

    # Copy original raw bytes directly whenever pixels were not resized/snapped (zero re-encoding loss)
    if not modified and src_raw is not None and dst_raw is not None:
        return "ok", (src_raw, dst_raw, _detect_ext(src_raw), _detect_ext(dst_raw), meta)
    return "ok", (src_im, dst_im, ".png", ".png", meta)


def _find_cached_shards(repo_id: str) -> List[str]:
    slug = "datasets--" + repo_id.replace("/", "--")
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_dir = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", hf_home / "hub"))
    pattern = str(hub_dir / slug / "snapshots" / "*" / "**" / "*.parquet")
    found = sorted(set(glob.glob(pattern, recursive=True)))
    # Keep only readable non-empty files
    return [p for p in found if os.path.isfile(p) and os.path.getsize(p) > 0]


def prepare_nhr_edit_subset(
    out_dir: str | Path,
    num_samples: int = 2000,
    repo_id: str = "iitolstykh/NHR-Edit",
    split: str = "train",
    min_unchanged_frac: float = 0.45,
    unchanged_tol: float = 6.0,
    min_changed_frac: float = 0.005,
    snap_unchanged_tol: float = 0.0,
    max_side: int = 0,
    seed: int = 42,
    num_threads: int = 8,
) -> Path:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from tqdm import tqdm

    out = Path(out_dir)
    # Clear existing partial/old subset cleanly before regenerating
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    src_dir = out / "src"
    dst_dir = out / "dst"
    src_dir.mkdir(parents=True, exist_ok=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    meta_tmp = out / "metadata.jsonl.tmp"
    meta_path = out / "metadata.jsonl"

    rng = random.Random(seed)
    token = os.environ.get("HF_TOKEN")

    # 1. Reuse any locally cached Parquet shards first (zero network calls!)
    local_shards = _find_cached_shards(repo_id)
    if local_shards:
        rng.shuffle(local_shards)
        print(f"Found {len(local_shards)} locally cached shard(s) for {repo_id}; reusing first.")

    remote_shards: Optional[List[str]] = None

    def _shard_iter():
        for lp in local_shards:
            yield lp
        nonlocal remote_shards
        if remote_shards is None:
            api = HfApi(token=token)
            all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            cands = sorted(f for f in all_files if f.endswith(".parquet"))
            rng.shuffle(cands)
            local_names = {os.path.basename(p) for p in local_shards}
            remote_shards = [f for f in cands if os.path.basename(f) not in local_names]
        for pq_rel in remote_shards:
            yield hf_hub_download(repo_id=repo_id, filename=pq_rel, repo_type="dataset", token=token)

    kept = 0
    scanned = 0
    rejected = {"invalid": 0, "size": 0, "bg": 0, "noop": 0}
    needed_cols = ["source_image", "edited_image", "edit_instruction", "augmented_instructions", "category", "kind"]

    pbar = tqdm(total=num_samples, desc=f"Preparing {repo_id}")
    with meta_tmp.open("w", encoding="utf-8") as mf, ThreadPoolExecutor(max_workers=num_threads) as pool:
        for local_pq in _shard_iter():
            if kept >= num_samples:
                break
            pf = pq.ParquetFile(local_pq)
            avail_cols = [c for c in needed_cols if c in pf.schema_arrow.names]

            for batch in pf.iter_batches(batch_size=128, columns=avail_cols):
                if kept >= num_samples:
                    break
                rows: List[Dict[str, object]] = batch.to_pylist()
                rng.shuffle(rows)

                futures = [
                    pool.submit(
                        _process_row,
                        r,
                        min_unchanged_frac,
                        unchanged_tol,
                        min_changed_frac,
                        snap_unchanged_tol,
                        max_side,
                    )
                    for r in rows
                ]
                for fut in futures:
                    if kept >= num_samples:
                        break
                    scanned += 1
                    status, payload = fut.result()
                    if status != "ok" or payload is None:
                        rejected[status] = rejected.get(status, 0) + 1
                        continue

                    src_obj, dst_obj, src_ext, dst_ext, meta = payload
                    src_rel = f"src/{kept:06d}{src_ext}"
                    dst_rel = f"dst/{kept:06d}{dst_ext}"

                    if isinstance(src_obj, bytes):
                        (out / src_rel).write_bytes(src_obj)
                    else:
                        src_obj.save(out / src_rel)

                    if isinstance(dst_obj, bytes):
                        (out / dst_rel).write_bytes(dst_obj)
                    else:
                        dst_obj.save(out / dst_rel)

                    rec = {"src": src_rel, "dst": dst_rel, **meta}
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
                    pbar.update(1)

    pbar.close()
    if kept == 0:
        meta_tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Prepared 0 NHR-Edit pairs (scanned={scanned}, rejected={rejected})")
    meta_tmp.replace(meta_path)
    print(
        f"Prepared {kept} NHR-Edit pairs in {out} (scanned={scanned}, "
        f"rejected_size={rejected['size']}, rejected_bg={rejected['bg']}, "
        f"rejected_noop={rejected['noop']}, invalid={rejected['invalid']})"
    )
    return out


def main():
    parser = argparse.ArgumentParser(description="Fast shard reuse/download & filter for a local NHR-Edit subset.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for src/, dst/, metadata.jsonl")
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--repo-id", type=str, default="iitolstykh/NHR-Edit")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--min-unchanged-frac", type=float, default=0.45, help="Min fraction of pixels within unchanged-tol")
    parser.add_argument("--unchanged-tol", type=float, default=6.0, help="Mean RGB diff threshold [0..255] for unchanged pixel")
    parser.add_argument("--min-changed-frac", type=float, default=0.005, help="Min fraction of visibly edited pixels")
    parser.add_argument("--snap-unchanged-tol", type=float, default=0.0, help="If >0, snap pixels with diff<=tol back to src")
    parser.add_argument("--max-side", type=int, default=0, help="0 = keep original raw bytes untouched (zero re-encoding)")
    parser.add_argument("--num-threads", type=int, default=8)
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
        num_threads=args.num_threads,
        seed=args.seed,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
