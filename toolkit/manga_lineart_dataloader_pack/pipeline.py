"""On-the-fly Manga (Denoised -> Bucket Crop -> Lineart) Dataset & DataLoader.

Pipeline per sample:
  1. Load RGB page on CPU DataLoader worker
  2. Pick a Qwen-Image 2.1 compatible bucket (H, W) (all divisible by 32, area ~ 512^2)
  3. Sample a crop (+ halo=4 context for exact parity with full-page denoising)
  4. Run CSP JPEG denoiser on GPU, then crop to exact (H, W) bucket
  5. Run 4x4 multi-patch histogram pre-filter (rejects pure white/black/blank/flat)
  6. Run MangaLineExtraction_PyTorch (erika.pth, AMP FP16, Hann-window stitched if > patch_size)
     + auto white/black levels
  7. Run meaningful-change post-filter (rejects sparse lines / trivial screentone change)
  8. Group accepted samples by bucket (H, W) and yield clean training batches!
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .buckets import make_qwen_buckets, select_bucket
from .classifier import MultiPatchHistogramClassifier, PatchFilterConfig
from .draft_filter import DINOv3DraftFilter
from .models import CSPJpegDenoiser, MangaLineExtractor, load_jpeg_denoiser

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class RawMangaPageDataset(Dataset):
    """CPU-side dataset scanning FOLDER/IMAGE and returning decoded uint8 RGB pages."""

    def __init__(self, root: Union[str, Path], recursive: bool = True, skip_edge_pages: int = 0):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")
        self.skip_edge_pages = max(0, int(skip_edge_pages))
        self.paths: List[Path] = []
        self.folder_to_paths: Dict[str, List[Path]] = {}
        if recursive:
            for folder in sorted(p for p in self.root.iterdir() if p.is_dir()):
                folder_imgs = [
                    f for f in sorted(folder.iterdir())
                    if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
                ]
                if folder_imgs:
                    # Drop volume edge pages (covers, ToC, author notes, colophons) when folder is large enough
                    if self.skip_edge_pages > 0 and len(folder_imgs) > self.skip_edge_pages * 2 + 10:
                        folder_imgs = folder_imgs[self.skip_edge_pages : -self.skip_edge_pages]
                    self.folder_to_paths[folder.name] = folder_imgs
                    self.paths.extend(folder_imgs)
        if not self.paths:
            # Fallback to flat directory of images
            self.paths = sorted(
                f for f in self.root.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            )
            if self.paths:
                self.folder_to_paths[self.root.name] = list(self.paths)
        if not self.paths:
            raise ValueError(f"No images found under {self.root}")

    def __len__(self) -> int:
        return len(self.paths)

    @staticmethod
    def load_page(path: Path) -> Dict[str, object]:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            rgb = np.array(im, dtype=np.uint8, copy=True)
        return {
            "rgb": rgb,
            "path": str(path),
            "folder": path.parent.name,
            "stem": path.stem,
        }

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return self.load_page(self.paths[idx])


def _identity_collate(items):
    return items


class OnTheFlyMangaLineartLoader:
    """Iterable on-the-fly dataloader yielding bucket-aligned (target, lineart) batches.

    Every yielded batch is a dict with:
      - ``"target"``:   ``(B, C, H, W)`` float32 tensor (denoised manga crop)
      - ``"lineart"``:  ``(B, C, H, W)`` float32 tensor (extracted lineart crop)
      - ``"bucket"``:   ``(H, W)`` tuple (both divisible by 32)
      - ``"paths"``:    list[str]
      - ``"folders"``:  list[str]
      - ``"metrics"``:  list[dict] (pre + post filter diagnostics)
    """

    def __init__(
        self,
        root: Union[str, Path],
        batch_size: int = 4,
        base_res: int = 512,
        bucket_step: int = 32,
        max_aspect_ratio: float = 2.0,
        buckets: Optional[Sequence[Tuple[int, int]]] = None,
        bucket_mode: str = "random_fitting",
        crops_per_page: int = 1,
        max_crop_retries: int = 4,
        sampling_mode: Literal["manga_round_robin", "flat"] = "manga_round_robin",
        max_pages_per_manga_hit: int = 8,
        skip_edge_pages: int = 5,
        allow_upscale: bool = False,
        device: Union[str, torch.device] = "cuda",
        out_channels: Literal[1, 3] = 3,
        value_range: Literal["neg1_1", "0_1"] = "neg1_1",
        force_grayscale: bool = True,
        preserve_grayscale_target: bool = True,
        denoiser_tile_size: int = 256,
        denoiser_strength: float = 1.0,
        line_patch_size: int = 512,
        line_stride: int = 384,
        use_amp: bool = True,
        auto_levels: bool = True,
        filter_config: Optional[PatchFilterConfig] = None,
        pre_filter: Literal["vit_small_plus", "histogram", "none"] = "vit_small_plus",
        use_histogram_gate: bool = True,
        draft_filter_mode: Literal["both", "dense", "head"] = "both",
        draft_min_mean_change: float = 0.12,
        draft_min_mean_diff: float = 0.04,
        draft_min_mean_ink: float = 0.03,
        draft_accept_thresh: float = 0.94,
        draft_head_weights: Optional[Union[str, Path]] = None,
        enable_post_filter: bool = False,
        mask_patch_size: int = 16,
        mask_mode: Literal["mixed", "brush", "deformed_patch", "patch"] = "mixed",
        mask_ratio_range: Tuple[float, float] = (0.15, 0.50),
        full_lineart_prob: float = 0.0,
        min_masked_change: float = 0.05,
        max_mask_retries: int = 8,
        flip_x: bool = False,
        flip_y: bool = False,
        num_workers: int = 2,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: Optional[int] = None,
        denoiser_weights: Optional[Union[str, Path]] = None,
        line_weights: Optional[Union[str, Path]] = None,
    ):
        self.dataset = RawMangaPageDataset(root, skip_edge_pages=skip_edge_pages)
        self.batch_size = batch_size
        self.buckets = (
            list(buckets)
            if buckets is not None
            else make_qwen_buckets(base_res=base_res, step=bucket_step, max_aspect_ratio=max_aspect_ratio)
        )
        self.bucket_mode = bucket_mode
        self.crops_per_page = crops_per_page
        self.max_crop_retries = max_crop_retries
        self.sampling_mode = sampling_mode
        self.max_pages_per_manga_hit = max(1, int(max_pages_per_manga_hit))
        self.allow_upscale = bool(allow_upscale)
        self.device = torch.device(device)
        self.out_channels = out_channels
        self.value_range = value_range
        self.force_grayscale = force_grayscale
        self.preserve_grayscale_target = preserve_grayscale_target
        self.pre_filter_kind = pre_filter
        self.use_histogram_gate = bool(use_histogram_gate)
        self.draft_filter_mode = draft_filter_mode
        self.draft_min_mean_diff = float(draft_min_mean_diff)
        self.draft_min_mean_ink = float(draft_min_mean_ink)
        self.enable_post_filter = enable_post_filter
        self.flip_x = flip_x
        self.flip_y = flip_y
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = (
            random.SystemRandom().randint(0, 2**31 - 1)
            if seed is None
            else int(seed)
        )
        self._epoch = 0

        self.denoiser: CSPJpegDenoiser = load_jpeg_denoiser(
            weights_path=denoiser_weights,
            device=self.device,
            tile_size=denoiser_tile_size,
            strength=denoiser_strength,
        )
        self.line_extractor = MangaLineExtractor(
            weights_path=line_weights,
            device=self.device,
            patch_size=line_patch_size,
            stride=line_stride,
            use_amp=use_amp,
            auto_levels=auto_levels,
        )
        self.classifier = MultiPatchHistogramClassifier(filter_config)
        self.draft_filter: Optional[DINOv3DraftFilter] = None
        if pre_filter == "vit_small_plus":
            self.draft_filter = DINOv3DraftFilter(
                head_weights=draft_head_weights,
                device=self.device,
                mode=draft_filter_mode,
                min_mean_change=draft_min_mean_change,
                accept_thresh=draft_accept_thresh,
                use_amp=use_amp,
            )
        elif pre_filter not in ("histogram", "none"):
            raise ValueError(f"Unknown pre_filter: {pre_filter!r}")
        self.stats: Dict[str, int] = defaultdict(int)
        self.mask_patch_size = mask_patch_size
        self.mask_mode = mask_mode
        self.mask_ratio_range = mask_ratio_range
        self.full_lineart_prob = float(full_lineart_prob)
        self.min_masked_change = min_masked_change
        self.max_mask_retries = max_mask_retries

    def _to_output_tensor(self, img_u8: np.ndarray) -> torch.Tensor:
        """Convert (H, W) or (H, W, 3) uint8 array into (C, H, W) float32 tensor."""
        if img_u8.ndim == 2:
            t = torch.from_numpy(img_u8).to(torch.float32).unsqueeze(0)
            if self.out_channels == 3:
                t = t.repeat(3, 1, 1)
        else:
            if self.out_channels == 1:
                gray = (
                    0.299 * img_u8[:, :, 0].astype(np.float32)
                    + 0.587 * img_u8[:, :, 1].astype(np.float32)
                    + 0.114 * img_u8[:, :, 2].astype(np.float32)
                )
                t = torch.from_numpy(gray).unsqueeze(0)
            else:
                t = torch.from_numpy(img_u8).permute(2, 0, 1).to(torch.float32)
        if self.value_range == "neg1_1":
            return t / 127.5 - 1.0
        return t / 255.0

    def _denoise_crop_exact(self, rgb_u8: np.ndarray, y0: int, x0: int, bh: int, bw: int) -> Tuple[np.ndarray, torch.Tensor]:
        """Denoise the crop region (+ halo=4 context for exact full-page parity), then slice to (bh, bw).

        Returns:
          - ``target_u8``: (bh, bw) grayscale or (bh, bw, 3) RGB uint8
          - ``gray_f32_gpu``: (bh, bw) float32 tensor in [0, 255] on self.device
        """
        H, W, _ = rgb_u8.shape
        halo = self.denoiser.halo
        # Extract crop + halo context, replicate-padding only if touching page border
        cy0 = max(0, y0 - halo)
        cx0 = max(0, x0 - halo)
        cy1 = min(H, y0 + bh + halo)
        cx1 = min(W, x0 + bw + halo)

        patch_rgb = rgb_u8[cy0:cy1, cx0:cx1]
        is_gray_src = self.preserve_grayscale_target and (
            np.array_equal(patch_rgb[:, :, 0], patch_rgb[:, :, 1])
            and np.array_equal(patch_rgb[:, :, 1], patch_rgb[:, :, 2])
        )

        t = (
            torch.from_numpy(patch_rgb)
            .to(device=self.device, dtype=torch.float32)
            .permute(2, 0, 1)
            / 127.5
            - 1.0
        )
        clean = self.denoiser.forward(t)  # (3, ch, cw) in [-1, 1]
        oy = y0 - cy0
        ox = x0 - cx0
        clean = clean[:, oy : oy + bh, ox : ox + bw]

        clean_255 = ((clean + 1.0) * 127.5).clamp_(0.0, 255.0)
        gray_255 = (
            0.299 * clean_255[0] + 0.587 * clean_255[1] + 0.114 * clean_255[2]
        ).clamp_(0.0, 255.0)

        if self.force_grayscale or is_gray_src or self.out_channels == 1:
            target_u8 = gray_255.round().to(torch.uint8).cpu().numpy()
        else:
            target_u8 = clean_255.round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        return target_u8, gray_255

    def _process_one_crop(
        self,
        rgb_u8: np.ndarray,
        bucket: Tuple[int, int],
        rng: random.Random,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, Dict[str, float]]]:
        bh, bw = bucket
        H, W, _ = rgb_u8.shape
        # Never scale/resample screentone by default: skip pages smaller than the bucket
        if H < bh or W < bw:
            if not self.allow_upscale:
                self.stats["page_too_small"] += 1
                return None
            scale = max(bh / max(H, 1), bw / max(W, 1))
            nh, nw = max(bh, int(round(H * scale))), max(bw, int(round(W * scale)))
            rgb_u8 = np.array(
                Image.fromarray(rgb_u8, "RGB").resize((nw, nh), Image.Resampling.BICUBIC),
                dtype=np.uint8,
            )
            H, W, _ = rgb_u8.shape

        for _ in range(self.max_crop_retries):
            y0 = rng.randint(0, H - bh)
            x0 = rng.randint(0, W - bw)

            # Step 1 & 2: JPEG denoise -> crop to bucket
            target_u8, gray_255_gpu = self._denoise_crop_exact(rgb_u8, y0, x0, bh, bw)

            # Fast GPU patch-only pre-filter (before running erika.pth!)
            pre_m: Dict[str, float] = {}
            change_map_s16: Optional[np.ndarray] = None
            if self.pre_filter_kind == "vit_small_plus" and self.draft_filter is not None:
                # Stage 1 (0.5ms GPU): fast 4x4 histogram gate rejects blank margins / flat text pages
                if self.use_histogram_gate:
                    ok_hist, reason_hist, _ = self.classifier.check_pre_tensor(gray_255_gpu)
                    if not ok_hist:
                        self.stats[reason_hist] += 1
                        continue

                # Stage 2 (9.6ms GPU): DINOv3 semantic head + dense detail check
                dense_pred, mean_change, accept_prob = self.draft_filter.predict(gray_255_gpu)
                mean_diff = float(dense_pred[1].mean().item())
                mean_ink = float(dense_pred[2].mean().item())
                pre_m = {
                    "draft_mean_change": round(mean_change, 4),
                    "draft_mean_diff": round(mean_diff, 4),
                    "draft_mean_ink": round(mean_ink, 4),
                    "draft_accept_prob": round(accept_prob, 4),
                }
                if self.draft_filter_mode == "both":
                    if accept_prob < self.draft_filter.accept_thresh:
                        self.stats["pre:draft_head_reject"] += 1
                        continue
                    if mean_change < self.draft_filter.min_mean_change:
                        self.stats["pre:low_change"] += 1
                        continue
                    if mean_diff < self.draft_min_mean_diff:
                        self.stats["pre:low_diff"] += 1
                        continue
                    if mean_ink < self.draft_min_mean_ink:
                        self.stats["pre:low_ink"] += 1
                        continue
                elif self.draft_filter_mode == "dense":
                    if mean_change < self.draft_filter.min_mean_change:
                        self.stats["pre:low_change"] += 1
                        continue
                else:
                    if accept_prob < self.draft_filter.accept_thresh:
                        self.stats["pre:draft_head_reject"] += 1
                        continue
                change_map_s16 = dense_pred[0].cpu().numpy()
            elif self.pre_filter_kind == "histogram":
                ok_pre, reason_pre, pre_m = self.classifier.check_pre_tensor(gray_255_gpu)
                if not ok_pre:
                    self.stats[reason_pre] += 1
                    continue

            # Step 3: Extract lineart (erika.pth + AMP + Hann stitching if > patch_size)
            line_u8 = self.line_extractor.extract(gray_255_gpu)

            # Optional expensive post-filter (off by default)
            post_m: Dict[str, float] = {}
            if self.enable_post_filter:
                gray_u8 = (
                    target_u8
                    if target_u8.ndim == 2
                    else gray_255_gpu.round().to(torch.uint8).cpu().numpy()
                )
                ok_post, reason_post, post_m = self.classifier.check_post(gray_u8, line_u8)
                if not ok_post:
                    self.stats[reason_post] += 1
                    continue

            # Step 4: Sample inpainting mask (or full lineart pair)
            if self.full_lineart_prob > 0.0 and rng.random() < self.full_lineart_prob:
                P = self.mask_patch_size
                pixel_mask = np.ones((bh, bw), dtype=np.float32)
                patch_mask = np.ones((bh // P, bw // P), dtype=np.float32)
                mask_style = "full_lineart"
            else:
                mask_result = self._sample_inpaint_mask(bh, bw, rng, change_map_s16)
                if mask_result is None:
                    self.stats["mask:no_change_in_masked"] += 1
                    continue
                pixel_mask, patch_mask, mask_style = mask_result

            # Optional synchronized flips on target, lineart, and masks
            if self.flip_x and rng.random() < 0.5:
                target_u8 = np.ascontiguousarray(np.flip(target_u8, axis=1))
                line_u8 = np.ascontiguousarray(np.flip(line_u8, axis=1))
                pixel_mask = np.ascontiguousarray(np.flip(pixel_mask, axis=1))
                patch_mask = np.ascontiguousarray(np.flip(patch_mask, axis=1))
            if self.flip_y and rng.random() < 0.5:
                target_u8 = np.ascontiguousarray(np.flip(target_u8, axis=0))
                line_u8 = np.ascontiguousarray(np.flip(line_u8, axis=0))
                pixel_mask = np.ascontiguousarray(np.flip(pixel_mask, axis=0))
                patch_mask = np.ascontiguousarray(np.flip(patch_mask, axis=0))

            self.stats["accept"] += 1
            metrics = {
                **pre_m,
                **post_m,
                "mask_style": mask_style,
                "mask_ratio": round(float(pixel_mask.mean()), 4),
            }
            return target_u8, line_u8, pixel_mask, patch_mask, metrics

        self.stats["page_exhausted"] += 1
        return None

    def _make_patch_mask(self, bh: int, bw: int, ratio: float, rng: random.Random) -> np.ndarray:
        P = self.mask_patch_size
        gh, gw = bh // P, bw // P
        n = gh * gw
        k = max(1, min(n, int(round(n * ratio))))
        pm = np.zeros(n, dtype=np.float32)
        pm[rng.sample(range(n), k)] = 1.0
        pm = pm.reshape(gh, gw)
        return np.repeat(np.repeat(pm, P, axis=0), P, axis=1)

    def _make_deformed_patch_mask(self, bh: int, bw: int, ratio: float, rng: random.Random) -> np.ndarray:
        """Start from clustered 16x16 patches, then smoothly warp & blur-threshold into organic blobs."""
        P = self.mask_patch_size
        gh, gw = bh // P, bw // P
        # Generate smooth low-freq random field at patch resolution so patches cluster organically
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        coarse = np_rng.random((max(2, gh // 2), max(2, gw // 2)), dtype=np.float32)
        field_img = Image.fromarray((coarse * 255.0).astype(np.uint8), mode="L").resize(
            (gw, gh), Image.Resampling.BICUBIC
        )
        field = np.asarray(field_img, dtype=np.float32) / 255.0
        # Mix 60% clustered field + 40% per-patch noise
        score = 0.6 * field + 0.4 * np_rng.random((gh, gw), dtype=np.float32)
        thresh = float(np.quantile(score, 1.0 - ratio))
        pm = (score >= thresh).astype(np.uint8) * 255

        # Upscale to pixel resolution and deform boundaries with smooth random displacement + blur-threshold
        raw_px = Image.fromarray(pm, mode="L").resize((bw, bh), Image.Resampling.NEAREST)
        blur_r = rng.uniform(5.0, 12.0)
        blurred = np.asarray(raw_px.filter(ImageFilter.GaussianBlur(radius=blur_r)), dtype=np.float32) / 255.0
        # Add gentle low-frequency boundary wobble so straight edges become hand-drawn curves
        wobble_c = np_rng.normal(0.0, 0.16, size=(max(4, bh // 32), max(4, bw // 32))).astype(np.float32)
        wobble = (
            np.asarray(
                Image.fromarray(np.clip((wobble_c + 0.5) * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
                    (bw, bh), Image.Resampling.BICUBIC
                ),
                dtype=np.float32,
            )
            / 255.0
            - 0.5
        )
        # Quantile threshold AFTER blur + wobble so final coverage hits target ratio accurately
        combined = blurred + wobble
        q_thresh = float(np.quantile(combined, 1.0 - ratio))
        deformed = (combined >= q_thresh).astype(np.float32)
        return deformed

    def _make_brush_mask(
        self, bh: int, bw: int, ratio: float, max_ratio: float, rng: random.Random
    ) -> np.ndarray:
        """Draw synthetic freeform artist brush strokes, strictly capped <= max_ratio."""
        canvas = Image.new("L", (bw, bh), 0)
        max_strokes = 28
        for _ in range(max_strokes):
            cand = canvas.copy()
            draw = ImageDraw.Draw(cand)
            n_pts = rng.randint(3, 6)
            brush_w = rng.randint(20, max(32, min(bh, bw) // 6))
            r = brush_w // 2
            x = rng.randint(0, bw - 1)
            y = rng.randint(0, bh - 1)
            pts = [(x, y)]
            angle = rng.uniform(0.0, 2.0 * np.pi)
            for _ in range(n_pts - 1):
                angle += rng.uniform(-1.1, 1.1)
                step = rng.uniform(min(bh, bw) * 0.07, min(bh, bw) * 0.22)
                x = int(np.clip(x + np.cos(angle) * step, 0, bw - 1))
                y = int(np.clip(y + np.sin(angle) * step, 0, bh - 1))
                pts.append((x, y))
            draw.line(pts, fill=255, width=brush_w, joint="curve")
            for px, py in pts:
                draw.ellipse((px - r, py - r, px + r, py + r), fill=255)
            cov = float((np.asarray(cand, dtype=np.uint8) > 127).mean())
            if cov > max_ratio:
                # Reject overshooting stroke; stop if already near target, else try a smaller stroke
                cur_cov = float((np.asarray(canvas, dtype=np.uint8) > 127).mean())
                if cur_cov >= ratio * 0.85:
                    break
                continue
            canvas = cand
            if cov >= ratio:
                break
        return (np.asarray(canvas, dtype=np.uint8) > 127).astype(np.float32)

    def _sample_inpaint_mask(
        self,
        bh: int,
        bw: int,
        rng: random.Random,
        change_map_s16: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
        """Sample pixel mask (bh, bw) + patch mask (bh//P, bw//P), strictly enforcing ratio AFTER transform."""
        P = self.mask_patch_size
        gh, gw = bh // P, bw // P
        lo, hi = self.mask_ratio_range

        for _ in range(max(1, self.max_mask_retries)):
            ratio = rng.uniform(lo, hi)
            if self.mask_mode == "mixed":
                roll = rng.random()
                style = "brush" if roll < 0.40 else ("deformed_patch" if roll < 0.80 else "patch")
            else:
                style = self.mask_mode

            if style == "brush":
                px_mask = self._make_brush_mask(bh, bw, ratio, hi, rng)
            elif style == "deformed_patch":
                px_mask = self._make_deformed_patch_mask(bh, bw, ratio, rng)
            elif style == "patch":
                px_mask = self._make_patch_mask(bh, bw, ratio, rng)
            else:
                raise ValueError(f"Unknown mask_mode: {style}")

            # Strictly enforce [lo, hi] AFTER stroke / blobification transform
            actual_cov = float(px_mask.mean())
            if actual_cov < lo or actual_cov > hi:
                continue

            # Downsample pixel mask to patch-level coverage (gh, gw) in [0, 1]
            pm = px_mask.reshape(gh, P, gw, P).mean(axis=(1, 3)).astype(np.float32)

            if change_map_s16 is not None and self.min_masked_change > 0.0 and change_map_s16.shape == (gh, gw):
                w_sum = float(pm.sum())
                if w_sum <= 1e-6:
                    continue
                masked_chg = float((change_map_s16 * pm).sum() / w_sum)
                if masked_chg < self.min_masked_change:
                    continue
            return px_mask, pm, style
        return None

    def _pack_batch(self, bucket: Tuple[int, int], items: List[dict]) -> Dict[str, object]:
        targets = torch.stack([self._to_output_tensor(x["target_u8"]) for x in items], dim=0)
        linearts = torch.stack([self._to_output_tensor(x["line_u8"]) for x in items], dim=0)
        masks = torch.stack(
            [torch.from_numpy(x["pixel_mask"]).unsqueeze(0) for x in items], dim=0
        )  # (B, 1, H, W)
        patch_masks = torch.stack(
            [torch.from_numpy(x["patch_mask"]).unsqueeze(0) for x in items], dim=0
        )  # (B, 1, H/16, W/16)
        # Input (A): masked region uses synthetic lineart; unmasked keeps real screentone
        inputs = masks * linearts + (1.0 - masks) * targets
        return {
            "input": inputs,            # (B, C, H, W) A: partial lineart + screentone context
            "target": targets,          # (B, C, H, W) B: full ground-truth screentone
            "lineart": linearts,        # (B, C, H, W) full synthetic lineart
            "mask": masks,              # (B, 1, H, W) 1.0 = flipped to lineart (inpaint region)
            "patch_mask": patch_masks,  # (B, 1, H/16, W/16) fractional patch coverage
            "bucket": bucket,
            "paths": [x["path"] for x in items],
            "folders": [x["folder"] for x in items],
            "metrics": [x["metrics"] for x in items],
        }

    def _iter_manga_round_robin(self, rng: random.Random) -> Iterator[Dict[str, object]]:
        """Visit every manga folder in shuffled order, drawing random pages until a hit."""
        bucket_queues: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
        manga_names = list(self.dataset.folder_to_paths.keys())
        if self.shuffle:
            rng.shuffle(manga_names)

        for manga in manga_names:
            pages = list(self.dataset.folder_to_paths[manga])
            if self.shuffle:
                rng.shuffle(pages)

            hits = 0
            max_tries = min(len(pages), self.max_pages_per_manga_hit * max(1, self.crops_per_page))
            for page_path in pages[:max_tries]:
                try:
                    page = self.dataset.load_page(page_path)
                except Exception:
                    self.stats["page_decode_error"] += 1
                    continue
                rgb_u8 = page["rgb"]
                H, W, _ = rgb_u8.shape
                bucket = select_bucket(H, W, self.buckets, rng, mode=self.bucket_mode)
                result = self._process_one_crop(rgb_u8, bucket, rng)
                if result is None:
                    continue
                target_u8, line_u8, pixel_mask, patch_mask, metrics = result
                q = bucket_queues[bucket]
                q.append(
                    {
                        "target_u8": target_u8,
                        "line_u8": line_u8,
                        "pixel_mask": pixel_mask,
                        "patch_mask": patch_mask,
                        "path": page["path"],
                        "folder": page["folder"],
                        "metrics": metrics,
                    }
                )
                hits += 1
                if len(q) >= self.batch_size:
                    batch_items = q[: self.batch_size]
                    bucket_queues[bucket] = q[self.batch_size :]
                    yield self._pack_batch(bucket, batch_items)
                if hits >= self.crops_per_page:
                    break

            if hits == 0:
                self.stats["manga_exhausted"] += 1

        if not self.drop_last:
            for bucket, q in bucket_queues.items():
                if q:
                    yield self._pack_batch(bucket, q)

    def __iter__(self) -> Iterator[Dict[str, object]]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        self.stats.clear()

        if self.sampling_mode == "manga_round_robin" and len(self.dataset.folder_to_paths) > 1:
            yield from self._iter_manga_round_robin(rng)
            return

        cpu_loader = DataLoader(
            self.dataset,
            batch_size=1,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            collate_fn=_identity_collate,
            persistent_workers=False,
        )
        bucket_queues: Dict[Tuple[int, int], List[dict]] = defaultdict(list)

        for page_list in cpu_loader:
            page = page_list[0]
            rgb_u8 = page["rgb"]
            H, W, _ = rgb_u8.shape

            for _ in range(self.crops_per_page):
                bucket = select_bucket(H, W, self.buckets, rng, mode=self.bucket_mode)
                result = self._process_one_crop(rgb_u8, bucket, rng)
                if result is None:
                    continue
                target_u8, line_u8, pixel_mask, patch_mask, metrics = result
                q = bucket_queues[bucket]
                q.append(
                    {
                        "target_u8": target_u8,
                        "line_u8": line_u8,
                        "pixel_mask": pixel_mask,
                        "patch_mask": patch_mask,
                        "path": page["path"],
                        "folder": page["folder"],
                        "metrics": metrics,
                    }
                )
                if len(q) >= self.batch_size:
                    batch_items = q[: self.batch_size]
                    bucket_queues[bucket] = q[self.batch_size :]
                    yield self._pack_batch(bucket, batch_items)

        if not self.drop_last:
            for bucket, q in bucket_queues.items():
                if q:
                    yield self._pack_batch(bucket, q)
