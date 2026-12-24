"""Qwen-Image 2.1 compatible aspect-ratio bucket utilities."""

from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple

# Default 512^2-area buckets (all divisible by 32, compatible with Qwen-Image 2.1 / Wan2.1 VAE+patchify and res_skip)
DEFAULT_QWEN_512_BUCKETS: Tuple[Tuple[int, int], ...] = (
    (512, 512),  # 1:1
    (576, 448),  # ~4:3 (W x H -> stored as (H, W) below!)
)


def make_qwen_buckets(
    base_res: int = 512,
    step: int = 32,
    max_aspect_ratio: float = 2.0,
) -> List[Tuple[int, int]]:
    """Generate unique (height, width) buckets with area ~ base_res^2 and dims divisible by step.

    All returned (H, W) pairs satisfy:
      - H % step == 0 and W % step == 0 (step=32 satisfies 16 and 32 alignment)
      - 1 / max_aspect_ratio <= W / H <= max_aspect_ratio
    """
    if base_res % step != 0:
        raise ValueError(f"base_res ({base_res}) must be divisible by step ({step})")
    target_area = base_res * base_res
    min_dim = int(math.floor(math.sqrt(target_area / max_aspect_ratio) / step)) * step
    max_dim = int(math.ceil(math.sqrt(target_area * max_aspect_ratio) / step)) * step
    min_dim = max(step, min_dim)

    buckets = set()
    for h in range(min_dim, max_dim + 1, step):
        w_ideal = target_area / h
        w = max(step, int(round(w_ideal / step)) * step)
        ar = max(w / h, h / w)
        if ar <= max_aspect_ratio + 1e-6:
            buckets.add((h, w))
            buckets.add((w, h))
    buckets.add((base_res, base_res))
    return sorted(buckets, key=lambda hw: (hw[1] / hw[0], hw[0]))


def select_bucket(
    img_h: int,
    img_w: int,
    buckets: Sequence[Tuple[int, int]],
    rng: random.Random,
    mode: str = "random_fitting",
) -> Tuple[int, int]:
    """Choose a (bucket_h, bucket_w) for an image of size (img_h, img_w).

    - ``"random_fitting"``: uniformly samples among buckets that fit inside the image
      (falls back to closest-area bucket if image is smaller than all buckets).
    - ``"closest_aspect"``: picks the bucket with aspect ratio closest to the image.
    """
    if not buckets:
        raise ValueError("buckets must not be empty")
    if mode == "closest_aspect":
        img_ar = img_w / max(img_h, 1)
        return min(buckets, key=lambda hw: abs((hw[1] / hw[0]) - img_ar))
    if mode == "random_fitting":
        fitting = [hw for hw in buckets if hw[0] <= img_h and hw[1] <= img_w]
        if fitting:
            return rng.choice(fitting)
        img_ar = img_w / max(img_h, 1)
        return min(buckets, key=lambda hw: abs((hw[1] / hw[0]) - img_ar))
    raise ValueError(f"Unknown bucket selection mode: {mode}")
