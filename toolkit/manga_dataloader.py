"""Custom on-the-fly Manga Screentone DataLoader adapter for AI Toolkit.

Wraps ``toolkit.manga_lineart_dataloader_pack.OnTheFlyMangaLineartLoader`` so it
plugs directly into AI Toolkit's training loop (Qwen-Image 2.1, Qwen-Image-Edit,
FLUX Kontext, and any other control/edit diffusion model) via ``DataLoaderBatchDTO``.

Key behaviors:
  - Runs the full on-the-fly pipeline: CSP JPEG denoiser -> aspect-ratio bucket crop
    -> DINOv3 ViT-S+/16 drafting pre-filter (or histogram / none) -> erika.pth lineart
    extraction -> mixed inpainting mask pair (or full lineart pair).
  - Defaults to grayscale pairs converted to 3-channel grayscale ``(3, H, W)`` so
    standard 3-channel VAEs work out of the box (configurable via ``force_grayscale``
    and ``out_channels``).
  - Emits ``batch.tensor`` (target ground-truth screentone) in ``[-1, 1]`` and
    ``batch.control_tensor`` (input partial lineart + screentone context) in ``[0, 1]``,
    matching AI Toolkit's exact conventions.
  - Samples intentionally vague, varying-length screentone/manga completion prompts
    so the model generalizes without overfitting to specific scene descriptions.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, TYPE_CHECKING, Union

import torch

from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.manga_lineart_dataloader_pack import (
    OnTheFlyMangaLineartLoader,
    PatchFilterConfig,
    make_qwen_buckets,
)
from toolkit.print import print_acc

if TYPE_CHECKING:
    from toolkit.config_modules import DatasetConfig
    from toolkit.stable_diffusion_model import StableDiffusion


# 50 intentionally vague, varying-length prompts centered on screentone & manga completion.
# Deliberately omits scene/character/pattern specifics so the model generalizes across
# any manga page and relies on the visual lineart + surrounding screentone context.
DEFAULT_MANGA_SCREENTONE_PROMPTS: Tuple[str, ...] = (
    # Very short / terse (2-4 words)
    "Fill in the screentone",
    "Complete the screentone",
    "Finish the screentone",
    "Add screentone",
    "Apply screentone",
    "Screentone the manga",
    "Fill the screentone",
    "Finish the manga",
    "Complete the manga",
    "Fill in the manga",
    "Tone the lineart",
    "Add manga screentone",
    "Restore the screentone",
    "Inpaint the screentone",
    "Shade with screentone",
    # Short commands (5-8 words)
    "Finish the manga lineart with screentone",
    "Fill in the missing manga screentone",
    "Complete the screentone on this manga",
    "Add screentone to the manga lineart",
    "Apply manga screentone to the lineart",
    "Finish toning this manga page",
    "Fill in the unfinished manga areas",
    "Complete the unfinished manga lineart",
    "Fill the blank lineart with screentone",
    "Add appropriate screentone and manga shading",
    "Finish the screentone on the lineart",
    "Complete the missing screentone regions",
    "Apply halftone screentone to the manga",
    "Turn the raw lineart into toned manga",
    "Fill in the unshaded manga lineart",
    # Medium natural instructions (9-15 words)
    "Fill in the missing screentone on this manga page naturally.",
    "Complete the unfinished manga lineart by adding matching screentone.",
    "Finish applying screentone to the remaining lineart in this manga panel.",
    "Add screentone and shading to complete this black and white manga artwork.",
    "Fill in the screentone so the unfinished areas match the rest of the manga.",
    "Complete the manga page by filling in the bare lineart with screentone.",
    "Restore the missing screentone and tones across the unfinished lineart.",
    "Finish the manga illustration by adding consistent grayscale screentone.",
    "Apply manga screentone to the untoned regions while preserving the lineart.",
    "Complete the screentone work on this monochrome manga drawing.",
    # Slightly longer / varied phrasing (15-24 words)
    "Fill in the missing screentone on the unfinished lineart so it blends seamlessly with the surrounding manga artwork.",
    "Complete this black and white manga page by applying appropriate screentone, shading, and fills to the bare lineart.",
    "Finish the manga lineart by adding clean, consistent screentone that matches the overall style and tone of the page.",
    "Take the unfinished manga image and fill in all untoned lineart areas with natural manga screentone.",
    "Complete the screentone across the raw lineart regions to produce a finished grayscale manga page.",
    "Add missing screentone and monochrome shading to the unfinished parts of this manga panel without altering the ink lines.",
    "Fill in the screentone and finish the manga artwork seamlessly.",
    "Complete the toning on this manga page, filling in any bare lineart with matching screentone.",
    "Finish the manga by applying screentone to the blank lineart regions.",
    "Inpaint the missing manga screentone and shading so the entire page looks complete.",
)


def load_manga_prompts(
    custom_prompts: Optional[Union[str, Sequence[str]]] = None,
    default_caption: Optional[str] = None,
) -> List[str]:
    """Resolve the prompt pool from config (list, text file path, default_caption, or built-in pool)."""
    if custom_prompts is not None:
        if isinstance(custom_prompts, str):
            p = Path(custom_prompts)
            if p.is_file():
                lines = [
                    line.strip()
                    for line in p.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.strip().startswith("#")
                ]
                if lines:
                    return lines
            elif custom_prompts.strip():
                return [custom_prompts.strip()]
        elif isinstance(custom_prompts, Sequence):
            prompts = [str(x).strip() for x in custom_prompts if str(x).strip()]
            if prompts:
                return prompts

    if default_caption is not None and str(default_caption).strip():
        return [str(default_caption).strip()]

    return list(DEFAULT_MANGA_SCREENTONE_PROMPTS)


class MangaFileItemDTO:
    """Lightweight FileItemDTO-compatible record for on-the-fly manga screentone batches."""

    def __init__(
        self,
        path: str,
        dataset_config: "DatasetConfig",
        tensor: torch.Tensor,
        control_tensor: torch.Tensor,
        caption: str,
        width: int,
        height: int,
        mask_tensor: Optional[torch.Tensor] = None,
        te_padding_side: str = "right",
        metrics: Optional[Dict[str, object]] = None,
    ):
        self.path = path
        self.dataset_config = dataset_config
        self.is_latent_cached = False
        self.is_video = False
        self.is_audio_model = False
        self.num_frames = 1
        self.width = width
        self.height = height
        self.scale_to_width = width
        self.scale_to_height = height
        self.crop_x = 0
        self.crop_y = 0
        self.crop_width = width
        self.crop_height = height
        self.flip_x = False
        self.flip_y = False

        # Core tensors expected by DataLoaderBatchDTO
        self._tensor: Optional[torch.Tensor] = tensor  # (C, H, W) in [-1, 1]
        self.control_tensor: Optional[torch.Tensor] = control_tensor  # (C, H, W) in [0, 1]
        self.control_tensor_list = None
        self.inpaint_tensor = None
        self.clip_image_tensor = None
        self.mask_tensor: Optional[torch.Tensor] = mask_tensor  # optional (1, H, W) in [mask_min_value, 1]
        self.unaugmented_tensor = None
        self.unconditional_tensor = None
        self.clip_image_embeds = None
        self.clip_image_embeds_unconditional = None
        self.prompt_embeds = None
        self.dop_prompt_embeds = None
        self.dopsd_prompt_embeds = None
        self.audio_data = None
        self.audio_tensor = None
        self._cached_first_frame_latent = None
        self.control_video_paths = None
        self.extra_values = list(getattr(dataset_config, "extra_values", []) or [])

        # Caption & training metadata
        self.raw_caption = caption
        self.caption = caption
        self.caption_short = caption
        self.trigger_word = getattr(dataset_config, "trigger_word", None)
        self.is_reg = bool(getattr(dataset_config, "is_reg", False))
        self.prior_reg = bool(getattr(dataset_config, "prior_reg", False))
        self.network_weight = float(getattr(dataset_config, "network_weight", 1.0))
        self.loss_multiplier = float(getattr(dataset_config, "loss_multiplier", 1.0))
        self.te_padding_side = te_padding_side
        self.text_embedding_space_version = "manga"
        self.metrics = metrics or {}

    @property
    def tensor(self) -> Optional[torch.Tensor]:
        return self._tensor

    @tensor.setter
    def tensor(self, value: Optional[torch.Tensor]):
        self._tensor = value

    @tensor.deleter
    def tensor(self):
        self._tensor = None

    def cleanup(self):
        self._tensor = None
        self.control_tensor = None
        self.control_tensor_list = None
        self.mask_tensor = None
        self.prompt_embeds = None
        self.dop_prompt_embeds = None
        self.dopsd_prompt_embeds = None


class MangaScreentoneDataLoader:
    """AI Toolkit-compatible DataLoader wrapping OnTheFlyMangaLineartLoader.

    Yields ``DataLoaderBatchDTO`` instances on every iteration step. Supports
    multiple epochs (advancing seeds each epoch) and ``trigger_dataloader_setup_epoch``.
    """

    def __init__(
        self,
        dataset_config: "DatasetConfig",
        batch_size: int = 1,
        sd: Optional["StableDiffusion"] = None,
        extra_resolutions: Optional[Sequence[int]] = None,
    ):
        self.dataset_config = dataset_config
        self.sd = sd
        self.batch_size = (
            dataset_config.batch_size
            if dataset_config.batch_size is not None
            else batch_size
        )
        self.len = None  # touched by trigger_dataloader_setup_epoch

        cfg = dict(getattr(dataset_config, "manga_loader", None) or {})
        root = dataset_config.dataset_path or dataset_config.folder_path
        if not root:
            raise ValueError(
                "MangaScreentoneDataLoader requires dataset.folder_path or dataset.dataset_path"
            )

        # Bucket step defaults to model's bucket divisibility (usually 32 for Qwen-Image 2.1 / Flux)
        default_step = 32
        if sd is not None and hasattr(sd, "get_bucket_divisibility"):
            try:
                model_div = int(sd.get_bucket_divisibility())
                # Ensure divisible by 16 (required by erika.pth & DINOv3 patch_size=16)
                default_step = max(16, model_div)
                if default_step % 16 != 0:
                    default_step = ((default_step + 15) // 16) * 16
            except Exception:
                default_step = 32

        base_res = int(cfg.get("base_res", dataset_config.resolution or 512))
        bucket_step = int(cfg.get("bucket_step", default_step))
        max_aspect_ratio = float(cfg.get("max_aspect_ratio", 2.0))
        if base_res % bucket_step != 0:
            base_res = max(bucket_step, int(round(base_res / bucket_step)) * bucket_step)

        # Device for the lightweight preprocessing models (denoiser, draft filter, erika)
        default_device = "cuda" if torch.cuda.is_available() else "cpu"
        loader_device = cfg.get("device", default_device)
        if loader_device == "cuda" and not torch.cuda.is_available():
            loader_device = "cpu"

        # Pair grayscale & channel settings: default grayscale -> 3-channel grayscale for VAEs
        force_grayscale = bool(cfg.get("force_grayscale", True))
        preserve_grayscale_target = bool(cfg.get("preserve_grayscale_target", True))
        out_channels = int(cfg.get("out_channels", 3))
        if out_channels not in (1, 3):
            raise ValueError(f"manga_loader.out_channels must be 1 or 3, got {out_channels}")

        # Mask ratio range
        raw_ratio = cfg.get("mask_ratio_range", (0.15, 0.50))
        mask_ratio_range = (float(raw_ratio[0]), float(raw_ratio[1]))

        # Optional custom buckets list [[H, W], ...], or union across multiple resolutions
        raw_buckets = cfg.get("buckets", None)
        buckets: Optional[List[Tuple[int, int]]] = None
        if raw_buckets is not None:
            buckets = [(int(hw[0]), int(hw[1])) for hw in raw_buckets]
        elif extra_resolutions:
            bucket_set = set()
            for res in [base_res, *extra_resolutions]:
                r = int(res)
                if r % bucket_step != 0:
                    r = max(bucket_step, int(round(r / bucket_step)) * bucket_step)
                bucket_set.update(
                    make_qwen_buckets(base_res=r, step=bucket_step, max_aspect_ratio=max_aspect_ratio)
                )
            buckets = sorted(bucket_set, key=lambda hw: (hw[0] * hw[1], hw[1] / hw[0], hw[0]))

        # Optional PatchFilterConfig overrides for histogram pre-filter / post-filter
        filter_cfg_dict = cfg.get("filter_config", None)
        filter_config = PatchFilterConfig(**filter_cfg_dict) if isinstance(filter_cfg_dict, dict) else None

        # Pair mode: "inpaint" (default), "full_lineart", or explicit full_lineart_prob
        pair_mode = str(cfg.get("pair_mode", "inpaint")).lower()
        if "full_lineart_prob" in cfg and cfg["full_lineart_prob"] is not None:
            full_lineart_prob = float(cfg["full_lineart_prob"])
        elif pair_mode == "full_lineart":
            full_lineart_prob = 1.0
        else:
            full_lineart_prob = 0.0

        self.use_mask_as_loss_mask = bool(cfg.get("use_mask_as_loss_mask", False))
        self.mask_min_value = float(
            cfg.get("mask_min_value", getattr(dataset_config, "mask_min_value", 0.0))
        )
        self.te_padding_side = getattr(sd, "te_padding_side", "right") if sd is not None else "right"
        self.caption_dropout_rate = float(getattr(dataset_config, "caption_dropout_rate", 0.0))
        self.trigger_word = getattr(dataset_config, "trigger_word", None)

        # Prompt pool
        self.prompts = load_manga_prompts(
            custom_prompts=cfg.get("prompts", None),
            default_caption=dataset_config.default_caption,
        )
        self.prompt_seed = int(cfg.get("seed", 42))
        self._prompt_epoch = 0

        num_workers = int(cfg.get("num_workers", dataset_config.num_workers))

        print_acc(
            f"Initializing MangaScreentoneDataLoader: root={root}, batch_size={self.batch_size}, "
            f"base_res={base_res}, step={bucket_step}, sampling={cfg.get('sampling_mode', 'manga_round_robin')}, "
            f"pre_filter={cfg.get('pre_filter', 'vit_small_plus')}, "
            f"grayscale={force_grayscale}, channels={out_channels}, pair_mode={pair_mode} "
            f"(full_lineart_prob={full_lineart_prob}), prompts={len(self.prompts)}"
        )

        self.loader = OnTheFlyMangaLineartLoader(
            root=root,
            batch_size=self.batch_size,
            base_res=base_res,
            bucket_step=bucket_step,
            max_aspect_ratio=float(cfg.get("max_aspect_ratio", 2.0)),
            buckets=buckets,
            bucket_mode=str(cfg.get("bucket_mode", "random_fitting")),
            crops_per_page=int(cfg.get("crops_per_page", 1)),
            max_crop_retries=int(cfg.get("max_crop_retries", 4)),
            sampling_mode=str(cfg.get("sampling_mode", "manga_round_robin")),
            max_pages_per_manga_hit=int(cfg.get("max_pages_per_manga_hit", 8)),
            device=loader_device,
            out_channels=out_channels,
            value_range="0_1",  # we rescale target -> [-1, 1] and keep control -> [0, 1]
            force_grayscale=force_grayscale,
            preserve_grayscale_target=preserve_grayscale_target,
            denoiser_tile_size=int(cfg.get("denoiser_tile_size", 256)),
            denoiser_strength=float(cfg.get("denoiser_strength", 1.0)),
            line_patch_size=int(cfg.get("line_patch_size", 512)),
            line_stride=int(cfg.get("line_stride", 384)),
            use_amp=bool(cfg.get("use_amp", True)),
            auto_levels=bool(cfg.get("auto_levels", True)),
            filter_config=filter_config,
            pre_filter=str(cfg.get("pre_filter", "vit_small_plus")),
            draft_filter_mode=str(cfg.get("draft_filter_mode", "dense")),
            draft_min_mean_change=float(cfg.get("draft_min_mean_change", 0.10)),
            draft_accept_thresh=float(cfg.get("draft_accept_thresh", 0.92)),
            draft_head_weights=cfg.get("draft_head_weights", None),
            enable_post_filter=bool(cfg.get("enable_post_filter", False)),
            mask_patch_size=int(cfg.get("mask_patch_size", 16)),
            mask_mode=str(cfg.get("mask_mode", "mixed")),
            mask_ratio_range=mask_ratio_range,
            full_lineart_prob=full_lineart_prob,
            min_masked_change=float(cfg.get("min_masked_change", 0.05)),
            max_mask_retries=int(cfg.get("max_mask_retries", 8)),
            flip_x=bool(cfg.get("flip_x", dataset_config.flip_x)),
            flip_y=bool(cfg.get("flip_y", dataset_config.flip_y)),
            num_workers=num_workers,
            shuffle=bool(cfg.get("shuffle", True)),
            drop_last=bool(cfg.get("drop_last", False)),
            seed=self.prompt_seed,
            denoiser_weights=cfg.get("denoiser_weights", None),
            line_weights=cfg.get("line_weights", None),
        )

        # Expose `.dataset` so helper functions like `trigger_dataloader_setup_epoch`
        # and `get_dataloader_datasets` work seamlessly.
        self.dataset = self

    def setup_epoch(self):
        # Epoch RNG advancement is handled automatically in __iter__
        pass

    def __len__(self) -> int:
        if self.loader.sampling_mode == "manga_round_robin" and len(self.loader.dataset.folder_to_paths) > 1:
            total_crops = len(self.loader.dataset.folder_to_paths) * max(1, self.loader.crops_per_page)
        else:
            total_crops = len(self.loader.dataset) * max(1, self.loader.crops_per_page)
        return max(1, total_crops // max(1, self.batch_size))

    def _sample_caption(self, rng: random.Random) -> str:
        if self.caption_dropout_rate > 0.0 and rng.random() < self.caption_dropout_rate:
            return ""
        prompt = rng.choice(self.prompts)
        if self.trigger_word:
            if "[trigger]" in prompt:
                prompt = prompt.replace("[trigger]", self.trigger_word)
            elif self.trigger_word not in prompt:
                prompt = f"{self.trigger_word}, {prompt}"
        return prompt

    def __iter__(self) -> Iterator[DataLoaderBatchDTO]:
        prompt_rng = random.Random(self.prompt_seed + 100003 * self._prompt_epoch)
        self._prompt_epoch += 1

        for raw_batch in self.loader:
            # raw_batch["target"] and raw_batch["input"] are (B, C, H, W) float32 in [0, 1]
            targets_01: torch.Tensor = raw_batch["target"]
            inputs_01: torch.Tensor = raw_batch["input"]
            masks_01: torch.Tensor = raw_batch["mask"]  # (B, 1, H, W) in {0, 1}
            bh, bw = raw_batch["bucket"]
            paths: List[str] = raw_batch["paths"]
            metrics_list: List[dict] = raw_batch["metrics"]

            # AI Toolkit convention:
            #   batch.tensor         -> [-1, 1] (target image)
            #   batch.control_tensor -> [ 0, 1] (input / condition image)
            targets_neg1_1 = targets_01 * 2.0 - 1.0

            file_items: List[MangaFileItemDTO] = []
            for idx in range(targets_01.shape[0]):
                caption = self._sample_caption(prompt_rng)
                mask_t = None
                if self.use_mask_as_loss_mask:
                    # Map [0, 1] -> [mask_min_value, 1.0]
                    m = masks_01[idx]
                    mask_t = self.mask_min_value + m * (1.0 - self.mask_min_value)

                item = MangaFileItemDTO(
                    path=paths[idx],
                    dataset_config=self.dataset_config,
                    tensor=targets_neg1_1[idx],
                    control_tensor=inputs_01[idx],
                    caption=caption,
                    width=bw,
                    height=bh,
                    mask_tensor=mask_t,
                    te_padding_side=self.te_padding_side,
                    metrics=metrics_list[idx] if idx < len(metrics_list) else None,
                )
                file_items.append(item)

            yield DataLoaderBatchDTO(file_items=file_items)


class ChainedMangaScreentoneDataLoader:
    """Chains multiple MangaScreentoneDataLoaders (e.g. from different folders)."""

    def __init__(self, loaders: List[MangaScreentoneDataLoader]):
        self.loaders = loaders
        self.dataset = self
        self.len = None

    def setup_epoch(self):
        for loader in self.loaders:
            loader.setup_epoch()

    def __len__(self) -> int:
        return sum(len(loader) for loader in self.loaders)

    def __iter__(self) -> Iterator[DataLoaderBatchDTO]:
        for loader in self.loaders:
            yield from loader


def build_manga_screentone_dataloader(
    dataset_configs: Sequence["DatasetConfig"],
    batch_size: int = 1,
    sd: Optional["StableDiffusion"] = None,
) -> Union[MangaScreentoneDataLoader, ChainedMangaScreentoneDataLoader]:
    """Build a MangaScreentoneDataLoader, merging multi-resolution splits of the same folder."""
    grouped: Dict[Tuple[str, Optional[int]], List["DatasetConfig"]] = {}
    order: List[Tuple[str, Optional[int]]] = []
    for cfg in dataset_configs:
        root = str(cfg.dataset_path or cfg.folder_path or "")
        key = (root, cfg.batch_size)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(cfg)

    loaders: List[MangaScreentoneDataLoader] = []
    for key in order:
        cfgs = grouped[key]
        primary = cfgs[0]
        extra_res = [c.resolution for c in cfgs[1:] if c.resolution != primary.resolution]
        loaders.append(
            MangaScreentoneDataLoader(
                primary,
                batch_size=batch_size,
                sd=sd,
                extra_resolutions=extra_res or None,
            )
        )

    if len(loaders) == 1:
        return loaders[0]
    return ChainedMangaScreentoneDataLoader(loaders)

