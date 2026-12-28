"""Custom on-the-fly Manga Screentone + Reconstruction + NHR-Edit DataLoader for AI Toolkit.

Wraps ``toolkit.manga_lineart_dataloader_pack.OnTheFlyMangaLineartLoader`` and
optionally interleaves:
  1. On-the-fly Manga Screentone inpainting / full-lineart pairs (3-channel grayscale)
  2. On-the-fly I2I Reconstruction pairs (both finished manga -> manga AND lineart -> lineart
     with keep-unchanged prompts, preventing unconditional screentone hallucination)
  3. General instruction-editing pairs from a prepared ``iitolstykh/NHR-Edit`` subset
     (full RGB, bucket-aligned, with diverse edit instructions)

All mixing ratios (``nhr_edit_prob``, ``reconstruct_prob``, ``full_lineart_prob``) are
configurable directly in YAML or the Colab notebook.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, TYPE_CHECKING, Union

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.manga_lineart_dataloader_pack import (
    OnTheFlyMangaLineartLoader,
    PatchFilterConfig,
    make_qwen_buckets,
    select_bucket,
)
from toolkit.print import print_acc

if TYPE_CHECKING:
    from toolkit.config_modules import DatasetConfig
    from toolkit.stable_diffusion_model import StableDiffusion


# 80 intentionally vague, varying-length prompts centered on screentone & manga completion.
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
    "Apply manga tones",
    "Finish the toning",
    "Complete the toning",
    "Fill the manga tones",
    "Tone this manga",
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
    "Add natural screentone to this manga",
    "Complete the black and white screentone",
    "Fill in missing tones on the page",
    "Shade the bare manga lineart naturally",
    "Restore missing screentone on the lineart",
    "Apply consistent screentone to the manga",
    "Finish inking and toning the manga",
    "Add monochrome screentone to the lineart",
    "Fill the untoned parts with screentone",
    "Complete the halftone shading on this page",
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
    "Render the missing manga screentone cleanly over the unfinished lineart.",
    "Fill in all blank lineart areas with natural black and white screentone.",
    "Add matching screentone, gradients, and fills to finish this manga page.",
    "Complete the shading and screentone on the untoned parts of the artwork.",
    "Finish the monochrome manga panel by toning the bare lineart sections.",
    "Apply realistic manga halftone screentone to the unfinished areas of the image.",
    "Fill in the unshaded regions of this manga with appropriate screentone.",
    "Complete the grayscale manga artwork by adding screentone to the lineart.",
    "Restore full manga screentone and shading where only lineart remains.",
    "Tone the unfinished lineart so it looks like a completed manga page.",
    # Longer / varied phrasing (15-24 words)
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
    "Keep the existing ink lines intact and fill in the unfinished regions with matching manga screentone.",
    "Add balanced grayscale screentone and shading to the untoned areas so the manga panel looks finished.",
    "Convert the unfinished lineart areas into properly toned manga matching the surrounding style.",
    "Fill in the missing halftone screentone and solid fills across the bare lineart without changing the drawing.",
    "Complete the unfinished parts of this monochrome manga page by adding natural screentone throughout.",
)


# 25 diverse I2I reconstruction / identity-preservation prompts (Qwen-Image style).
DEFAULT_RECONSTRUCTION_PROMPTS: Tuple[str, ...] = (
    "Keep the image unchanged",
    "Do not change anything",
    "Leave the image as is",
    "Preserve the exact input image",
    "Reconstruct the input image exactly",
    "Output the same image without edits",
    "Keep every detail identical",
    "Do not edit or alter this image",
    "Return the original image unchanged",
    "Make no changes to the image",
    "Preserve the image without adding or removing anything",
    "Keep the artwork exactly as it is",
    "Do not add screentone or modify the image",
    "Leave the lineart and tones completely untouched",
    "Reproduce the input image faithfully with no modifications",
    "Keep the original pixels and appearance intact",
    "No edits needed, keep the image identical",
    "Maintain the exact image without any alterations",
    "Copy the input image without changing anything.",
    "Keep this image completely unchanged from the input.",
    "Do not modify the drawing, shading, or tones.",
    "Preserve every line and pixel of the original image.",
    "Output the exact same image as the reference.",
    "Leave everything in the image untouched.",
    "Keep the image exactly the same.",
)


def load_prompt_pool(
    custom_prompts: Optional[Union[str, Sequence[str]]] = None,
    default_caption: Optional[str] = None,
    fallback: Sequence[str] = DEFAULT_MANGA_SCREENTONE_PROMPTS,
) -> List[str]:
    """Resolve a prompt pool from config (list, text file path, default_caption, or fallback)."""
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

    return list(fallback)


# Backwards-compatible alias
load_manga_prompts = load_prompt_pool


class ExternalCSPScreentoneSynthesizer:
    """Dynamically loads user-supplied external CSPMangaFilter screentone renderer.

    No private code or tables are bundled in this repo — the user supplies
    ``csp_filter_path`` pointing to their private local/Drive directory containing
    ``screentone.py``, ``screentone_geometry.py``, ``screentone_noise.py``,
    ``screentone_cells.npz``, and ``PWTone_Bayer16x16.csv``.
    """

    def __init__(self, csp_filter_path: Union[str, Path]):
        self.root = Path(csp_filter_path)
        entry = self.root / "screentone.py"
        if not entry.is_file():
            raise FileNotFoundError(
                f"External CSP screentone renderer not found at {entry}. "
                f"Check manga_loader.csp_filter_path."
            )
        root_str = str(self.root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

        import screentone as _st  # type: ignore
        import screentone_geometry as _stg  # type: ignore

        self._ToneSettings = _st.ToneSettings
        self._composite = _st.composite
        self._prepare = _st.prepare
        self._renderer = _st.ToneRenderer(cache_path=self.root / "screentone_cells.npz")
        self._rank_patterns = sorted(_stg.PYTHON_RANK_PATTERNS)
        self._other_patterns = [p for p in self._rank_patterns if p != 1]

    def _sample_settings(self, rng: random.Random):
        roll = rng.random()
        if roll < 0.55:
            pattern = 1  # classic round dot
        elif roll < 0.70:
            pattern = 7  # authentic CSP noise tone
        else:
            pattern = rng.choice(self._other_patterns) if self._other_patterns else 1

        if pattern == 7:
            return self._ToneSettings(
                pattern=7,
                density_mode="image",
                frequency=60.0,
                dpi=600.0,
                angle=45,
                noise_size=rng.randint(35, 160),
                noise_aspect=rng.choice([0, 0, 0, rng.randint(10, 45)]),
            )

        # Keep period <= 20 (frequency >= 32 at 600 DPI) so bundled RANK geometries always hit
        frequency = float(rng.choice([35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85]))
        angle = int(rng.choice([0, 15, 30, 45, 45, 45, 60, 75]))
        return self._ToneSettings(
            pattern=pattern,
            density_mode="image",
            frequency=frequency,
            dpi=600.0,
            angle=angle,
        )

    def synthesize(
        self,
        target_01: torch.Tensor,
        lineart_01: torch.Tensor,
        rng: random.Random,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        """Synthesize a CSP screentone pair (50% pure tone field, 50% re-toned manga page).

        Args:
            target_01: (C, H, W) float32 tensor in [0, 1]
            lineart_01: (C, H, W) float32 tensor in [0, 1]
        Returns:
            (new_target_01, mask_fill_01, info_dict)
            where ``mask_fill_01`` is pure white (1.0) for ``pure_tone`` or ``lineart_01`` for ``page_retone``.
        """
        c, h, w = target_01.shape
        settings = self._sample_settings(rng)

        def _render_tone(shading_u8: np.ndarray):
            nonlocal settings
            try:
                planes = self._renderer.render(settings, (h, w), color=shading_u8)
                return self._composite(planes)[:, :, 0]
            except Exception:
                settings = self._ToneSettings(pattern=1, density_mode="image", frequency=60.0, dpi=600.0, angle=45)
                planes = self._renderer.render(settings, (h, w), color=shading_u8)
                return self._composite(planes)[:, :, 0]

        # 50%: pure screentone over the whole bucket (uniform dense/mid/light or smooth gradient)
        if rng.random() < 0.50:
            sub = rng.random()
            if sub < 0.40:
                # Uniform density (heavy bias toward mid/dense tones 20%..85%)
                shade_mode = "pure_uniform"
                val = int(round((1.0 - rng.uniform(0.18, 0.85)) * 255.0))
                shading_u8 = np.full((h, w), val, dtype=np.uint8)
            elif sub < 0.80:
                # Smooth directional gradient (e.g. dark 85% -> light 10%)
                shade_mode = "pure_linear_grad"
                theta = rng.uniform(0.0, 2.0 * np.pi)
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                proj = (xx / max(w - 1, 1) - 0.5) * np.cos(theta) + (yy / max(h - 1, 1) - 0.5) * np.sin(theta)
                proj = (proj - proj.min()) / max(float(proj.max() - proj.min()), 1e-6)
                lo = rng.uniform(15.0, 90.0)
                hi = rng.uniform(175.0, 250.0)
                shading_u8 = np.clip(lo + proj * (hi - lo), 0.0, 255.0).round().astype(np.uint8)
            else:
                # Smooth radial gradient
                shade_mode = "pure_radial_grad"
                cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                dist = dist / max(float(dist.max()), 1e-6)
                if rng.random() < 0.5:
                    dist = 1.0 - dist
                lo = rng.uniform(15.0, 95.0)
                hi = rng.uniform(180.0, 250.0)
                shading_u8 = np.clip(lo + dist * (hi - lo), 0.0, 255.0).round().astype(np.uint8)

            out_u8 = _render_tone(shading_u8)
            t = torch.from_numpy(out_u8.astype(np.float32) / 255.0).unsqueeze(0)
            if c == 3:
                t = t.repeat(3, 1, 1)
            mask_fill = torch.ones_like(t)
            info = {
                "csp_pattern": settings.pattern,
                "csp_freq": settings.frequency,
                "csp_angle": settings.angle,
                "csp_shade_mode": shade_mode,
            }
            return t.contiguous(), mask_fill, info

        # 50%: re-tone a real manga crop while preserving crisp ink lineart & white speech bubbles
        tgt_u8 = (target_01[0].detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
        line_u8 = (lineart_01[0].detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)

        blur_r = rng.uniform(3.0, 6.5)
        smooth = np.asarray(
            Image.fromarray(tgt_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=blur_r)),
            dtype=np.float32,
        )

        white_mask = (tgt_u8 > 244) & (line_u8 > 235)
        black_mask = tgt_u8 < 26

        mode_roll = rng.random()
        if mode_roll < 0.40:
            shade_mode = "page_dense_boost"
            gamma = rng.uniform(1.35, 2.3)
            shading = np.power(np.clip(smooth / 255.0, 0.0, 1.0), gamma) * 255.0
        elif mode_roll < 0.75:
            shade_mode = "page_gradient_boost"
            theta = rng.uniform(0.0, 2.0 * np.pi)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            proj = (xx / max(w - 1, 1) - 0.5) * np.cos(theta) + (yy / max(h - 1, 1) - 0.5) * np.sin(theta)
            proj = (proj - proj.min()) / max(float(proj.max() - proj.min()), 1e-6)
            ramp = rng.uniform(25.0, 75.0) + proj * rng.uniform(135.0, 210.0)
            tone_weight = np.clip((242.0 - smooth) / 40.0, 0.0, 1.0)
            shading = smooth * (1.0 - 0.65 * tone_weight) + ramp * (0.65 * tone_weight)
        else:
            shade_mode = "page_faithful"
            shading = smooth

        shading[white_mask] = 255.0
        shading_u8 = np.clip(shading, 0.0, 255.0).round().astype(np.uint8)

        tone_u8 = _render_tone(shading_u8)

        out_u8 = np.minimum(tone_u8, line_u8)
        out_u8[white_mask] = 255
        out_u8[black_mask] = np.minimum(out_u8[black_mask], tgt_u8[black_mask])

        t = torch.from_numpy(out_u8.astype(np.float32) / 255.0).unsqueeze(0)
        if c == 3:
            t = t.repeat(3, 1, 1)
        info = {
            "csp_pattern": settings.pattern,
            "csp_freq": settings.frequency,
            "csp_angle": settings.angle,
            "csp_shade_mode": shade_mode,
        }
        return t.contiguous(), lineart_01, info


class NHREditPairDataset:
    """Loads locally prepared (source, edited, instruction) pairs from NHR-Edit (or any pair folder).

    Expected directory layout (produced by ``scripts/prepare_nhr_edit_subset.py``):
      ``root/metadata.jsonl`` where each line is JSON:
        ``{"src": "src/000001.png", "dst": "dst/000001.png", "instruction": "...", "augmented_instructions": [...]}``
    """

    def __init__(
        self,
        root: Union[str, Path],
        buckets: Sequence[Tuple[int, int]],
        flip_x: bool = False,
        use_augmented_instructions: bool = True,
        use_edit_mask_loss: bool = True,
        mask_diff_thresh: float = 12.0,
        mask_dilate_radius: int = 9,
        mask_min_value: float = 0.0,
    ):
        self.root = Path(root)
        self.buckets = list(buckets)
        self.flip_x = flip_x
        self.use_augmented_instructions = use_augmented_instructions
        self.use_edit_mask_loss = bool(use_edit_mask_loss)
        self.mask_diff_thresh = float(mask_diff_thresh)
        self.mask_dilate_radius = int(mask_dilate_radius)
        self.mask_min_value = float(mask_min_value)

        meta_path = self.root / "metadata.jsonl"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"NHR-Edit subset metadata not found at {meta_path}. "
                f"Run scripts/prepare_nhr_edit_subset.py first."
            )

        self.entries: List[Dict[str, object]] = []
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                src_p = self.root / rec["src"]
                dst_p = self.root / rec["dst"]
                if src_p.is_file() and dst_p.is_file():
                    instrs: List[str] = []
                    main_inst = str(rec.get("instruction") or rec.get("edit_instruction") or "").strip()
                    if main_inst:
                        instrs.append(main_inst)
                    if use_augmented_instructions:
                        aug = rec.get("augmented_instructions") or []
                        if isinstance(aug, list):
                            for a in aug:
                                s = str(a).strip()
                                if s and s not in instrs:
                                    instrs.append(s)
                    if instrs:
                        self.entries.append(
                            {
                                "src": src_p,
                                "dst": dst_p,
                                "instructions": instrs,
                                "category": rec.get("category", ""),
                            }
                        )
        if not self.entries:
            raise ValueError(f"No valid NHR-Edit pairs found under {self.root}")

    def __len__(self) -> int:
        return len(self.entries)

    @staticmethod
    def _resize_center_crop(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
        w, h = img.size
        scale = max(target_w / max(w, 1), target_h / max(h, 1))
        nw, nh = max(target_w, int(round(w * scale))), max(target_h, int(round(h * scale)))
        if (nw, nh) != (w, h):
            img = img.resize((nw, nh), Image.Resampling.BICUBIC)
        left = (nw - target_w) // 2
        top = (nh - target_h) // 2
        return img.crop((left, top, left + target_w, top + target_h))

    def _build_edit_loss_mask(self, arr_s_255: np.ndarray, arr_d_255: np.ndarray) -> torch.Tensor:
        """Build a (1, H, W) float32 loss mask in [mask_min_value, 1.0] focused on the edited region."""
        px_diff = np.abs(arr_d_255 - arr_s_255).mean(axis=2)  # (H, W) in [0, 255]
        binary = (px_diff > self.mask_diff_thresh).astype(np.uint8) * 255
        mask_im = Image.fromarray(binary, mode="L")
        if self.mask_dilate_radius > 0:
            k = self.mask_dilate_radius * 2 + 1
            mask_im = mask_im.filter(ImageFilter.MaxFilter(size=k))
            mask_im = mask_im.filter(ImageFilter.GaussianBlur(radius=max(1.0, self.mask_dilate_radius * 0.5)))
        m = np.asarray(mask_im, dtype=np.float32) / 255.0
        # Fallback to full mask if diff is unexpectedly empty
        if float(m.max()) < 0.05:
            m = np.ones_like(m, dtype=np.float32)
        else:
            m = np.clip(m / max(float(m.max()), 1e-6), 0.0, 1.0)
            m = self.mask_min_value + m * (1.0 - self.mask_min_value)
        return torch.from_numpy(m).unsqueeze(0).contiguous()

    def load_sample(
        self,
        entry: Dict[str, object],
        rng: random.Random,
        forced_bucket: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Tuple[int, int], str, str]:
        """Return (target_neg1_1, control_01, optional_mask, (bh, bw), caption, dst_path)."""
        with Image.open(entry["src"]) as im_s:
            im_s = ImageOps.exif_transpose(im_s).convert("RGB")
        with Image.open(entry["dst"]) as im_d:
            im_d = ImageOps.exif_transpose(im_d).convert("RGB")

        if forced_bucket is not None:
            bh, bw = forced_bucket
        else:
            bh, bw = select_bucket(im_d.height, im_d.width, self.buckets, rng, mode="closest_aspect")

        im_s = self._resize_center_crop(im_s, bw, bh)
        im_d = self._resize_center_crop(im_d, bw, bh)

        if self.flip_x and rng.random() < 0.5:
            im_s = im_s.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            im_d = im_d.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        arr_s_255 = np.asarray(im_s, dtype=np.float32)
        arr_d_255 = np.asarray(im_d, dtype=np.float32)
        mask_t = self._build_edit_loss_mask(arr_s_255, arr_d_255) if self.use_edit_mask_loss else None

        arr_s = arr_s_255 / 255.0  # [0, 1]
        arr_d = arr_d_255 / 127.5 - 1.0  # [-1, 1]

        ctrl_t = torch.from_numpy(arr_s).permute(2, 0, 1).contiguous()
        tgt_t = torch.from_numpy(arr_d).permute(2, 0, 1).contiguous()
        caption = rng.choice(entry["instructions"])
        return tgt_t, ctrl_t, mask_t, (bh, bw), caption, str(entry["dst"])


class MangaFileItemDTO:
    """Lightweight FileItemDTO-compatible record for on-the-fly manga / edit batches."""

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
    """AI Toolkit-compatible DataLoader mixing Manga Screentone, I2I Reconstruction, and NHR-Edit.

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

        raw_ratio = cfg.get("mask_ratio_range", (0.15, 0.50))
        mask_ratio_range = (float(raw_ratio[0]), float(raw_ratio[1]))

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

        filter_cfg_dict = cfg.get("filter_config", None)
        filter_config = PatchFilterConfig(**filter_cfg_dict) if isinstance(filter_cfg_dict, dict) else None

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

        # Prompt pools
        self.prompts = load_prompt_pool(
            custom_prompts=cfg.get("prompts", None),
            default_caption=dataset_config.default_caption,
            fallback=DEFAULT_MANGA_SCREENTONE_PROMPTS,
        )
        self.reconstruct_prompts = load_prompt_pool(
            custom_prompts=cfg.get("reconstruct_prompts", None),
            default_caption=None,
            fallback=DEFAULT_RECONSTRUCTION_PROMPTS,
        )

        # Multi-task mixing ratios
        self.reconstruct_prob = float(cfg.get("reconstruct_prob", 0.0))
        self.reconstruct_include_lineart = bool(cfg.get("reconstruct_include_lineart", False))
        self.nhr_edit_prob = float(cfg.get("nhr_edit_prob", 0.0))
        self.nhr_edit_path = cfg.get("nhr_edit_path", None)
        self.csp_screentone_prob = float(cfg.get("csp_screentone_prob", 0.0))
        self.csp_filter_path = cfg.get("csp_filter_path", None)
        if not (0.0 <= self.reconstruct_prob <= 1.0):
            raise ValueError(f"reconstruct_prob must be in [0, 1], got {self.reconstruct_prob}")
        if not (0.0 <= self.nhr_edit_prob <= 1.0):
            raise ValueError(f"nhr_edit_prob must be in [0, 1], got {self.nhr_edit_prob}")
        if not (0.0 <= self.csp_screentone_prob <= 1.0):
            raise ValueError(f"csp_screentone_prob must be in [0, 1], got {self.csp_screentone_prob}")
        if self.nhr_edit_prob > 0.0 and not self.nhr_edit_path:
            raise ValueError("nhr_edit_prob > 0 requires manga_loader.nhr_edit_path to be set")
        if self.csp_screentone_prob > 0.0 and not self.csp_filter_path:
            raise ValueError("csp_screentone_prob > 0 requires manga_loader.csp_filter_path to be set")

        raw_seed = cfg.get("seed", None)
        self.prompt_seed = (
            random.SystemRandom().randint(0, 2**31 - 1)
            if raw_seed is None
            else int(raw_seed)
        )
        self._prompt_epoch = 0

        num_workers = int(cfg.get("num_workers", dataset_config.num_workers))

        self.loader = OnTheFlyMangaLineartLoader(
            root=root,
            batch_size=self.batch_size,
            base_res=base_res,
            bucket_step=bucket_step,
            max_aspect_ratio=max_aspect_ratio,
            buckets=buckets,
            bucket_mode=str(cfg.get("bucket_mode", "random_fitting")),
            crops_per_page=int(cfg.get("crops_per_page", 1)),
            max_crop_retries=int(cfg.get("max_crop_retries", 4)),
            sampling_mode=str(cfg.get("sampling_mode", "manga_round_robin")),
            max_pages_per_manga_hit=int(cfg.get("max_pages_per_manga_hit", 8)),
            skip_edge_pages=int(cfg.get("skip_edge_pages", 5)),
            allow_upscale=bool(cfg.get("allow_upscale", False)),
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
            use_histogram_gate=bool(cfg.get("use_histogram_gate", True)),
            draft_filter_mode=str(cfg.get("draft_filter_mode", "both")),
            draft_min_mean_change=float(cfg.get("draft_min_mean_change", 0.12)),
            draft_min_mean_diff=float(cfg.get("draft_min_mean_diff", 0.04)),
            draft_min_mean_ink=float(cfg.get("draft_min_mean_ink", 0.03)),
            draft_accept_thresh=float(cfg.get("draft_accept_thresh", 0.94)),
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

        # Optional NHR-Edit dataset for general instruction-editing interleaving
        self.nhr_dataset: Optional[NHREditPairDataset] = None
        self._nhr_order: List[int] = []
        self._nhr_cursor: int = 0
        if self.nhr_edit_path:
            self.nhr_dataset = NHREditPairDataset(
                root=self.nhr_edit_path,
                buckets=self.loader.buckets,
                flip_x=bool(cfg.get("nhr_flip_x", False)),
                use_augmented_instructions=bool(cfg.get("nhr_use_augmented_instructions", True)),
                use_edit_mask_loss=bool(cfg.get("nhr_use_edit_mask_loss", True)),
                mask_diff_thresh=float(cfg.get("nhr_mask_diff_thresh", 12.0)),
                mask_dilate_radius=int(cfg.get("nhr_mask_dilate_radius", 9)),
                mask_min_value=float(cfg.get("nhr_mask_min_value", 0.0)),
            )

        # Optional external CSPMangaFilter screentone synthesizer (loaded from user-provided path)
        self.csp_synth: Optional[ExternalCSPScreentoneSynthesizer] = None
        if self.csp_filter_path and self.csp_screentone_prob > 0.0:
            self.csp_synth = ExternalCSPScreentoneSynthesizer(self.csp_filter_path)

        print_acc(
            f"Initializing MangaScreentoneDataLoader: root={root}, batch_size={self.batch_size}, "
            f"base_res={base_res}, step={bucket_step}, sampling={cfg.get('sampling_mode', 'manga_round_robin')}, "
            f"pre_filter={cfg.get('pre_filter', 'vit_small_plus')}, grayscale={force_grayscale}, "
            f"channels={out_channels}, pair_mode={pair_mode} (full_lineart_prob={full_lineart_prob}), "
            f"reconstruct_prob={self.reconstruct_prob}, nhr_edit_prob={self.nhr_edit_prob} "
            f"(nhr_pairs={len(self.nhr_dataset) if self.nhr_dataset else 0}), "
            f"csp_screentone_prob={self.csp_screentone_prob}, seed={self.prompt_seed}, prompts={len(self.prompts)}"
        )

        # Expose `.dataset` so helper functions like `trigger_dataloader_setup_epoch`
        # and `get_dataloader_datasets` work seamlessly.
        self.dataset = self

    def setup_epoch(self):
        pass

    def __len__(self) -> int:
        if self.loader.sampling_mode == "manga_round_robin" and len(self.loader.dataset.folder_to_paths) > 1:
            total_crops = len(self.loader.dataset.folder_to_paths) * max(1, self.loader.crops_per_page)
        else:
            total_crops = len(self.loader.dataset) * max(1, self.loader.crops_per_page)
        return max(1, total_crops // max(1, self.batch_size))

    def _sample_caption(self, rng: random.Random, pool: Sequence[str], apply_trigger: bool = True) -> str:
        if self.caption_dropout_rate > 0.0 and rng.random() < self.caption_dropout_rate:
            return ""
        prompt = rng.choice(pool)
        if apply_trigger and self.trigger_word:
            if "[trigger]" in prompt:
                prompt = prompt.replace("[trigger]", self.trigger_word)
            elif self.trigger_word not in prompt:
                prompt = f"{self.trigger_word}, {prompt}"
        return prompt

    def _next_nhr_batch(self, rng: random.Random) -> DataLoaderBatchDTO:
        assert self.nhr_dataset is not None
        n = len(self.nhr_dataset)
        file_items: List[MangaFileItemDTO] = []
        chosen_bucket: Optional[Tuple[int, int]] = None

        for _ in range(self.batch_size):
            if self._nhr_cursor >= len(self._nhr_order):
                self._nhr_order = list(range(n))
                rng.shuffle(self._nhr_order)
                self._nhr_cursor = 0
            entry = self.nhr_dataset.entries[self._nhr_order[self._nhr_cursor]]
            self._nhr_cursor += 1
            tgt_t, ctrl_t, mask_t, (bh, bw), caption, dst_path = self.nhr_dataset.load_sample(
                entry, rng, forced_bucket=chosen_bucket
            )
            if chosen_bucket is None:
                chosen_bucket = (bh, bw)
            if self.caption_dropout_rate > 0.0 and rng.random() < self.caption_dropout_rate:
                caption = ""
            file_items.append(
                MangaFileItemDTO(
                    path=dst_path,
                    dataset_config=self.dataset_config,
                    tensor=tgt_t,
                    control_tensor=ctrl_t,
                    caption=caption,
                    width=bw,
                    height=bh,
                    mask_tensor=mask_t,
                    te_padding_side=self.te_padding_side,
                    metrics={"source": "nhr_edit", "category": entry.get("category", "")},
                )
            )
        return DataLoaderBatchDTO(file_items=file_items)

    def __iter__(self) -> Iterator[DataLoaderBatchDTO]:
        prompt_rng = random.Random(self.prompt_seed + 100003 * self._prompt_epoch)
        self._prompt_epoch += 1

        # Relative probabilities among non-NHR manga items
        non_nhr_mass = max(1e-6, 1.0 - self.nhr_edit_prob)
        effective_reconstruct_prob = min(1.0, self.reconstruct_prob / non_nhr_mass)
        manga_fill_mass = max(1e-6, non_nhr_mass - self.reconstruct_prob)
        effective_csp_prob = (
            min(1.0, self.csp_screentone_prob / manga_fill_mass)
            if self.csp_synth is not None and self.csp_screentone_prob > 0.0
            else 0.0
        )

        for raw_batch in self.loader:
            # Interleave NHR-Edit batches at the configured probability without wasting the manga crop
            while (
                self.nhr_dataset is not None
                and self.nhr_edit_prob > 0.0
                and prompt_rng.random() < self.nhr_edit_prob
            ):
                yield self._next_nhr_batch(prompt_rng)

            # raw_batch["target"], raw_batch["input"], raw_batch["lineart"] are (B, C, H, W) float32 in [0, 1]
            targets_01: torch.Tensor = raw_batch["target"]
            inputs_01: torch.Tensor = raw_batch["input"]
            linearts_01: torch.Tensor = raw_batch["lineart"]
            masks_01: torch.Tensor = raw_batch["mask"]  # (B, 1, H, W) in {0, 1}
            bh, bw = raw_batch["bucket"]
            paths: List[str] = raw_batch["paths"]
            metrics_list: List[dict] = raw_batch["metrics"]

            file_items: List[MangaFileItemDTO] = []
            for idx in range(targets_01.shape[0]):
                is_reconstruct = (
                    effective_reconstruct_prob > 0.0
                    and prompt_rng.random() < effective_reconstruct_prob
                )
                item_metrics = dict(metrics_list[idx]) if idx < len(metrics_list) else {}

                if is_reconstruct:
                    # 50/50 reconstruct finished manga vs reconstruct raw lineart (breaks unconditional screentone bias!)
                    if self.reconstruct_include_lineart and prompt_rng.random() < 0.5:
                        src_01 = linearts_01[idx]
                        item_metrics["source"] = "reconstruct_lineart"
                    else:
                        src_01 = targets_01[idx]
                        item_metrics["source"] = "reconstruct_manga"
                    ctrl_t = src_01
                    tgt_t = src_01 * 2.0 - 1.0
                    caption = self._sample_caption(prompt_rng, self.reconstruct_prompts, apply_trigger=False)
                    mask_t = torch.ones((1, bh, bw), dtype=torch.float32) if self.use_mask_as_loss_mask else None
                else:
                    if effective_csp_prob > 0.0 and prompt_rng.random() < effective_csp_prob:
                        csp_tgt_01, csp_mask_fill_01, csp_info = self.csp_synth.synthesize(
                            targets_01[idx], linearts_01[idx], prompt_rng
                        )
                        m_px = masks_01[idx]  # (1, H, W)
                        ctrl_t = m_px * csp_mask_fill_01 + (1.0 - m_px) * csp_tgt_01
                        tgt_t = csp_tgt_01 * 2.0 - 1.0
                        item_metrics.update(csp_info)
                        item_metrics["source"] = "csp_screentone"
                    else:
                        ctrl_t = inputs_01[idx]
                        tgt_t = targets_01[idx] * 2.0 - 1.0
                        item_metrics["source"] = "manga_screentone"
                    caption = self._sample_caption(prompt_rng, self.prompts, apply_trigger=True)
                    mask_t = None
                    if self.use_mask_as_loss_mask:
                        m = masks_01[idx]
                        mask_t = self.mask_min_value + m * (1.0 - self.mask_min_value)

                file_items.append(
                    MangaFileItemDTO(
                        path=paths[idx],
                        dataset_config=self.dataset_config,
                        tensor=tgt_t,
                        control_tensor=ctrl_t,
                        caption=caption,
                        width=bw,
                        height=bh,
                        mask_tensor=mask_t,
                        te_padding_side=self.te_padding_side,
                        metrics=item_metrics,
                    )
                )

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
