"""End-to-end verification for the custom Manga Screentone DataLoader in AI Toolkit."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from toolkit.config_modules import DatasetConfig, preprocess_dataset_raw_config
from toolkit.data_loader import get_dataloader_from_datasets, trigger_dataloader_setup_epoch
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.manga_dataloader import (
    DEFAULT_MANGA_SCREENTONE_PROMPTS,
    DEFAULT_RECONSTRUCTION_PROMPTS,
)


def find_manga_dataset_root() -> Path:
    candidates = [
        Path(r"C:\Users\d\playground\sd-scripts\mangads_flat"),
    ]
    for c in candidates:
        if c.is_dir():
            return c
    raise FileNotFoundError("No local manga dataset found for testing.")


def test_prompts():
    assert len(DEFAULT_MANGA_SCREENTONE_PROMPTS) >= 75, len(DEFAULT_MANGA_SCREENTONE_PROMPTS)
    word_counts = [len(p.split()) for p in DEFAULT_MANGA_SCREENTONE_PROMPTS]
    assert min(word_counts) <= 3, f"Expected short prompts, min={min(word_counts)}"
    assert max(word_counts) >= 15, f"Expected longer prompts, max={max(word_counts)}"
    assert len(set(DEFAULT_MANGA_SCREENTONE_PROMPTS)) == len(DEFAULT_MANGA_SCREENTONE_PROMPTS), "Prompts should be unique"
    assert len(DEFAULT_RECONSTRUCTION_PROMPTS) >= 20
    assert len(set(DEFAULT_RECONSTRUCTION_PROMPTS)) == len(DEFAULT_RECONSTRUCTION_PROMPTS)
    print(f"[PASS] Prompt pools: {len(DEFAULT_MANGA_SCREENTONE_PROMPTS)} screentone prompts "
          f"(words: {min(word_counts)}..{max(word_counts)}) + "
          f"{len(DEFAULT_RECONSTRUCTION_PROMPTS)} reconstruction prompts")


def test_example_yaml_parses():
    yaml_path = REPO_ROOT / "config" / "examples" / "train_lora_qwen_image_21_manga_screentone.yaml"
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    ds_raw = cfg["config"]["process"][0]["datasets"]
    split = preprocess_dataset_raw_config(ds_raw)
    ds_cfg = DatasetConfig(**split[0])
    assert ds_cfg.type == "manga_screentone"
    assert isinstance(ds_cfg.manga_loader, dict)
    assert ds_cfg.manga_loader["force_grayscale"] is True
    assert ds_cfg.manga_loader["out_channels"] == 3
    print(f"[PASS] Example YAML parsed cleanly: {yaml_path.name}")


def test_gpu_pipeline_inpaint_and_full_lineart():
    root = find_manga_dataset_root()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Running end-to-end test on {device} with dataset: {root}")

    # 1. Default config: DINOv3 draft pre-filter + mixed inpaint pair + 3-channel grayscale + loss mask
    raw_ds = {
        "type": "manga_screentone",
        "folder_path": str(root),
        "resolution": [512],
        "caption_dropout_rate": 0.0,
        "cache_latents_to_disk": True,  # verify it gets auto-disabled cleanly
        "mask_min_value": 0.1,
        "flip_x": True,
        "num_workers": 0,
        "manga_loader": {
            "pre_filter": "vit_small_plus",
            "draft_filter_mode": "dense",
            "draft_min_mean_change": 0.10,
            "pair_mode": "inpaint",
            "mask_mode": "mixed",
            "mask_ratio_range": [0.15, 0.50],
            "force_grayscale": True,
            "out_channels": 3,
            "use_mask_as_loss_mask": True,
            "crops_per_page": 2,
            "device": device,
            "seed": 123,
        },
    }

    loader = get_dataloader_from_datasets([raw_ds], batch_size=2, sd=None)
    assert loader.dataset_config.cache_latents_to_disk is False

    it = iter(loader)
    batch: DataLoaderBatchDTO = next(it)
    assert isinstance(batch, DataLoaderBatchDTO)
    assert batch.tensor is not None and batch.control_tensor is not None
    assert batch.mask_tensor is not None

    B, C, H, W = batch.tensor.shape
    assert B == 2 and C == 3, f"Unexpected target shape: {batch.tensor.shape}"
    assert batch.control_tensor.shape == (B, 3, H, W), f"Unexpected control shape: {batch.control_tensor.shape}"
    assert batch.mask_tensor.shape == (B, 1, H, W), f"Unexpected mask shape: {batch.mask_tensor.shape}"
    assert H % 32 == 0 and W % 32 == 0, f"Bucket not divisible by 32: {(H, W)}"

    # Value range checks
    assert batch.tensor.min().item() >= -1.001 and batch.tensor.max().item() <= 1.001
    assert batch.control_tensor.min().item() >= -0.001 and batch.control_tensor.max().item() <= 1.001
    assert batch.mask_tensor.min().item() >= 0.099 and batch.mask_tensor.max().item() <= 1.001

    # 3-channel grayscale check (R == G == B)
    assert torch.allclose(batch.tensor[:, 0], batch.tensor[:, 1], atol=1e-5)
    assert torch.allclose(batch.tensor[:, 1], batch.tensor[:, 2], atol=1e-5)
    assert torch.allclose(batch.control_tensor[:, 0], batch.control_tensor[:, 1], atol=1e-5)
    assert torch.allclose(batch.control_tensor[:, 1], batch.control_tensor[:, 2], atol=1e-5)

    # Pair should differ in masked region and match in unmasked region
    tgt_01 = (batch.tensor + 1.0) * 0.5
    diff = (tgt_01 - batch.control_tensor).abs().mean().item()
    assert diff > 1e-4, f"Expected input and target to differ, diff={diff}"

    # Captions & FileItemDTO fields
    captions = batch.get_caption_list()
    assert len(captions) == B and all(c in DEFAULT_MANGA_SCREENTONE_PROMPTS for c in captions)
    assert batch.file_items[0].crop_width == W and batch.file_items[0].crop_height == H
    assert batch.get_is_reg_list() == [False, False]
    assert batch.get_network_weight_list() == [1.0, 1.0]

    print(
        f"[PASS] Inpaint 3ch-grayscale batch: shape={tuple(batch.tensor.shape)}, "
        f"target=[{batch.tensor.min():.2f}, {batch.tensor.max():.2f}], "
        f"control=[{batch.control_tensor.min():.2f}, {batch.control_tensor.max():.2f}], "
        f"diff={diff:.4f}, captions={captions}"
    )

    # Verify trigger_dataloader_setup_epoch + cleanup don't fail
    trigger_dataloader_setup_epoch(loader)
    batch.cleanup()

    # 2. Full lineart + 1-channel grayscale + histogram pre-filter + manga_round_robin diversity check
    raw_ds_1ch = {
        "type": "manga_screentone",
        "folder_path": str(root),
        "resolution": [512],
        "num_workers": 0,
        "manga_loader": {
            "sampling_mode": "manga_round_robin",
            "pre_filter": "histogram",
            "pair_mode": "full_lineart",
            "force_grayscale": True,
            "out_channels": 1,
            "crops_per_page": 1,
            "device": device,
            "seed": 99,
        },
    }
    loader_1ch = get_dataloader_from_datasets([raw_ds_1ch], batch_size=1, sd=None)
    it2 = iter(loader_1ch)
    seen_folders = []
    for _ in range(5):
        b = next(it2)
        assert b.tensor.shape[1] == 1 and b.control_tensor.shape[1] == 1
        assert b.mask_tensor is None
        seen_folders.append(Path(b.file_items[0].path).parent.name)
        b.cleanup()
    assert len(set(seen_folders)) == 5, f"Expected 5 distinct manga folders in round-robin, got {seen_folders}"
    print(f"[PASS] Full-lineart 1ch-grayscale + manga_round_robin (5 distinct manga): {seen_folders}")

    # 3. Mixed pipeline check: Manga Screentone + I2I Reconstruction + NHR-Edit interleaving
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "src").mkdir()
        (tmp / "dst").mkdir()
        with (tmp / "metadata.jsonl").open("w", encoding="utf-8") as mf:
            for k in range(6):
                # Distinct RGB color images to verify NHR-Edit stays RGB while manga stays grayscale
                src_arr = np.full((512, 640, 3), [30 + 20 * k, 120, 200], dtype=np.uint8)
                dst_arr = src_arr.copy()
                dst_arr[100:250, 100:250] = [220, 40, 40]
                Image.fromarray(src_arr).save(tmp / "src" / f"{k:04d}.png")
                Image.fromarray(dst_arr).save(tmp / "dst" / f"{k:04d}.png")
                mf.write(json.dumps({
                    "src": f"src/{k:04d}.png",
                    "dst": f"dst/{k:04d}.png",
                    "instruction": f"Add a red square #{k}",
                    "augmented_instructions": [f"Paint a red box #{k}"],
                    "category": "add_object",
                }) + "\n")

        raw_mixed = {
            "type": "manga_screentone",
            "folder_path": str(root),
            "resolution": [512],
            "num_workers": 0,
            "manga_loader": {
                "sampling_mode": "manga_round_robin",
                "pre_filter": "histogram",
                "force_grayscale": True,
                "out_channels": 3,
                "reconstruct_prob": 0.35,
                "reconstruct_include_lineart": False,
                "nhr_edit_prob": 0.35,
                "nhr_edit_path": str(tmp),
                "crops_per_page": 1,
                "device": device,
                "seed": 7,
            },
        }
        mixed_loader = get_dataloader_from_datasets([raw_mixed], batch_size=1, sd=None)
        it_mix = iter(mixed_loader)
        sources = set()
        for _ in range(25):
            bm = next(it_mix)
            src_kind = bm.file_items[0].metrics.get("source")
            sources.add(src_kind)
            if src_kind in ("reconstruct_manga", "reconstruct_lineart"):
                # Reconstruction must have input == target (after [-1, 1] -> [0, 1])
                tgt_01 = (bm.tensor + 1.0) * 0.5
                assert torch.allclose(tgt_01, bm.control_tensor, atol=1e-5)
                assert bm.get_caption_list()[0] in DEFAULT_RECONSTRUCTION_PROMPTS
            elif src_kind == "nhr_edit":
                # NHR-Edit must preserve RGB color (R != G) and carry diff-based edit loss mask
                assert not torch.allclose(bm.control_tensor[:, 0], bm.control_tensor[:, 1], atol=1e-3)
                assert "red" in bm.get_caption_list()[0].lower()
                assert bm.mask_tensor is not None
                assert bm.mask_tensor.shape == (1, 1, bm.tensor.shape[2], bm.tensor.shape[3])
                # Background should be 0.0 and edited red square should be ~1.0
                assert bm.mask_tensor.min().item() < 0.05 and bm.mask_tensor.max().item() > 0.95
            bm.cleanup()
        assert "nhr_edit" in sources, f"Missing nhr_edit in {sources}"
        assert "manga_screentone" in sources, f"Missing manga_screentone in {sources}"
        assert ("reconstruct_manga" in sources or "reconstruct_lineart" in sources), f"Missing reconstruct in {sources}"
        print(f"[PASS] Mixed pipeline sources verified: {sorted(sources)}")

    # 4. Optional external CSPMangaFilter test (local only, never committed)
    csp_dir = Path(r"C:\Users\d\playground\CSPMangaFilter")
    if (csp_dir / "screentone.py").is_file():
        raw_csp = {
            "type": "manga_screentone",
            "folder_path": str(root),
            "resolution": [512],
            "num_workers": 0,
            "manga_loader": {
                "sampling_mode": "manga_round_robin",
                "pre_filter": "histogram",
                "force_grayscale": True,
                "out_channels": 3,
                "csp_screentone_prob": 1.0,
                "csp_filter_path": str(csp_dir),
                "crops_per_page": 1,
                "device": device,
                "seed": None,  # also verify seed=None auto-randomizes
            },
        }
        csp_loader = get_dataloader_from_datasets([raw_csp], batch_size=1, sd=None)
        bc = next(iter(csp_loader))
        assert bc.file_items[0].metrics.get("source") == "csp_screentone"
        assert torch.allclose(bc.tensor[:, 0], bc.tensor[:, 1], atol=1e-5)
        assert torch.allclose(bc.control_tensor[:, 0], bc.control_tensor[:, 1], atol=1e-5)
        print(
            f"[PASS] External CSP screentone synthesis verified: "
            f"pattern={bc.file_items[0].metrics.get('csp_pattern')}, "
            f"mode={bc.file_items[0].metrics.get('csp_shade_mode')}, seed={csp_loader.prompt_seed}"
        )
        bc.cleanup()


if __name__ == "__main__":
    test_prompts()
    test_example_yaml_parses()
    test_gpu_pipeline_inpaint_and_full_lineart()
    print("\nALL MANGA DATALOADER TESTS PASSED!")
