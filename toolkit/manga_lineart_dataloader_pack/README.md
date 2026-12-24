# Manga Screentone Inpainting On-the-Fly DataLoader Pack

Self-contained PyTorch dataloader for **screentone inpainting** (Qwen-Image 2.1 lineage) — zero dataset duplication on disk.

## Pipeline per crop
1. **JPEG Denoise** — `CSPJpegDenoiser` (`weights/csp_jpeg_weights.npz`, 10,143 frozen FP32 params, `halo=4` exact crop context)
2. **Crop to Qwen-Image 2.1 Bucket** — `512²`-area aspect-ratio buckets, all divisible by `32` (and `16`)
3. **Neural Drafting Pre-Filter (`pre_filter="vit_small_plus"`, ~9.6 ms on GPU)** — frozen `facebook/dinov3-vits16plus-pretrain-lvd1689m` (layers `3, 6, 9, 12`) + bundled 2.8 MB multi-scale head (`weights/erika_draft_vits16plus.pt`):
   - `draft_filter_mode="dense"` (default, `draft_min_mean_change=0.10`): keeps crops where `>= 10%` of pixels are transformed by `erika.pth` (**92.4% TNR / 89.6% TPR / 98.5% Prec**)
   - `draft_filter_mode="head"` (`draft_accept_thresh=0.92`): learned global score (**88.0% TNR / 94.1% TPR / 97.8% Prec**, Val AUC `0.9817`)
4. **Lineart Extraction** — `MangaLineExtraction_PyTorch` `res_skip` (`weights/erika.pth`, 48 folded Conv-BN pairs, AMP FP16, 2D Hann-window overlapping stitching when `>512`, auto white/black levels)
5. **Mixed Inpainting Mask (`15%–50%`, strictly enforced post-transform)** — flips `15%–50%` of the crop from ground-truth screentone (`target`, B) to synthetic lineart (`input`, A) using a mix of **freeform brush strokes (40%)**, **organically deformed clustered `16×16` patches (40%)**, and **clean `16×16` patches (20%)**, always leaving `>= 50%` surrounding screentone context and retrying if the masked region has `< 5%` predicted screentone change.

## Quick Start

```python
from manga_lineart_dataloader_pack import OnTheFlyMangaLineartLoader

loader = OnTheFlyMangaLineartLoader(
    root="mangads_flat",          # FOLDER/IMAGE structure
    batch_size=4,
    base_res=512,                 # Qwen-Image 2.1 512^2-area buckets (step=32)
    bucket_step=32,
    pre_filter="vit_small_plus",  # or "histogram" / "none"
    draft_filter_mode="dense",    # or "head"
    draft_min_mean_change=0.10,   # keep if >= 10% of crop changes
    mask_patch_size=16,           # 16x16 patch alignment
    mask_mode="mixed",            # 40% brush, 40% deformed_patch, 20% patch
    mask_ratio_range=(0.15, 0.50),# strictly enforced 15%..50% AFTER stroke/blob transform
    min_masked_change=0.05,       # ensure masked region actually contains screentone
    device="cuda",
    out_channels=3,
    value_range="neg1_1",
    use_amp=True,
    num_workers=2,
)

for batch in loader:
    inp = batch["input"].cuda(non_blocking=True)        # (B, 3, H, W) A: masked lineart + screentone context
    tgt = batch["target"].cuda(non_blocking=True)       # (B, 3, H, W) B: ground-truth screentone
    mask = batch["mask"].cuda(non_blocking=True)        # (B, 1, H, W) 1.0 = flipped to lineart
    pmask = batch["patch_mask"].cuda(non_blocking=True) # (B, 1, H/16, W/16)
    lineart = batch["lineart"].cuda(non_blocking=True)  # (B, 3, H, W) full synthetic lineart
```
