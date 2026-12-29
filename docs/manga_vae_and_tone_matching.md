# Manga Edit Tone Matcher & FLUX.3 VAE Decoder Finetuning

Two standalone utilities for preserving crisp manga screentones when running diffusion/edit models (such as FLUX.3 Klein).

---

## 1. Per-Image Manga Edit Tone Matcher (`scripts/match_manga_edit_tone.py`)

Diffusion edit models + VAEs often introduce a slight global brightness, contrast, and dot-softness shift compared to the original manga page, creating a visible seam if you paste the edited region back onto the original image.

`scripts/match_manga_edit_tone.py` fits a lightweight, **spatially-invariant 4-ResBlock Delta CNN** (`~75K` params, `out = edit + net(edit)`) on a **single `(orig, edit)` pair** in ~7 seconds on GPU — no pretraining or dataset required.

### How It Works
1. **DINOv3 `L6 + L12` semantic patch rejection:** Computes patch-token cosine distance (`1 - cos_sim`) on layers 6 and 12 of frozen DINOv3 ViT-S+/16, averages their normalized z-scores, and bilinearly upsamples to full pixel resolution. Any `32×32` patch overlapping the edited region (or its smeared border halo) is automatically rejected while keeping arbitrary **1-pixel patch offsets** everywhere else in the surrounding ring.
2. **Tight composite mask:** Uses your `--mask` if supplied; otherwise refines a tight pixel mask via `|blur(edit, 2.0) - blur(orig, 2.0)|` strictly confined inside the DINOv3-detected region.
3. **Non-blurring training objective (`PureResDeltaCNN`):**
   - `0.15 × L1` (anchors dot polarity & alignment without regression-to-the-mean blur)
   - `1.0 × (local mean + 2 × local std)` at `7×7` (restores exact dot contrast)
   - `1.0 × per-patch sorted quantile L1` (locks exact white-point & dark-dot peak)
   - `3.0 × 2D FFT magnitude L1` (restores exact screentone lattice frequency & harmonics phase-invariantly)
4. **Feathered composite:** Pastes the corrected edit only inside the tight mask so 100% of unedited pixels remain bit-exact to `orig`.

### CLI Usage
```bat
:: Fully automatic (DINOv3 reject + auto tight mask)
venv\Scripts\python.exe scripts\match_manga_edit_tone.py ^
  --orig path\to\orig.png ^
  --edit path\to\edit.png ^
  --out path\to\fixed.png

:: With your own binary inpaint/text-box mask (white = edited) + debug grid
venv\Scripts\python.exe scripts\match_manga_edit_tone.py ^
  --orig path\to\orig.png ^
  --edit path\to\edit.png ^
  --mask path\to\mask.png ^
  --out path\to\fixed.png ^
  --debug-grid path\to\debug_grid.png
```

### Key CLI Flags
| Flag | Default | Description |
|---|---:|---|
| `--orig` | *(required)* | Original manga image |
| `--edit` | *(required)* | Edited / inpainted image (same resolution as `--orig`) |
| `--mask` | `""` | Optional binary mask (`white = edited`) used for compositing; skips auto tight-mask refinement |
| `--out` | *(required)* | Output path for composited image |
| `--debug-grid` | `""` | Optional 2×4 diagnostic grid (masks, learned delta, 1×/2×/4× zooms) |
| `--ring-px` | `128` | Local ring radius around the edit region for patch sampling (`0` = whole unedited page) |
| `--steps` | `500` | Optimization steps (`batch_size=64`, vectorized GPU patch gather) |
| `--lr` | `3e-3` | Cosine-annealed AdamW learning rate |
| `--device` | `cuda` | `cuda` or `cpu` |

### Python API (Reusing in Other Scripts / ComfyUI Nodes)
Pass a pre-loaded `DINOv3DraftFilter` via `draft_filter=...` when processing multiple images so DINOv3 loads only once (~15 ms per image instead of reloading weights each call):

```python
import numpy as np
from PIL import Image
from toolkit.manga_lineart_dataloader_pack.draft_filter import DINOv3DraftFilter
from scripts.match_manga_edit_tone import match_edit_tone

# Load once for batch processing
dino = DINOv3DraftFilter(device="cuda")

orig_u8 = np.array(Image.open("orig.png").convert("RGB"))
edit_u8 = np.array(Image.open("edit.png").convert("RGB"))
mask_u8 = None  # or (np.array(Image.open("mask.png").convert("L")) > 127).astype(np.uint8)

res = match_edit_tone(
    orig_u8,
    edit_u8,
    comp_mask=mask_u8,
    ring_px=128,
    steps=500,
    device="cuda",
    draft_filter=dino,
)

Image.fromarray(res["composited"]).save("fixed.png")
# Also available: res["corrected"], res["dino_reject"], res["comp_mask"], res["delta_vis"]
```

---

## 2. FLUX.3 VAE Decoder-Only Finetuner (`scripts/train_flux3_vae_decoder.py`)

Stock `flux2-vae.safetensors` (`f8` stride-8 VAE) preserves 45° screentone frequency and phase inside its **frozen encoder**, but its **decoder** collapses 45° screentones at `~3.0 px` (stride-4 harmonic) and `~5.0–6.0 px` (stride-8 harmonic) into gray scanlines/maze artifacts.

`scripts/train_flux3_vae_decoder.py` freezes the encoder and BatchNorm 100% (keeping the latent space **bit-for-bit compatible** with FLUX.3 Klein and existing LoRAs) and finetunes **only `vae.decoder`** on a 3-way mix:
1. Lossless RGB anchor (e.g. `DIV2K_train_HR`) — zero-chroma loss **OFF**
2. Real manga pages (`mangads_flat`) — auto-detects B&W vs color covers
3. On-the-fly hard screentone synthesis via an external `--csp-path` (never vendored in this repo)

Saves drop-in ComfyUI `.safetensors` files (exact original `flux2-vae.safetensors` with only `decoder.*` tensors replaced by EMA weights).

### Example Usage (`cmd.exe`)
```bat
venv\Scripts\python.exe scripts\train_flux3_vae_decoder.py ^
  --vae-path "C:\Users\d\Documents\comfy\ComfyUI\models\vae\flux2-vae.safetensors" ^
  --div2k-dir "C:\Users\d\playground\datasets\DIV2K_train_HR" ^
  --manga-dir "C:\Users\d\playground\sd-scripts\mangads_flat" ^
  --csp-path "C:\Users\d\playground\CSPMangaFilter" ^
  --optimizer adamw8bit --lr 1e-4 --min-lr 5e-6 --cycles 3 ^
  --steps 4500 --batch-size 2 --grad-accum 4 --crop-size 256
```
Use `--resume path\to\flux2-vae-manga-dec_latest.safetensors` to continue from a previous checkpoint.
