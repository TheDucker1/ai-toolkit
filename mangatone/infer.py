"""Minimal inference helper and CLI for MangaToneNet."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import MangaToneNet


@torch.inference_mode()
def inpaint_screentone(
    model: MangaToneNet,
    image: Image.Image | np.ndarray,
    mask_neg: Image.Image | np.ndarray,
    mask_pos: Image.Image | np.ndarray | None = None,
    tta: int = 1,
    composite: bool = True,
    amp_dtype: torch.dtype | None = torch.bfloat16,
) -> Image.Image:
    """Inpaint screentone inside `mask_neg` on the provided image & masks.

    Args:
        model: Loaded `MangaToneNet` in eval mode.
        image: Grayscale or RGB manga image (masked region white, or bare drafted ink lines on white).
        mask_neg: Binary mask (>127 = region to fill).
        mask_pos: Optional binary reference tone mask (>127 = donor tone to copy; None = 1-mask mode).
        tta: Logit-space TTA (`1`, `4` flips, or `8` D4 dihedral).
        composite: Paste prediction strictly inside `mask_neg`, preserving outside pixels.
        amp_dtype: Optional CUDA autocast dtype (`torch.bfloat16`, `torch.float16`, or `None` for fp32).
    """
    if tta not in (1, 4, 8):
        raise ValueError("tta must be 1, 4, or 8.")

    im_arr = np.asarray(image.convert("L") if isinstance(image, Image.Image) else image, dtype=np.float32)
    if im_arr.ndim == 3:
        im_arr = im_arr.mean(axis=-1)
    h, w = im_arr.shape

    mn_arr = np.asarray(mask_neg.convert("L") if isinstance(mask_neg, Image.Image) else mask_neg, dtype=np.float32)
    if mn_arr.ndim == 3:
        mn_arr = mn_arr[..., 0]
    mn_bin = (mn_arr > 127.0).astype(np.float32) if mn_arr.max() > 1.0 else (mn_arr > 0.5).astype(np.float32)

    if mask_pos is not None:
        mp_arr = np.asarray(mask_pos.convert("L") if isinstance(mask_pos, Image.Image) else mask_pos, dtype=np.float32)
        if mp_arr.ndim == 3:
            mp_arr = mp_arr[..., 0]
        mp_bin = (mp_arr > 127.0).astype(np.float32) if mp_arr.max() > 1.0 else (mp_arr > 0.5).astype(np.float32)
    else:
        mp_bin = np.zeros((h, w), dtype=np.float32)

    ph, pw = h % 2, w % 2
    if ph or pw:
        im_p = np.pad(im_arr, ((0, ph), (0, pw)), mode="reflect")
        mn_p = np.pad(mn_bin, ((0, ph), (0, pw)), mode="reflect")
        mp_p = np.pad(mp_bin, ((0, ph), (0, pw)), mode="reflect")
    else:
        im_p, mn_p, mp_p = im_arr, mn_bin, mp_bin

    device = next(model.parameters()).device
    x0 = torch.from_numpy(np.stack([im_p / 255.0, mn_p, mp_p], axis=0)).unsqueeze(0).to(device)
    use_amp = (device.type == "cuda") and (amp_dtype is not None)

    def _run(xb: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=use_amp):
            return model.forward_logits(xb).float()

    if tta == 1:
        logits = _run(x0)
    elif tta == 4:
        xb = torch.cat([x0, torch.flip(x0, [-1]), torch.flip(x0, [-2]), torch.flip(x0, [-2, -1])], dim=0)
        lb = _run(xb)
        logits = torch.stack(
            [lb[0:1], torch.flip(lb[1:2], [-1]), torch.flip(lb[2:3], [-2]), torch.flip(lb[3:4], [-2, -1])], dim=0
        ).mean(dim=0)
    else:
        un = []
        for k_rot in (0, 2):
            xr = torch.rot90(x0, k=k_rot, dims=(-2, -1))
            lb = _run(torch.cat([xr, torch.flip(xr, [-1])], dim=0))
            un.append(torch.rot90(lb[0:1], k=(4 - k_rot) % 4, dims=(-2, -1)))
            un.append(torch.rot90(torch.flip(lb[1:2], [-1]), k=(4 - k_rot) % 4, dims=(-2, -1)))
        for k_rot in (1, 3):
            xr = torch.rot90(x0, k=k_rot, dims=(-2, -1))
            lb = _run(torch.cat([xr, torch.flip(xr, [-1])], dim=0))
            un.append(torch.rot90(lb[0:1], k=(4 - k_rot) % 4, dims=(-2, -1)))
            un.append(torch.rot90(torch.flip(lb[1:2], [-1]), k=(4 - k_rot) % 4, dims=(-2, -1)))
        logits = torch.stack(un, dim=0).mean(dim=0)

    pred = (torch.sigmoid(logits)[0, 0, :h, :w].cpu().numpy() * 255.0).clip(0.0, 255.0)
    out = np.where(mn_bin > 0.5, pred, im_arr) if composite else pred
    return Image.fromarray(out.round().astype(np.uint8), mode="L")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run MangaTone screentone inpainting inference.")
    ap.add_argument("--model", type=str, default="ZeDakk23519/mangatone", help="HF repo id or local model dir")
    ap.add_argument("--image", type=str, required=True, help="Input manga image path")
    ap.add_argument("--mask-neg", type=str, required=True, help="Hole mask image path (>127 = fill)")
    ap.add_argument("--mask-pos", type=str, default="", help="Optional donor tone mask path (>127 = copy from)")
    ap.add_argument("--out", type=str, required=True, help="Output PNG path")
    ap.add_argument("--tta", type=int, default=4, choices=[1, 4, 8], help="Logit-space TTA (1=fast, 4=flips, 8=D4)")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = MangaToneNet.from_pretrained(args.model, device=args.device)
    amp_dtype = None
    if str(args.device).startswith("cuda"):
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16

    im = Image.open(args.image)
    mn = Image.open(args.mask_neg)
    mp = Image.open(args.mask_pos) if args.mask_pos else None
    out = inpaint_screentone(model, im, mn, mask_pos=mp, tta=args.tta, amp_dtype=amp_dtype)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
