"""Standalone interactive viewer for the on-the-fly Manga Screentone DataLoader.

Streams preprocessed training pairs one-by-one using the exact same pipeline used in
training (CSP JPEG denoiser -> Qwen/FLUX.3 bucket crop -> DINOv3 draft pre-filter ->
erika.pth lineart -> mixed inpainting mask / reconstruction / optional NHR-Edit).

Controls:
  - Space / Right / Enter / N (or 'Next' button): stream next sample
  - S (or 'Save PNG' button): save current strip to disk
  - Q / Esc (or 'Exit' button / close window): exit cleanly

Example:
  C:\\Users\\d\\.conda\\envs\\ml\\python.exe scripts\\preview_manga_dataloader.py ^
      --root C:\\Users\\d\\playground\\sd-scripts\\mangads_flat
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tkinter as tk
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps, ImageTk

REPO_ROOT = Path(__file__).resolve().parents[1]
PACK_PARENT = REPO_ROOT / "toolkit"
if str(PACK_PARENT) not in sys.path:
    sys.path.insert(0, str(PACK_PARENT))

# Import the self-contained pack directly (only requires torch, numpy, PIL, transformers)
from manga_lineart_dataloader_pack import OnTheFlyMangaLineartLoader, select_bucket  # noqa: E402


# Load prompt pools directly from toolkit/manga_dataloader.py without triggering heavy toolkit imports
def _load_default_prompts() -> Tuple[List[str], List[str]]:
    import ast

    src = (REPO_ROOT / "toolkit" / "manga_dataloader.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    screentone: List[str] = []
    reconstruct: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "DEFAULT_MANGA_SCREENTONE_PROMPTS" and node.value is not None:
                screentone = list(ast.literal_eval(node.value))
            elif node.target.id == "DEFAULT_RECONSTRUCTION_PROMPTS" and node.value is not None:
                reconstruct = list(ast.literal_eval(node.value))
    return screentone or ["Fill in the screentone"], reconstruct or ["Keep the image unchanged"]


def _tensor01_to_rgb_u8(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().clamp(0.0, 1.0).numpy()
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    return (arr.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)


def _make_mask_overlay(target_rgb: np.ndarray, mask_01: np.ndarray) -> np.ndarray:
    """Highlight masked region (flipped to lineart) in warm red/orange over target."""
    overlay = target_rgb.astype(np.float32).copy()
    m = mask_01[:, :, None]
    tint = np.array([255.0, 80.0, 60.0], dtype=np.float32)[None, None, :]
    overlay = overlay * (1.0 - 0.45 * m) + tint * (0.45 * m)
    return overlay.clip(0, 255).round().astype(np.uint8)


class _SimpleNHRReader:
    def __init__(self, root: Path, buckets: List[Tuple[int, int]]):
        self.root = root
        self.buckets = buckets
        self.entries: List[Dict[str, object]] = []
        meta = root / "metadata.jsonl"
        with meta.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if (root / rec["src"]).is_file() and (root / rec["dst"]).is_file():
                    self.entries.append(rec)
        if not self.entries:
            raise ValueError(f"No valid pairs found in {meta}")

    @staticmethod
    def _resize_center_crop(img: Image.Image, w: int, h: int) -> Image.Image:
        scale = max(w / max(img.width, 1), h / max(img.height, 1))
        nw, nh = max(w, int(round(img.width * scale))), max(h, int(round(img.height * scale)))
        if (nw, nh) != img.size:
            img = img.resize((nw, nh), Image.Resampling.BICUBIC)
        l, t = (nw - w) // 2, (nh - h) // 2
        return img.crop((l, t, l + w, t + h))

    def sample(self, rng: random.Random) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, dict]:
        rec = rng.choice(self.entries)
        with Image.open(self.root / rec["src"]) as im_s:
            im_s = ImageOps.exif_transpose(im_s).convert("RGB")
        with Image.open(self.root / rec["dst"]) as im_d:
            im_d = ImageOps.exif_transpose(im_d).convert("RGB")
        bh, bw = select_bucket(im_d.height, im_d.width, self.buckets, rng, mode="closest_aspect")
        im_s = self._resize_center_crop(im_s, bw, bh)
        im_d = self._resize_center_crop(im_d, bw, bh)
        inp = np.asarray(im_s, dtype=np.uint8)
        tgt = np.asarray(im_d, dtype=np.uint8)
        diff = np.abs(tgt.astype(np.float32) - inp.astype(np.float32)).mean(axis=2)
        mask = (diff > 12.0).astype(np.float32)
        instr = str(rec.get("instruction") or "")
        info = {
            "source": "nhr_edit",
            "folder": f"NHR-Edit ({rec.get('category', '')})",
            "size": f"{bw}x{bh}",
            "detail": f"changed={(mask.mean()*100):.1f}%",
        }
        return inp, tgt, mask, instr, info


class DatasetStreamViewer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.screentone_prompts, self.reconstruct_prompts = _load_default_prompts()
        self.rng = random.Random(args.seed)
        self.count = 0
        self.current_strip: Optional[Image.Image] = None

        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            print("[WARN] CUDA not available, falling back to CPU.")
            device = "cpu"

        print(f"Loading Manga Screentone DataLoader on {device} from: {args.root}")
        self.loader = OnTheFlyMangaLineartLoader(
            root=args.root,
            batch_size=1,
            base_res=args.base_res,
            bucket_step=args.bucket_step,
            max_aspect_ratio=args.max_aspect_ratio,
            bucket_mode=args.bucket_mode,
            crops_per_page=1,
            max_crop_retries=args.max_crop_retries,
            sampling_mode=args.sampling_mode,
            max_pages_per_manga_hit=args.max_pages_per_manga_hit,
            skip_edge_pages=args.skip_edge_pages,
            device=device,
            out_channels=3,
            value_range="0_1",
            force_grayscale=not args.allow_color,
            denoiser_strength=args.denoiser_strength,
            use_amp=(device == "cuda"),
            auto_levels=not args.no_auto_levels,
            pre_filter=args.pre_filter,
            use_histogram_gate=not args.no_histogram_gate,
            draft_filter_mode=args.draft_filter_mode,
            draft_min_mean_change=args.draft_min_mean_change,
            draft_min_mean_diff=args.draft_min_mean_diff,
            draft_min_mean_ink=args.draft_min_mean_ink,
            draft_accept_thresh=args.draft_accept_thresh,
            enable_post_filter=args.enable_post_filter,
            mask_mode=args.mask_mode,
            mask_ratio_range=(args.mask_min, args.mask_max),
            full_lineart_prob=args.full_lineart_prob,
            min_masked_change=args.min_masked_change,
            flip_x=args.flip_x,
            flip_y=args.flip_y,
            num_workers=0,
            shuffle=True,
            seed=args.seed,
        )
        self.nhr_reader = (
            _SimpleNHRReader(Path(args.nhr_edit_path), self.loader.buckets)
            if args.nhr_edit_path
            else None
        )
        self.csp_synth = None
        if args.csp_filter_path and args.csp_screentone_prob > 0.0:
            csp_root = Path(args.csp_filter_path)
            if (csp_root / "screentone.py").is_file():
                # Dynamically import ExternalCSPScreentoneSynthesizer via light helper without heavy toolkit deps
                sys.path.insert(0, str(csp_root))
                import screentone as _st  # type: ignore
                import screentone_geometry as _stg  # type: ignore
                self._csp_st = _st
                self._csp_renderer = _st.ToneRenderer(cache_path=csp_root / "screentone_cells.npz")
                self._csp_other_patterns = [p for p in sorted(_stg.PYTHON_RANK_PATTERNS) if p != 1]
                self.csp_synth = True
            else:
                print(f"[WARN] CSP screentone.py not found under {csp_root}; disabling CSP mix.")
        self.iterator = iter(self.loader)

        # Build Tkinter GUI
        self.root = tk.Tk()
        self.root.title("Manga Screentone DataLoader Stream Viewer")
        self.root.configure(bg="#181818")

        top_bar = tk.Frame(self.root, bg="#222222", padx=10, pady=8)
        top_bar.pack(fill=tk.X)

        self.info_var = tk.StringVar(value="Loading first sample...")
        self.prompt_var = tk.StringVar(value="")

        tk.Label(
            top_bar, textvariable=self.info_var, fg="#e6e6e6", bg="#222222",
            font=("Consolas", 10, "bold"), anchor="w", justify="left",
        ).pack(fill=tk.X)
        tk.Label(
            top_bar, textvariable=self.prompt_var, fg="#ffd27a", bg="#222222",
            font=("Segoe UI", 10), anchor="w", justify="left", wraplength=1350,
        ).pack(fill=tk.X, pady=(3, 0))

        self.img_label = tk.Label(self.root, bg="#181818")
        self.img_label.pack(padx=10, pady=8)

        btn_bar = tk.Frame(self.root, bg="#222222", padx=10, pady=8)
        btn_bar.pack(fill=tk.X)

        tk.Button(
            btn_bar, text="Next (Space / Right / Enter)", command=self.show_next,
            bg="#2d6cdf", fg="white", font=("Segoe UI", 10, "bold"), padx=14, pady=4,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            btn_bar, text="Save PNG (S)", command=self.save_current,
            bg="#3a3a3a", fg="white", font=("Segoe UI", 10), padx=12, pady=4,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            btn_bar, text="Exit (Esc / Q)", command=self.quit_app,
            bg="#b33939", fg="white", font=("Segoe UI", 10, "bold"), padx=14, pady=4,
        ).pack(side=tk.RIGHT)

        self.status_var = tk.StringVar(value="")
        tk.Label(
            btn_bar, textvariable=self.status_var, fg="#9be29b", bg="#222222",
            font=("Consolas", 9),
        ).pack(side=tk.LEFT, padx=12)

        # Key bindings: any navigation key advances, q/Esc exits
        for key in ("<space>", "<Right>", "<Return>", "n", "N"):
            self.root.bind(key, lambda _e: self.show_next())
        for key in ("s", "S"):
            self.root.bind(key, lambda _e: self.save_current())
        for key in ("q", "Q", "<Escape>"):
            self.root.bind(key, lambda _e: self.quit_app())
        self.root.protocol("WM_DELETE_WINDOW", self.quit_app)

        self._tk_img: Optional[ImageTk.PhotoImage] = None

    def _next_raw_sample(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, dict]:
        if self.nhr_reader is not None and self.args.nhr_edit_prob > 0.0:
            if self.rng.random() < self.args.nhr_edit_prob:
                return self.nhr_reader.sample(self.rng)

        try:
            batch = next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            batch = next(self.iterator)

        tgt = _tensor01_to_rgb_u8(batch["target"][0])
        inp = _tensor01_to_rgb_u8(batch["input"][0])
        mask = batch["mask"][0, 0].detach().cpu().numpy()
        bh, bw = batch["bucket"]
        folder = batch["folders"][0]
        m = batch["metrics"][0]

        non_nhr = max(1e-6, 1.0 - self.args.nhr_edit_prob)
        eff_recon = min(1.0, self.args.reconstruct_prob / non_nhr)
        if eff_recon > 0.0 and self.rng.random() < eff_recon:
            inp = tgt.copy()
            mask = np.zeros_like(mask)
            prompt = self.rng.choice(self.reconstruct_prompts)
            info = {
                "source": "reconstruct_manga",
                "folder": folder,
                "size": f"{bw}x{bh}",
                "detail": "identity (target -> target)",
            }
            return inp, tgt, mask, prompt, info

        manga_mass = max(1e-6, non_nhr - self.args.reconstruct_prob)
        eff_csp = min(1.0, self.args.csp_screentone_prob / manga_mass) if self.csp_synth else 0.0
        if eff_csp > 0.0 and self.rng.random() < eff_csp:
            from PIL import ImageFilter
            roll = self.rng.random()
            pat = 1 if roll < 0.55 else (7 if roll < 0.70 else self.rng.choice(self._csp_other_patterns))
            if pat == 7:
                s_cfg = self._csp_st.ToneSettings(pattern=7, density_mode="image", frequency=60.0, dpi=600.0, angle=45, noise_size=self.rng.randint(35, 160))
            else:
                s_cfg = self._csp_st.ToneSettings(pattern=pat, density_mode="image", frequency=float(self.rng.choice([35, 45, 50, 60, 70, 80, 85])), dpi=600.0, angle=int(self.rng.choice([0, 15, 30, 45, 45, 60, 75])))

            if self.rng.random() < 0.50:
                # 50% pure tone field over the whole bucket (blank white inside mask)
                sub = self.rng.random()
                if sub < 0.40:
                    shade_mode = "pure_uniform"
                    val = int(round((1.0 - self.rng.uniform(0.18, 0.85)) * 255.0))
                    shading_u8 = np.full((bh, bw), val, dtype=np.uint8)
                elif sub < 0.80:
                    shade_mode = "pure_linear_grad"
                    theta = self.rng.uniform(0.0, 2.0 * np.pi)
                    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
                    proj = (xx / max(bw - 1, 1) - 0.5) * np.cos(theta) + (yy / max(bh - 1, 1) - 0.5) * np.sin(theta)
                    proj = (proj - proj.min()) / max(float(proj.max() - proj.min()), 1e-6)
                    lo, hi = self.rng.uniform(15.0, 90.0), self.rng.uniform(175.0, 250.0)
                    shading_u8 = np.clip(lo + proj * (hi - lo), 0.0, 255.0).round().astype(np.uint8)
                else:
                    shade_mode = "pure_radial_grad"
                    cx, cy = self.rng.uniform(0.2, 0.8) * bw, self.rng.uniform(0.2, 0.8) * bh
                    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
                    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                    dist = dist / max(float(dist.max()), 1e-6)
                    if self.rng.random() < 0.5:
                        dist = 1.0 - dist
                    lo, hi = self.rng.uniform(15.0, 95.0), self.rng.uniform(180.0, 250.0)
                    shading_u8 = np.clip(lo + dist * (hi - lo), 0.0, 255.0).round().astype(np.uint8)
                out_u8 = self._csp_st.composite(self._csp_renderer.render(s_cfg, (bh, bw), color=shading_u8))[:, :, 0]
                tgt = np.repeat(out_u8[:, :, None], 3, axis=2)
                fill_rgb = np.full_like(tgt, 255)
            else:
                # 50% re-toned real manga page
                line_u8 = _tensor01_to_rgb_u8(batch["lineart"][0])[:, :, 0]
                tgt_u8 = tgt[:, :, 0]
                smooth = np.asarray(
                    Image.fromarray(tgt_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=self.rng.uniform(3.0, 6.5))),
                    dtype=np.float32,
                )
                white_mask = (tgt_u8 > 244) & (line_u8 > 235)
                black_mask = tgt_u8 < 26
                mr = self.rng.random()
                if mr < 0.40:
                    shade_mode = "page_dense_boost"
                    shading = np.power(np.clip(smooth / 255.0, 0.0, 1.0), self.rng.uniform(1.35, 2.3)) * 255.0
                elif mr < 0.75:
                    shade_mode = "page_gradient_boost"
                    theta = self.rng.uniform(0.0, 2.0 * np.pi)
                    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
                    proj = (xx / max(bw - 1, 1) - 0.5) * np.cos(theta) + (yy / max(bh - 1, 1) - 0.5) * np.sin(theta)
                    proj = (proj - proj.min()) / max(float(proj.max() - proj.min()), 1e-6)
                    ramp = self.rng.uniform(25.0, 75.0) + proj * self.rng.uniform(135.0, 210.0)
                    tw = np.clip((242.0 - smooth) / 40.0, 0.0, 1.0)
                    shading = smooth * (1.0 - 0.65 * tw) + ramp * (0.65 * tw)
                else:
                    shade_mode = "page_faithful"
                    shading = smooth
                shading[white_mask] = 255.0
                shading_u8 = np.clip(shading, 0.0, 255.0).round().astype(np.uint8)
                tone_u8 = self._csp_st.composite(self._csp_renderer.render(s_cfg, (bh, bw), color=shading_u8))[:, :, 0]
                out_u8 = np.minimum(tone_u8, line_u8)
                out_u8[white_mask] = 255
                out_u8[black_mask] = np.minimum(out_u8[black_mask], tgt_u8[black_mask])
                tgt = np.repeat(out_u8[:, :, None], 3, axis=2)
                fill_rgb = np.repeat(line_u8[:, :, None], 3, axis=2)

            inp = (mask[:, :, None] * fill_rgb + (1.0 - mask[:, :, None]) * tgt).round().clip(0, 255).astype(np.uint8)
            prompt = self.rng.choice(self.screentone_prompts)
            info = {
                "source": "csp_screentone",
                "folder": folder,
                "size": f"{bw}x{bh}",
                "detail": f"pat={s_cfg.pattern} {int(s_cfg.frequency)}lpi {s_cfg.angle}deg {shade_mode} | mask={m.get('mask_style','?')} ({m.get('mask_ratio',0)*100:.1f}%)",
            }
            return inp, tgt, mask, prompt, info

        prompt = self.rng.choice(self.screentone_prompts)
        detail_parts = [f"mask={m.get('mask_style', '?')} ({m.get('mask_ratio', 0)*100:.1f}%)"]
        if "draft_mean_change" in m:
            detail_parts.append(f"p={m['draft_accept_prob']:.2f}")
            detail_parts.append(f"chg={m['draft_mean_change']:.2f}")
            detail_parts.append(f"diff={m['draft_mean_diff']:.2f}")
            detail_parts.append(f"ink={m['draft_mean_ink']:.2f}")
        info = {
            "source": "manga_screentone",
            "folder": folder,
            "size": f"{bw}x{bh}",
            "detail": " | ".join(detail_parts),
        }
        return inp, tgt, mask, prompt, info

    def _compose_strip(self, inp: np.ndarray, tgt: np.ndarray, mask: np.ndarray) -> Image.Image:
        ov = _make_mask_overlay(tgt, mask)
        h, w = inp.shape[:2]
        pad = 8
        header = 24
        strip = Image.new("RGB", (w * 3 + pad * 2, h + header), (24, 24, 24))
        strip.paste(Image.fromarray(inp), (0, header))
        strip.paste(Image.fromarray(tgt), (w + pad, header))
        strip.paste(Image.fromarray(ov), (w * 2 + pad * 2, header))

        draw = ImageDraw.Draw(strip)
        draw.text((6, 5), "INPUT (control_tensor)", fill=(230, 230, 230))
        draw.text((w + pad + 6, 5), "TARGET (ground truth)", fill=(160, 240, 160))
        draw.text((w * 2 + pad * 2 + 6, 5), "MASK OVERLAY (red = masked/edited)", fill=(255, 160, 140))

        # Fit comfortably on typical laptop screens
        max_w = min(self.args.max_display_width, self.root.winfo_screenwidth() - 80)
        max_h = self.root.winfo_screenheight() - 210
        scale = min(1.0, max_w / strip.width, max_h / strip.height)
        if scale < 1.0:
            strip = strip.resize((int(strip.width * scale), int(strip.height * scale)), Image.Resampling.LANCZOS)
        return strip

    def show_next(self):
        self.status_var.set("Generating...")
        self.root.update_idletasks()
        inp, tgt, mask, prompt, info = self._next_raw_sample()
        self.count += 1
        strip = self._compose_strip(inp, tgt, mask)
        self.current_strip = strip

        self.info_var.set(
            f"#{self.count}  [{info['source']}]  {info['folder']}  |  {info['size']}  |  {info['detail']}"
        )
        self.prompt_var.set(f"Prompt: {prompt}")
        self.status_var.set("")

        self._tk_img = ImageTk.PhotoImage(strip)
        self.img_label.configure(image=self._tk_img)

    def save_current(self):
        if self.current_strip is None:
            return
        out_dir = Path(self.args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"preview_{self.count:04d}.png"
        self.current_strip.save(out_path)
        self.status_var.set(f"Saved: {out_path}")

    def quit_app(self):
        self.root.destroy()

    def run(self):
        self.root.after(50, self.show_next)
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive stream viewer for Manga Screentone DataLoader")
    p.add_argument("--root", type=str, default=r"C:\Users\d\playground\sd-scripts\mangads_flat")
    p.add_argument("--nhr-edit-path", type=str, default=None, help="Optional local NHR-Edit subset dir")
    p.add_argument("--nhr-edit-prob", type=float, default=0.0)
    p.add_argument("--csp-filter-path", type=str, default=None, help="Optional external CSPMangaFilter dir")
    p.add_argument("--csp-screentone-prob", type=float, default=0.10)
    p.add_argument("--reconstruct-prob", type=float, default=0.07)
    p.add_argument("--base-res", type=int, default=512)
    p.add_argument("--bucket-step", type=int, default=32)
    p.add_argument("--max-aspect-ratio", type=float, default=2.0)
    p.add_argument("--bucket-mode", type=str, default="random_fitting", choices=["random_fitting", "closest_aspect"])
    p.add_argument("--sampling-mode", type=str, default="manga_round_robin", choices=["manga_round_robin", "flat"])
    p.add_argument("--max-pages-per-manga-hit", type=int, default=8)
    p.add_argument("--skip-edge-pages", type=int, default=5, help="Skip first/last N pages of each manga folder")
    p.add_argument("--max-crop-retries", type=int, default=4)
    p.add_argument("--pre-filter", type=str, default="vit_small_plus", choices=["vit_small_plus", "histogram", "none"])
    p.add_argument("--no-histogram-gate", action="store_true", help="Disable fast 0.5ms histogram pre-gate before DINOv3")
    p.add_argument("--draft-filter-mode", type=str, default="both", choices=["both", "dense", "head"])
    p.add_argument("--draft-accept-thresh", type=float, default=0.94)
    p.add_argument("--draft-min-mean-change", type=float, default=0.12)
    p.add_argument("--draft-min-mean-diff", type=float, default=0.04)
    p.add_argument("--draft-min-mean-ink", type=float, default=0.03)
    p.add_argument("--enable-post-filter", action="store_true")
    p.add_argument("--mask-mode", type=str, default="mixed", choices=["mixed", "brush", "deformed_patch", "patch"])
    p.add_argument("--mask-min", type=float, default=0.15)
    p.add_argument("--mask-max", type=float, default=0.50)
    p.add_argument("--full-lineart-prob", type=float, default=0.0)
    p.add_argument("--min-masked-change", type=float, default=0.05)
    p.add_argument("--denoiser-strength", type=float, default=1.0)
    p.add_argument("--no-auto-levels", action="store_true")
    p.add_argument("--allow-color", action="store_true")
    p.add_argument("--flip-x", action="store_true")
    p.add_argument("--flip-y", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-display-width", type=int, default=1500)
    p.add_argument("--save-dir", type=str, default=str(REPO_ROOT / "output" / "dataloader_previews"))
    return p.parse_args()


if __name__ == "__main__":
    viewer = DatasetStreamViewer(parse_args())
    viewer.run()
