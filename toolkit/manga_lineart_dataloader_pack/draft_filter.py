"""Frozen DINOv3 ViT-S+/16 + Multi-Scale Dense Erika Drafting Pre-Filter.

Predicts on any (H, W) grayscale crop (divisible by 16) BEFORE running erika.pth:
  - dense_pred: (3, H/16, W/16) in [0, 1] -> [pos_change_frac, mean_abs_diff, line_ink_frac]
  - mean_change: dense_pred[0].mean() — predicted fraction of the image changed by erika.pth
  - accept_prob: sigmoid(accept_logit) — learned global acceptance score (Val AUC = 0.9817)

Two clean single-threshold modes (zero nested heuristics):
  - mode="dense" (min_mean_change=0.08): keep if >= 8% of image changes
      Val (n=600): 84.8% TNR, 95.1% TPR, 97.2% Prec  (at 0.10: 92.4% TNR, 89.6% TPR, 98.5% Prec)
  - mode="head"  (accept_thresh=0.92):   keep if learned accept_prob >= 0.92
      Val (n=600): 88.0% TNR, 94.1% TPR, 97.8% Prec
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Literal, Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_DRAFT_HEAD_WEIGHTS = Path(__file__).resolve().parent / "weights" / "erika_draft_vits16plus.pt"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _MultiScaleDraftHead(nn.Module):
    def __init__(self, stage_channels, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        in_ch = sum(stage_channels)
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_dim // 2),
            nn.GELU(),
        )
        feat_dim = hidden_dim // 2
        self.dense_out = nn.Conv2d(feat_dim, 3, kernel_size=1)
        self.global_out = nn.Sequential(
            nn.Linear(feat_dim * 2 + 6, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, stages: Tuple[torch.Tensor, ...], target_hw: Tuple[int, int]):
        aligned = [
            s if s.shape[-2:] == target_hw else F.interpolate(s, size=target_hw, mode="bilinear", align_corners=False)
            for s in stages
        ]
        fused = self.fuse(torch.cat(aligned, dim=1))
        dense_pred = torch.sigmoid(self.dense_out(fused))
        gap = fused.mean(dim=(2, 3))
        gmp = fused.amax(dim=(2, 3))
        d_mean = dense_pred.mean(dim=(2, 3))
        d_std = dense_pred.std(dim=(2, 3), unbiased=False)
        accept_logit = self.global_out(torch.cat([gap, gmp, d_mean, d_std], dim=1)).squeeze(-1)
        return dense_pred, accept_logit


class DINOv3DraftFilter(nn.Module):
    """Neural pre-filter running frozen DINOv3 ViT-S+/16 (layers 3,6,9,12) + trained head."""

    def __init__(
        self,
        head_weights: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "cuda",
        mode: Literal["dense", "head"] = "dense",
        min_mean_change: float = 0.10,
        accept_thresh: float = 0.92,
        vit_layers: Tuple[int, ...] = (3, 6, 9, 12),
        use_amp: bool = True,
    ):
        super().__init__()
        from transformers import AutoModel

        w_path = Path(head_weights) if head_weights is not None else DEFAULT_DRAFT_HEAD_WEIGHTS
        if not w_path.is_file():
            raise FileNotFoundError(f"Draft filter head checkpoint not found: {w_path}")

        self.device_obj = torch.device(device)
        self.mode = mode
        self.min_mean_change = float(min_mean_change)
        self.accept_thresh = float(accept_thresh)
        self.vit_layers = vit_layers
        self.use_amp = use_amp and self.device_obj.type == "cuda"

        ckpt = torch.load(str(w_path), map_location=self.device_obj, weights_only=False)
        self.backbone = AutoModel.from_pretrained(ckpt["model_id"])
        self.patch_size = int(getattr(self.backbone.config, "patch_size", 16))
        self.num_prefix = 1 + int(getattr(self.backbone.config, "num_register_tokens", 0))

        self.head = _MultiScaleDraftHead(ckpt["stage_channels"], hidden_dim=ckpt["hidden_dim"])
        self.head.load_state_dict(ckpt["head_state_dict"], strict=True)

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.requires_grad_(False).eval().to(self.device_obj)

    @torch.inference_mode()
    def predict(self, gray_255: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        """Return (dense_pred (3, H/16, W/16), mean_change, accept_prob)."""
        H, W = gray_255.shape
        gh, gw = H // self.patch_size, W // self.patch_size
        x = (gray_255.to(self.device_obj, dtype=torch.float32) / 255.0).clamp(0.0, 1.0)
        x = x.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            out = self.backbone(pixel_values=x, output_hidden_states=True)
        stages = tuple(
            out.hidden_states[idx][:, self.num_prefix :, :]
            .transpose(1, 2)
            .reshape(1, -1, gh, gw)
            .float()
            for idx in self.vit_layers
        )
        dense_pred, accept_logit = self.head(stages, (gh, gw))
        dense_pred = dense_pred[0]
        mean_change = float(dense_pred[0].mean().item())
        accept_prob = float(torch.sigmoid(accept_logit[0]).item())
        return dense_pred, mean_change, accept_prob

    @torch.inference_mode()
    def check_pre_tensor(self, gray_255: torch.Tensor) -> Tuple[bool, str, Dict[str, float]]:
        dense_pred, mean_change, accept_prob = self.predict(gray_255)
        metrics = {
            "draft_mean_change": round(mean_change, 4),
            "draft_mean_diff": round(float(dense_pred[1].mean().item()), 4),
            "draft_mean_ink": round(float(dense_pred[2].mean().item()), 4),
            "draft_accept_prob": round(accept_prob, 4),
        }
        if self.mode == "dense":
            ok = mean_change >= self.min_mean_change
            reason = "pre:ok" if ok else "pre:low_change"
        elif self.mode == "head":
            ok = accept_prob >= self.accept_thresh
            reason = "pre:ok" if ok else "pre:draft_head_reject"
        else:
            raise ValueError(f"Unknown draft filter mode: {self.mode}")
        return ok, reason, metrics
