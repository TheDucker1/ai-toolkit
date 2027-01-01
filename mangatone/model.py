"""MangaTone: Lightweight Two-Path Screentone Inpainting & Extension Network.

Architecture (final v13):
  - Path 1 (Intensity): Patch-16 2D-RoPE QK-Norm SwiGLU ViT (128d x 6) with
    4-stage progressive Bilinear+Conv3x3 decoder -> smooth continuous intensity features (16ch)
    + 1x1 linear intensity probe.
  - Path 2 (Tone Carrier): 6x Axial FFC-ResNet blocks with pure 1x rfft2 + 1D Axial
    Complex Frequency Attention (circular RoPE on fy, 1D RoPE on fx) conditioned on
    rfft2([mask_neg, mask_pos]) and Learned Positive-Mask FiLM.
  - Merger: GroupNorm on h_tone only -> plain Conv3x3-SiLU merger (no GroupNorm after concat).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MangaToneConfig:
    model_type: str = "mangatone"
    in_channels: int = 3
    base_channels: int = 64
    dilations: tuple[int, ...] = (1, 2, 4, 1, 2, 4)
    cond_dim: int = 128
    freq_attn_dim: int = 32
    freq_attn_heads: int = 4
    vit_patch_size: int = 16
    vit_pca_dim: int = 32
    vit_dim: int = 128
    vit_depth: int = 6
    vit_heads: int = 4
    int_channels: int = 16

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dilations"] = list(d["dilations"])
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "MangaToneConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "dilations" in valid:
            valid["dilations"] = tuple(valid["dilations"])
        return cls(**valid)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "MangaToneConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class PositiveMaskEncoder(nn.Module):
    """Pools [mean, std, area_fraction] over mask_pos without hard branching."""

    def __init__(self, feat_ch: int, cond_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_ch * 2 + 1, cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, feat: torch.Tensor, mask_pos: torch.Tensor) -> torch.Tensor:
        m = mask_pos.float()
        f = feat.float()
        area = m.sum(dim=(2, 3))
        area_frac = m.mean(dim=(2, 3))
        denom = area.clamp_min(1.0)
        mu = (f * m).sum(dim=(2, 3)) / denom
        var = (((f - mu.unsqueeze(-1).unsqueeze(-1)) ** 2) * m).sum(dim=(2, 3)) / denom
        sd = var.clamp_min(1e-6).sqrt() * (area > 0.0).float()
        stats = torch.cat([mu, sd, area_frac], dim=1).to(feat.dtype)
        return self.mlp(stats)


def _apply_2d_rope_grid(t: torch.Tensor, gh: int, gw: int, max_period: float = 128.0) -> torch.Tensor:
    _, _, N, D = t.shape
    q = D // 4
    inv_f = math.pi / (max_period ** (torch.arange(0, q, device=t.device, dtype=torch.float32) / max(1, q - 1)))
    yy = torch.arange(gh, device=t.device, dtype=torch.float32)
    xx = torch.arange(gw, device=t.device, dtype=torch.float32)
    fy = torch.outer(yy, inv_f)[:, None, :].expand(gh, gw, q).reshape(N, q)
    fx = torch.outer(xx, inv_f)[None, :, :].expand(gh, gw, q).reshape(N, q)
    cy, sy = fy.cos().to(t.dtype), fy.sin().to(t.dtype)
    cx, sx = fx.cos().to(t.dtype), fx.sin().to(t.dtype)
    t1, t2, t3, t4 = t[..., :q], t[..., q : 2 * q], t[..., 2 * q : 3 * q], t[..., 3 * q : 4 * q]
    return torch.cat([t1 * cy - t2 * sy, t1 * sy + t2 * cy, t3 * cx - t4 * sx, t3 * sx + t4 * cx], dim=-1)


class ViTBlock(nn.Module):
    """2D-RoPE + QK-Norm + SwiGLU Transformer block."""

    def __init__(self, dim: int = 128, heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.heads = heads
        self.hd = dim // heads
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.scale = nn.Parameter(torch.full((1, heads, 1, 1), 8.0))
        self.n2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.w_gate_up = nn.Linear(dim, hid * 2, bias=False)
        self.w_down = nn.Linear(hid, dim, bias=False)

    def forward(self, x: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, N, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q = _apply_2d_rope_grid(F.normalize(q.float(), dim=-1).to(q.dtype), gh, gw) * self.scale.to(q.dtype)
        k = _apply_2d_rope_grid(F.normalize(k.float(), dim=-1).to(k.dtype), gh, gw)
        a = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, D))
        gate, up = self.w_gate_up(self.n2(x)).chunk(2, dim=-1)
        return x + self.w_down(F.silu(gate) * up)


class BottleneckPatchEmbed(nn.Module):
    """Low-rank linear patch embedding: Conv(p, s=p, bias=False) -> Conv(1x1)."""

    def __init__(self, in_ch: int = 3, patch_size: int = 16, pca_dim: int = 32, embed_dim: int = 128):
        super().__init__()
        self.patch_size = patch_size
        self.proj1 = nn.Conv2d(in_ch, pca_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.proj2 = nn.Conv2d(pca_dim, embed_dim, kernel_size=1, stride=1, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        t = self.proj2(self.proj1(x))
        gh, gw = t.shape[2], t.shape[3]
        return t.flatten(2).transpose(1, 2), gh, gw


class IntensityViT(nn.Module):
    """Path 1: Patch-16 2D-RoPE SwiGLU ViT + 4-stage progressive Bilinear+Conv3x3 decoder."""

    def __init__(
        self,
        in_ch: int = 3,
        patch_size: int = 16,
        pca_dim: int = 32,
        dim: int = 128,
        depth: int = 6,
        heads: int = 4,
        out_ch: int = 16,
    ):
        super().__init__()
        if patch_size != 16:
            raise ValueError("IntensityViT progressive decoder expects patch_size=16.")
        self.patch_size = patch_size
        self.dim = dim
        self.out_ch = out_ch
        self.patch_embed = BottleneckPatchEmbed(in_ch=in_ch, patch_size=patch_size, pca_dim=pca_dim, embed_dim=dim)
        self.blocks = nn.ModuleList([ViTBlock(dim=dim, heads=heads) for _ in range(depth)])
        self.norm_final = nn.RMSNorm(dim)

        def _up(ci: int, co: int, act: bool = True) -> nn.Sequential:
            layers: list[nn.Module] = [
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(ci, co, 3, padding=1, padding_mode="reflect"),
            ]
            if act:
                layers.append(nn.SiLU(inplace=True))
            return nn.Sequential(*layers)

        self.dec = nn.Sequential(
            _up(dim, 64, act=True),
            _up(64, 48, act=True),
            _up(48, 32, act=True),
            _up(32, out_ch, act=False),
        )
        self.int_probe = nn.Conv2d(out_ch, 1, 1)

    def forward(
        self, x: torch.Tensor, return_probe: bool = False, return_probe_logits: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, _, H, W = x.shape
        p = self.patch_size
        ph, pw = (p - H % p) % p, (p - W % p) % p
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        tok, gh, gw = self.patch_embed(xp)
        for blk in self.blocks:
            tok = blk(tok, gh, gw)
        feat = self.norm_final(tok).transpose(1, 2).reshape(B, self.dim, gh, gw)
        f_int = self.dec(feat)[:, :, :H, :W]
        if return_probe_logits:
            pred_int = self.int_probe(f_int)
        elif return_probe:
            pred_int = torch.sigmoid(self.int_probe(f_int))
        else:
            pred_int = None
        return f_int, pred_int


def _rope1d_freq(t: torch.Tensor, L: int, circular: bool = False) -> torch.Tensor:
    """1D RoPE along a frequency axis of length L on (B, heads, L, hd).
    Both circular (fy) and non-circular (fx) axes use normalized frequency coordinates
    so the rotary phase of any periodic screentone pitch is invariant to image H and W."""
    _, _, N, D = t.shape
    half = D // 2
    if circular:
        freqs = (2.0 ** torch.arange(0, half, device=t.device, dtype=torch.float32)) * (2.0 * math.pi / float(max(N, 2)))
        pos = torch.arange(N, device=t.device, dtype=torch.float32)
    else:
        freqs = (2.0 ** torch.arange(0, half, device=t.device, dtype=torch.float32)) * math.pi
        pos = torch.linspace(0.0, 1.0, max(N, 1), device=t.device, dtype=torch.float32)
    ang = torch.outer(pos, freqs)
    c, s = ang.cos().to(t.dtype)[None, None], ang.sin().to(t.dtype)[None, None]
    t1, t2 = t[..., :half], t[..., half:]
    return torch.cat([t1 * c - t2 * s, t1 * s + t2 * c], dim=-1)


class AxialFreq1DAttn(nn.Module):
    """1D QK-Norm + RoPE Attention along a full frequency axis (fy or fx)."""

    def __init__(self, dim: int = 32, heads: int = 4, circular: bool = False):
        super().__init__()
        self.heads = heads
        self.hd = dim // heads
        self.circular = circular
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.scale = nn.Parameter(torch.full((1, heads, 1, 1), 8.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q = _rope1d_freq(F.normalize(q.float(), dim=-1).to(q.dtype), L, circular=self.circular) * self.scale.to(q.dtype)
        k = _rope1d_freq(F.normalize(k.float(), dim=-1).to(k.dtype), L, circular=self.circular)
        a = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        return x + self.proj(a.transpose(1, 2).reshape(B, L, D))


class AxialComplexFreqTransform(nn.Module):
    """1x rfft2 with 1D Axial Complex Attention across all H fy-bins & W/2+1 fx-bins."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        attn_dim: int = 32,
        attn_heads: int = 4,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        self.grad_ckpt = grad_ckpt
        mid = out_ch // 2
        self.mid = mid
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.GroupNorm(8, mid),
            nn.SiLU(inplace=True),
        )
        self.in_proj = nn.Conv2d(mid * 3 + 6, attn_dim, 1)
        self.attn_y = AxialFreq1DAttn(attn_dim, heads=attn_heads, circular=True)
        self.attn_x = AxialFreq1DAttn(attn_dim, heads=attn_heads, circular=False)
        self.ffn = nn.Sequential(
            nn.Conv2d(attn_dim, attn_dim * 2, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(attn_dim * 2, mid * 4, 1),
        )
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)
        self.conv2 = nn.Conv2d(mid, out_ch, 1, bias=False)

    def _fft_core(self, x1: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        dtype_in = x1.dtype
        x_f = x1.float()
        B, _, H, W = x_f.shape

        z = torch.fft.rfft2(x_f, norm="ortho")
        zm = torch.fft.rfft2(masks.float(), norm="ortho")
        zr, zi = z.real, z.imag
        Wf = zr.shape[3]
        mag = torch.sqrt(zr * zr + zi * zi + 1e-8)
        m_log = torch.log1p(mag / (mag.mean(dim=(2, 3), keepdim=True) + 1e-5))

        fy = torch.fft.fftfreq(H, device=x1.device, dtype=torch.float32).abs() * 2.0
        fx = torch.fft.rfftfreq(W, device=x1.device, dtype=torch.float32) * 2.0
        pe = torch.stack(torch.meshgrid(fy, fx, indexing="ij"), dim=0).unsqueeze(0).expand(B, -1, -1, -1)

        tok_in = torch.cat(
            [torch.asinh(zr), torch.asinh(zi), m_log, torch.asinh(zm.real), torch.asinh(zm.imag), pe], dim=1
        ).to(dtype_in)
        h = self.in_proj(tok_in)
        D = h.shape[1]

        hy = h.permute(0, 3, 2, 1).reshape(B * Wf, H, D)
        hy = self.attn_y(hy)
        h = hy.reshape(B, Wf, H, D).permute(0, 3, 2, 1)

        hx = h.permute(0, 2, 3, 1).reshape(B * H, Wf, D)
        hx = self.attn_x(hx)
        h = hx.reshape(B, H, Wf, D).permute(0, 3, 1, 2)

        a, b, dr, di = self.ffn(h).float().chunk(4, dim=1)
        a = 6.0 * torch.tanh(a / 6.0)
        b = 6.0 * torch.tanh(b / 6.0)
        ro = (1.0 + a) * zr - b * zi + dr
        io = (1.0 + a) * zi + b * zr + di

        flip_y = (-torch.arange(H, device=x1.device)) % H
        r0 = 0.5 * (ro[:, :, :, :1] + ro[:, :, flip_y, :1])
        i0 = 0.5 * (io[:, :, :, :1] - io[:, :, flip_y, :1])
        if W % 2 == 0:
            rn = 0.5 * (ro[:, :, :, -1:] + ro[:, :, flip_y, -1:])
            in_ = 0.5 * (io[:, :, :, -1:] - io[:, :, flip_y, -1:])
            ro = torch.cat([r0, ro[:, :, :, 1:-1], rn], dim=3)
            io = torch.cat([i0, io[:, :, :, 1:-1], in_], dim=3)
        else:
            ro = torch.cat([r0, ro[:, :, :, 1:]], dim=3)
            io = torch.cat([i0, io[:, :, :, 1:]], dim=3)

        return torch.fft.irfft2(torch.complex(ro, io), s=(H, W), norm="ortho").to(dtype_in)

    def forward(self, x: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        x1 = self.conv1(x)
        if self.training and self.grad_ckpt:
            out = torch.utils.checkpoint.checkpoint(self._fft_core, x1, masks, use_reentrant=False)
        else:
            out = self._fft_core(x1, masks)
        return self.conv2(x1 + out)


class AxialFFCBlock(nn.Module):
    def __init__(
        self,
        ch: int,
        ratio_g: float = 0.5,
        dilation: int = 1,
        attn_dim: int = 32,
        attn_heads: int = 4,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        cg = int(ch * ratio_g)
        cl = ch - cg
        self.cl, self.cg = cl, cg
        self.l2l = nn.Conv2d(cl, cl, 3, padding=dilation, dilation=dilation, padding_mode="reflect", bias=False)
        self.l2g = nn.Conv2d(cl, cg, 3, padding=1, padding_mode="reflect", bias=False)
        self.g2l = nn.Conv2d(cg, cl, 3, padding=1, padding_mode="reflect", bias=False)
        self.g2g = AxialComplexFreqTransform(cg, cg, attn_dim=attn_dim, attn_heads=attn_heads, grad_ckpt=grad_ckpt)
        self.norm_l = nn.GroupNorm(8, cl)
        self.norm_g = nn.GroupNorm(8, cg)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        xl, xg = x[:, : self.cl], x[:, self.cl :]
        out_l = self.act(self.norm_l(self.l2l(xl) + self.g2l(xg)))
        out_g = self.act(self.norm_g(self.l2g(xl) + self.g2g(xg, masks)))
        return torch.cat([out_l, out_g], dim=1)


class AxialFFCResBlock(nn.Module):
    def __init__(
        self,
        ch: int,
        cond_dim: int = 128,
        dilation: int = 1,
        attn_dim: int = 32,
        attn_heads: int = 4,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        self.b1 = AxialFFCBlock(
            ch, ratio_g=0.5, dilation=dilation, attn_dim=attn_dim, attn_heads=attn_heads, grad_ckpt=grad_ckpt
        )
        self.b2 = AxialFFCBlock(
            ch, ratio_g=0.5, dilation=1, attn_dim=attn_dim, attn_heads=attn_heads, grad_ckpt=grad_ckpt
        )
        self.film = nn.Linear(cond_dim, ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, masks: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.b1(x, masks)
        gb = self.film(cond).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        h = h * (1.0 + gamma) + beta
        return x + self.b2(h, masks)


class MangaToneNet(nn.Module):
    """Two-Path Manga Screentone Inpainting Network (~1.94M params).

    Input tensor `x` of shape `(B, 3, H, W)` in `[0, 1]`:
      - `x[:, 0:1]`: grayscale manga image (`img_in`), with masked region set to `1.0` (white)
                     or containing bare black drafted ink lines on white.
      - `x[:, 1:2]`: binary `mask_neg` (`1.0` = hole region to fill with screentone).
      - `x[:, 2:3]`: binary `mask_pos` (`1.0` = optional reference donor tone region; all `0.0` for 1-mask mode).
    """

    def __init__(self, config: MangaToneConfig | None = None, grad_ckpt: bool = False):
        super().__init__()
        self.config = config or MangaToneConfig()
        c = self.config
        self.stem = nn.Sequential(
            nn.Conv2d(c.in_channels, c.base_channels, 5, padding=2, padding_mode="reflect"),
            nn.GroupNorm(8, c.base_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(c.base_channels, c.base_channels, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, c.base_channels),
            nn.SiLU(inplace=True),
        )
        self.pos_enc = PositiveMaskEncoder(c.base_channels, cond_dim=c.cond_dim)
        self.ffc = nn.ModuleList(
            [
                AxialFFCResBlock(
                    c.base_channels,
                    cond_dim=c.cond_dim,
                    dilation=d,
                    attn_dim=c.freq_attn_dim,
                    attn_heads=c.freq_attn_heads,
                    grad_ckpt=grad_ckpt,
                )
                for d in c.dilations
            ]
        )
        self.int_vit = IntensityViT(
            in_ch=c.in_channels,
            patch_size=c.vit_patch_size,
            pca_dim=c.vit_pca_dim,
            dim=c.vit_dim,
            depth=c.vit_depth,
            heads=c.vit_heads,
            out_ch=c.int_channels,
        )
        self.tone_norm = nn.GroupNorm(8, c.base_channels)
        self.merge_head = nn.Sequential(
            nn.Conv2d(c.base_channels + c.int_channels, c.base_channels, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
            nn.Conv2d(c.base_channels, c.base_channels, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
            nn.Conv2d(c.base_channels, 1, 3, padding=1, padding_mode="reflect"),
        )

    def forward_logits(self, x: torch.Tensor, return_intensity: bool = False, return_intensity_logits: bool = False):
        h = self.stem(x)
        cond = self.pos_enc(h, x[:, 2:3])
        masks = x[:, 1:3]
        for blk in self.ffc:
            h = blk(h, masks, cond)
        f_int, pred_int = self.int_vit(
            x,
            return_probe=(return_intensity and not return_intensity_logits),
            return_probe_logits=return_intensity_logits,
        )
        logits = self.merge_head(torch.cat([self.tone_norm(h), f_int], dim=1))
        if return_intensity or return_intensity_logits:
            return logits, pred_int
        return logits

    def forward(self, x: torch.Tensor, return_intensity: bool = False, return_intensity_logits: bool = False):
        if return_intensity or return_intensity_logits:
            logits, pred_int = self.forward_logits(
                x, return_intensity=return_intensity, return_intensity_logits=return_intensity_logits
            )
            return torch.sigmoid(logits), pred_int
        return torch.sigmoid(self.forward_logits(x, return_intensity=False))

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_dir: str | Path = "ZeDakk23519/mangatone",
        device: str | torch.device = "cpu",
        revision: str | None = None,
    ) -> "MangaToneNet":
        """Load MangaToneNet from a local directory or Hugging Face Hub repo."""
        from safetensors.torch import load_file

        p = Path(repo_id_or_dir)
        if p.is_dir():
            cfg_path = p / "config.json"
            wt_path = p / "model.safetensors"
        else:
            from huggingface_hub import hf_hub_download

            cfg_path = Path(hf_hub_download(repo_id=str(repo_id_or_dir), filename="config.json", revision=revision))
            wt_path = Path(hf_hub_download(repo_id=str(repo_id_or_dir), filename="model.safetensors", revision=revision))

        cfg = MangaToneConfig.from_json(cfg_path) if cfg_path.exists() else MangaToneConfig()
        model = cls(cfg)
        state = load_file(str(wt_path), device=str(device))
        model.load_state_dict(state, strict=True)
        return model.to(device).eval()
