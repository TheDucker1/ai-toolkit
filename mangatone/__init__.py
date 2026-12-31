"""MangaTone: Lightweight Two-Path Screentone Inpainting & Extension Network."""

from .infer import inpaint_screentone
from .model import MangaToneConfig, MangaToneNet

__all__ = ["MangaToneConfig", "MangaToneNet", "inpaint_screentone"]
