"""Image loading / saving helpers shared by the app and experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def load_rgb(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """Load an image as float32 RGB in [0, 1], EXIF orientation applied."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        if max_side and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0


def load_rgb_u8(path: str | Path, max_side: int | None = None) -> np.ndarray:
    return (load_rgb(path, max_side=max_side) * 255.0 + 0.5).astype(np.uint8)


def to_u8(rgb: np.ndarray) -> np.ndarray:
    """Clip float RGB [0,1] to uint8."""
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def save_rgb(path: str | Path, rgb: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_u8(rgb)).save(path)


def crop_rgb(rgb: np.ndarray, box: tuple[int, int, int, int] | None) -> np.ndarray:
    """Crop with (x, y, w, h); clamps to image bounds."""
    if box is None:
        return rgb
    h, w = rgb.shape[:2]
    x, y, cw, ch = (int(round(v)) for v in box)
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    cw = max(1, min(cw, w - x))
    ch = max(1, min(ch, h - y))
    return rgb[y : y + ch, x : x + cw]


def resize_max(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Downscale so that max(h, w) <= max_side. Returns (image, applied_scale)."""
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return rgb, 1.0
    scale = max_side / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    im = Image.fromarray(to_u8(rgb)).resize(new_size, Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0, scale
