"""Visualisation helpers for the web UI and experiment reports."""

from __future__ import annotations

import base64
import io

import matplotlib
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")

_PALETTES = {
    "magma": matplotlib.colormaps["magma"],
    "inferno": matplotlib.colormaps["inferno"],
    "viridis": matplotlib.colormaps["viridis"],
    "coolwarm": matplotlib.colormaps["coolwarm"],
    "gray": matplotlib.colormaps["gray"],
}


def to_u8_rgb(rgb: np.ndarray) -> np.ndarray:
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def colorize(values: np.ndarray, cmap: str = "magma", vmin: float = 0.0, vmax: float = 1.0) -> np.ndarray:
    v = np.clip((values - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    rgba = _PALETTES.get(cmap, _PALETTES["magma"])(v)
    return (rgba[..., :3] * 255.0 + 0.5).astype(np.uint8)


def percentile_norm(values: np.ndarray, lo: float = 1.0, hi: float = 99.5) -> tuple[np.ndarray, float, float]:
    vmin, vmax = np.percentile(values, [lo, hi])
    if vmax <= vmin:
        vmax = vmin + 1e-6
    return np.clip((values - vmin) / (vmax - vmin), 0.0, 1.0), float(vmin), float(vmax)


def texture_image(texture: np.ndarray, stretch: float = 3.0) -> np.ndarray:
    """Signed texture component: red = bright weave, blue = dark weave."""
    limit = float(np.percentile(np.abs(texture), 99.0)) + 1e-6
    limit = min(limit, 0.5)
    v = np.clip(texture / (limit * max(stretch, 0.1)), -1.0, 1.0)
    rgba = _PALETTES["coolwarm"]((v + 1.0) * 0.5)
    return (rgba[..., :3] * 255.0 + 0.5).astype(np.uint8)


def spectrum_image(spec: np.ndarray, peaks: list[dict] | None = None, size: int = 640) -> np.ndarray:
    """Log spectrum with detected peak markers, DC centred."""
    vmin, vmax = np.percentile(spec, [2.0, 99.9])
    v = np.clip((spec - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    rgba = _PALETTES["inferno"](v)
    img = Image.fromarray((rgba[..., :3] * 255.0 + 0.5).astype(np.uint8))
    img = img.resize((size, size), Image.Resampling.BILINEAR)
    if peaks:
        draw = ImageDraw.Draw(img)
        for p in peaks:
            cx = (float(p["fx"]) + 0.5) * size
            cy = (float(p["fy"]) + 0.5) * size
            r = 7
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(150, 255, 210), width=2)
        # centre cross
        draw.line((size / 2 - 6, size / 2, size / 2 + 6, size / 2), fill=(255, 255, 255), width=1)
        draw.line((size / 2, size / 2 - 6, size / 2, size / 2 + 6), fill=(255, 255, 255), width=1)
    return np.asarray(img)


def wavelet_grid(levels: list[np.ndarray], tile: int = 240, gap: int = 8) -> np.ndarray:
    """2x2 grid of per-level Haar detail magnitude maps."""
    tiles: list[np.ndarray] = []
    for lvl in levels[:4]:
        v, _, _ = percentile_norm(lvl, 1.0, 99.2)
        im = Image.fromarray(colorize(v, "magma")).resize((tile, tile), Image.Resampling.BILINEAR)
        tiles.append(np.asarray(im))
    while len(tiles) < 4:
        tiles.append(np.zeros((tile, tile, 3), dtype=np.uint8))
    out = np.full((tile * 2 + gap, tile * 2 + gap, 3), 22, dtype=np.uint8)
    for i, t in enumerate(tiles):
        y = (i // 2) * (tile + gap)
        x = (i % 2) * (tile + gap)
        out[y : y + tile, x : x + tile] = t
    return out


def map_image(values: np.ndarray, cmap: str = "viridis", size: int | None = None) -> np.ndarray:
    v, _, _ = percentile_norm(values, 0.5, 99.5)
    img = Image.fromarray(colorize(v, cmap))
    if size:
        img = img.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(img)


def encode_png(array_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(array_rgb).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def encode_jpeg(array_rgb: np.ndarray, quality: int = 92) -> str:
    buf = io.BytesIO()
    Image.fromarray(array_rgb).save(buf, format="JPEG", quality=quality, subsampling=1)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def encode_image(rgb_float: np.ndarray, fmt: str = "jpeg", quality: int = 92) -> str:
    arr = to_u8_rgb(rgb_float)
    return encode_jpeg(arr, quality) if fmt == "jpeg" else encode_png(arr)
