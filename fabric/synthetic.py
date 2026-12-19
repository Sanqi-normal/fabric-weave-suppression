"""Synthetic fabric / pilling diagnostics with known ground truth.

Each case contains:
    background : low-frequency shading + regular woven texture
    target     : local pilling-like blobs and loose-fibre strokes
    clean      : background base + target (ideal output after weave removal)
    composite  : clean + weave + sensor noise (network input)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


@dataclass
class SyntheticCase:
    seed: int
    composite: np.ndarray  # float32 RGB [0,1]
    clean: np.ndarray  # ideal (base + target), grayscale replicated
    base: np.ndarray  # low-frequency illumination only
    target: np.ndarray  # signed target component
    target_mask: np.ndarray  # bool
    background_mask: np.ndarray  # bool
    patch_mask: np.ndarray  # bool
    meta: dict


def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    return x, y


def _grating(x: np.ndarray, y: np.ndarray, angle: np.ndarray | float, period: float, phase: float) -> np.ndarray:
    u = x * np.cos(angle) + y * np.sin(angle)
    return np.sin(2.0 * np.pi * u / max(period, 1.0) + phase)


def _random_stroke(
    rng: np.random.Generator, shape: tuple[int, int], amp: float
) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    layer = np.zeros((h, w), dtype=np.float32)
    cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
    angle = rng.uniform(0, np.pi)
    length = rng.uniform(12, 48)
    pts = []
    for t in (-0.5, 0.5):
        pts.append(
            (
                int(round(cx + t * length * np.cos(angle))),
                int(round(cy + t * length * np.sin(angle))),
            )
        )
    cv2.line(layer, pts[0], pts[1], 1.0, thickness=int(rng.integers(1, 3)), lineType=cv2.LINE_AA)
    layer = gaussian_filter(layer, 0.7)
    mask = layer > 0.01
    return layer * amp, mask


def make_case(
    seed: int,
    size: int = 384,
    target_freq_overlap: bool = True,
) -> SyntheticCase:
    rng = np.random.default_rng(int(seed))
    x, y = _grid(size)

    # --- low-frequency illumination -------------------------------------
    low = gaussian_filter(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), size * 0.10)
    low = (low - low.mean()) / (low.std() + 1e-6)
    base = 0.56 + 0.10 * low

    # --- woven background ------------------------------------------------
    theta1 = rng.uniform(0, np.pi)
    theta2 = theta1 + np.pi / 2.0 + rng.uniform(-0.22, 0.22)
    p1 = rng.uniform(6.0, 22.0)
    p2 = p1 * rng.uniform(0.82, 1.18)
    # slow phase warp mimics real yarn / viewing variation
    warp = 0.9 * np.sin(2 * np.pi * x / (size * rng.uniform(0.9, 1.6)) + rng.uniform(0, 6.28))
    phase1 = 2 * np.pi * (x * np.cos(theta1) + y * np.sin(theta1)) / p1 + warp
    warp2 = 0.9 * np.sin(2 * np.pi * y / (size * rng.uniform(0.9, 1.6)) + rng.uniform(0, 6.28))
    phase2 = 2 * np.pi * (x * np.cos(theta2) + y * np.sin(theta2)) / p2 + warp2
    a1 = rng.uniform(0.045, 0.115)
    a2 = a1 * rng.uniform(0.5, 1.0)
    weave = a1 * (np.sin(phase1) + 0.30 * np.sin(2 * phase1 + rng.uniform(0, 6.28)))
    weave += a2 * (np.sin(phase2) + 0.25 * np.sin(2 * phase2 + rng.uniform(0, 6.28)))
    # gentle local amplitude variation
    amp_mod = 0.85 + 0.15 * np.sin(2 * np.pi * x / (size * 0.7) + rng.uniform(0, 6.28))
    weave = weave * amp_mod

    # --- pilling targets -------------------------------------------------
    target = np.zeros((size, size), dtype=np.float32)
    target_mask = np.zeros((size, size), dtype=bool)
    patch_mask = np.zeros((size, size), dtype=bool)
    n_blobs = int(rng.integers(4, 11))
    for _ in range(n_blobs):
        cx, cy = rng.uniform(0.08, 0.92) * size, rng.uniform(0.08, 0.92) * size
        # A mixture of small high-frequency and large low-frequency targets
        if target_freq_overlap and rng.random() < 0.55:
            sigma = rng.uniform(1.6, 3.8)  # overlaps weave harmonics
        else:
            sigma = rng.uniform(4.0, 9.0)
        sy = sigma * rng.uniform(1.0, 1.9)
        sx = sigma * rng.uniform(1.0, 1.9)
        ang = rng.uniform(0, np.pi)
        xr = (x - cx) * np.cos(ang) + (y - cy) * np.sin(ang)
        yr = -(x - cx) * np.sin(ang) + (y - cy) * np.cos(ang)
        amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.10, 0.32)
        blob = amp * np.exp(-(xr**2 / (2 * sx**2) + yr**2 / (2 * sy**2)))
        target += blob
        target_mask |= np.abs(blob) > 0.025

    n_strokes = int(rng.integers(2, 7))
    for _ in range(n_strokes):
        stroke, mask = _random_stroke(rng, (size, size), rng.uniform(0.08, 0.25))
        target += stroke
        target_mask |= mask

    # Localized narrow-band patches at the same frequency as the weave. These
    # are the hardest diagnostic: a notch filter cannot tell them apart from
    # the background by frequency alone.
    n_patches = 1 if (target_freq_overlap and rng.random() < 0.65) else 0
    for _ in range(n_patches):
        cx, cy = rng.uniform(0.12, 0.88) * size, rng.uniform(0.12, 0.88) * size
        sigma = rng.uniform(6.0, 14.0)
        phase = rng.uniform(0, 6.28)
        amp = rng.uniform(0.12, 0.28)
        env = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2))
        patch = amp * env * np.sin(phase1 + phase)
        target += patch
        pm = np.abs(patch) > 0.02
        patch_mask |= pm
        target_mask |= pm

    target_mask = cv2.dilate(target_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    background_mask = ~target_mask

    # --- compose ---------------------------------------------------------
    clean = base + target
    sensor = rng.normal(0.0, 0.008, (size, size)).astype(np.float32)
    composite = clean + weave + sensor
    composite = np.clip(composite, 0.0, 1.0)
    clean = np.clip(clean, 0.0, 1.0)

    # Slight warm/cool cast keeps the UI and colour path honest, while metrics
    # are computed on luminance.
    tint = rng.uniform(0.94, 1.06, size=3).astype(np.float32)
    tint /= tint.mean()
    rgb = np.clip(composite[..., None] * tint[None, None, :], 0.0, 1.0).astype(np.float32)

    meta = {
        "seed": int(seed),
        "size": int(size),
        "theta1_deg": float(np.degrees(theta1)),
        "theta2_deg": float(np.degrees(theta2)),
        "period1": float(p1),
        "period2": float(p2),
        "weave_amplitude": float(a1 + a2),
        "n_blobs": n_blobs,
        "n_strokes": n_strokes,
        "n_patches": n_patches,
        "target_coverage": float(target_mask.mean()),
        "patch_coverage": float(patch_mask.mean()),
    }
    return SyntheticCase(
        seed=int(seed),
        composite=rgb,
        clean=clean.astype(np.float32),
        base=base.astype(np.float32),
        target=target.astype(np.float32),
        target_mask=target_mask,
        background_mask=background_mask,
        patch_mask=patch_mask,
        meta=meta,
    )


def save_showcase(out_dir: str | Path, n: int = 6, size: int = 384) -> list[dict]:
    """Save a handful of deterministic composites for the web demo."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    for i in range(n):
        case = make_case(1000 + i, size=size)
        name = f"synth_{i + 1:02d}"
        composite_u8 = (case.composite * 255 + 0.5).astype(np.uint8)
        clean_u8 = np.repeat((case.clean * 255 + 0.5).astype(np.uint8)[..., None], 3, axis=2)
        Image.fromarray(composite_u8).save(out / f"{name}.png", optimize=True)
        Image.fromarray(clean_u8).save(out / f"{name}_clean.png", optimize=True)
        items.append(
            {
                "id": name,
                "file": f"{name}.png",
                "clean": f"{name}_clean.png",
                "meta": case.meta,
                "note": "已知背景与目标的合成诊断案例；清洁参考图仅用于实验评价。",
            }
        )
    (out / "index.json").write_text(
        json.dumps({"cases": items}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return items


def make_nonperiodic_case(
    kind: str = "aperiodic_felt",
    seed: int = 101,
    size: int = 384,
) -> SyntheticCase:
    """Generate non-strongly-periodic / quasi-periodic / aperiodic fabric cases.

    Supported ``kind`` values:
        warped_weave   : strongly curved / perspective-distorted weave
        irregular_slub : random-spacing irregular linen/slub yarns
        aperiodic_felt : isotropic band-pass non-periodic felt/fleece texture
        weak_knit      : weak-contrast warped knit buried in fibrous noise
    """
    rng = np.random.default_rng(int(seed))
    x, y = _grid(size)

    low = gaussian_filter(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), size * 0.12)
    low = (low - low.mean()) / (low.std() + 1e-6)
    base = 0.55 + 0.09 * low

    if kind == "warped_weave":
        xn = (x - size / 2.0) / size
        yn = (y - size / 2.0) / size
        u = x * (1.0 + 0.45 * yn) + 28.0 * np.sin(2.0 * np.pi * yn * 1.1)
        v = y * (1.0 - 0.35 * xn) + 24.0 * np.cos(2.0 * np.pi * xn * 0.9)
        w1 = np.sin(2.0 * np.pi * u / 13.0) + 0.35 * np.sin(4.0 * np.pi * u / 13.0 + 0.6)
        w2 = np.sin(2.0 * np.pi * v / 15.0) + 0.30 * np.sin(4.0 * np.pi * v / 15.0 + 1.1)
        weave = (0.085 * w1 + 0.075 * w2).astype(np.float32)
    elif kind == "irregular_slub":
        weave = np.zeros((size, size), dtype=np.float32)
        pos = 0.0
        while pos < size:
            step = rng.uniform(5.0, 17.0)
            thick = rng.uniform(1.2, 3.2)
            amp = rng.uniform(0.06, 0.14)
            wiggle = rng.uniform(-1.5, 1.5) * np.sin(2.0 * np.pi * y[:, 0] / rng.uniform(40, 120))
            dist = x - (pos + wiggle[:, None])
            weave += (amp * np.exp(-0.5 * (dist / thick) ** 2)).astype(np.float32)
            pos += step
        pos = 0.0
        while pos < size:
            step = rng.uniform(6.0, 19.0)
            thick = rng.uniform(1.2, 3.0)
            amp = rng.uniform(0.05, 0.12)
            wiggle = rng.uniform(-1.5, 1.5) * np.sin(2.0 * np.pi * x[0, :] / rng.uniform(40, 120))
            dist = y - (pos + wiggle[None, :])
            weave += (amp * np.exp(-0.5 * (dist / thick) ** 2)).astype(np.float32)
            pos += step
        weave = weave - gaussian_filter(weave, 14.0)
        weave = (weave / (weave.std() + 1e-6) * 0.095).astype(np.float32)
    elif kind == "aperiodic_felt":
        n = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
        tex = gaussian_filter(n, 1.6) - gaussian_filter(n, 5.5)
        tex2 = gaussian_filter(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), 0.9)
        weave = 0.75 * (tex / (tex.std() + 1e-6)) + 0.25 * (tex2 / (tex2.std() + 1e-6))
        weave = (weave / (weave.std() + 1e-6) * 0.085).astype(np.float32)
    else:  # weak_knit
        p1, p2 = 14.0, 11.0
        warp = 2.2 * np.sin(2.0 * np.pi * x / (size * 0.7))
        w1 = np.sin(2.0 * np.pi * (x * 0.95 + y * 0.31) / p1 + warp)
        w2 = np.sin(2.0 * np.pi * (-x * 0.28 + y * 0.96) / p2 - warp)
        n = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
        fib = gaussian_filter(n, 1.3) - gaussian_filter(n, 4.5)
        fib = fib / (fib.std() + 1e-6)
        weave = (0.038 * w1 + 0.032 * w2 + 0.065 * fib).astype(np.float32)

    target = np.zeros((size, size), dtype=np.float32)
    target_mask = np.zeros((size, size), dtype=bool)
    patch_mask = np.zeros((size, size), dtype=bool)
    for _ in range(7):
        cx, cy = rng.uniform(0.12, 0.88) * size, rng.uniform(0.12, 0.88) * size
        sigma = rng.uniform(3.5, 9.5)
        sx, sy = sigma * rng.uniform(0.9, 1.6), sigma * rng.uniform(0.9, 1.6)
        ang = rng.uniform(0, np.pi)
        xr = (x - cx) * np.cos(ang) + (y - cy) * np.sin(ang)
        yr = -(x - cx) * np.sin(ang) + (y - cy) * np.cos(ang)
        amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.14, 0.30)
        blob = (amp * np.exp(-(xr**2 / (2 * sx**2) + yr**2 / (2 * sy**2)))).astype(np.float32)
        target += blob
        target_mask |= np.abs(blob) > 0.025
    for _ in range(4):
        stroke, mask = _random_stroke(rng, (size, size), rng.uniform(0.12, 0.24))
        target += stroke
        target_mask |= mask

    target_mask = cv2.dilate(target_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    background_mask = ~target_mask
    clean = np.clip(base + target, 0.0, 1.0).astype(np.float32)
    sensor = rng.normal(0.0, 0.008, (size, size)).astype(np.float32)
    composite = np.clip(clean + weave + sensor, 0.0, 1.0).astype(np.float32)
    rgb = np.repeat(composite[..., None], 3, axis=2)
    meta = {
        "seed": int(seed),
        "size": int(size),
        "kind": kind,
        "target_coverage": float(target_mask.mean()),
    }
    return SyntheticCase(
        seed=int(seed),
        composite=rgb,
        clean=clean,
        base=base.astype(np.float32),
        target=target,
        target_mask=target_mask,
        background_mask=background_mask,
        patch_mask=patch_mask,
        meta=meta,
    )
