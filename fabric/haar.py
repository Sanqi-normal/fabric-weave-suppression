"""Minimal dependency-free 2-D Haar wavelet analysis.

PyWavelets is intentionally not required: the course pipeline only needs a
forward multi-level Haar decomposition for multi-scale structure inspection.
"""

from __future__ import annotations

import numpy as np


def _pad_even(x: np.ndarray) -> np.ndarray:
    h, w = x.shape
    ph, pw = h % 2, w % 2
    if ph or pw:
        x = np.pad(x, ((0, ph), (0, pw)), mode="reflect")
    return x


def haar_dwt2(img: np.ndarray, levels: int = 4) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Orthonormal-ish 2-D Haar decomposition.

    Returns the final approximation and a list of (LH, HL, HH) detail
    coefficient arrays for levels 1..levels (level 1 = finest).
    """
    approx = np.asarray(img, dtype=np.float32)
    details: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for _ in range(levels):
        approx = _pad_even(approx)
        a = approx[0::2, 0::2]
        b = approx[0::2, 1::2]
        c = approx[1::2, 0::2]
        d = approx[1::2, 1::2]
        ll = (a + b + c + d) * 0.5
        lh = (a + b - c - d) * 0.5
        hl = (a - b + c - d) * 0.5
        hh = (a - b - c + d) * 0.5
        details.append((lh, hl, hh))
        approx = ll
    return approx, details


def upsample_to(coeff: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour upsample of a detail plane to the full image size."""
    h, w = shape
    ch, cw = coeff.shape
    yi = np.minimum((np.arange(h) * ch / h).astype(np.int32), ch - 1)
    xi = np.minimum((np.arange(w) * cw / w).astype(np.int32), cw - 1)
    return coeff[yi][:, xi]


def detail_energy(coeffs: tuple[np.ndarray, np.ndarray, np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Rectified multi-orientation detail magnitude at full resolution."""
    out = np.zeros(shape, dtype=np.float32)
    for plane in coeffs:
        out += np.abs(upsample_to(plane, shape))
    return out / 3.0
