"""Frequency-domain tools: periodic peak detection and Gaussian notch filtering.

The baseline follows the course pipeline:
    grayscale -> FFT -> periodic peak estimation -> Gaussian notch -> inverse FFT
Peaks are detected from a Hann-windowed spectrum, while actual filtering is
performed on reflect-padded data to reduce circular wrap-around.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


def hann2d(h: int, w: int) -> np.ndarray:
    return np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)


def frequency_grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalized frequency grids in cycles/pixel, with DC at the centre."""
    h, w = shape
    fy = ((np.arange(h, dtype=np.float32) - h / 2.0) / h).reshape(-1, 1)
    fx = ((np.arange(w, dtype=np.float32) - w / 2.0) / w).reshape(1, -1)
    radius = np.sqrt(fy**2 + fx**2)
    return np.broadcast_to(fy, (h, w)).copy(), np.broadcast_to(fx, (h, w)).copy(), radius


def spectrum_magnitude(gray: np.ndarray) -> np.ndarray:
    """Hann-windowed, fftshifted log-magnitude spectrum for display/analysis."""
    g = np.asarray(gray, dtype=np.float32)
    g = g - float(g.mean())
    win = hann2d(*g.shape)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(g * win)))
    return np.log1p(mag)


def detect_periodic_peaks(
    gray: np.ndarray,
    min_freq: float = 0.03,
    max_freq: float = 0.45,
    max_peaks: int = 10,
    prominence: float = 2.8,
    min_distance: int = 5,
) -> list[dict]:
    """Detect isolated periodic spectral peaks.

    A peak is kept when it is a local maximum, lies in the useful radial band
    and is ``prominence`` times brighter than its local spectral background.
    Peaks are greedily de-duplicated, including their conjugate counterparts.
    """
    g = np.asarray(gray, dtype=np.float32)
    h, w = g.shape
    if min(h, w) < 32:
        return []

    g = g - float(g.mean())
    win = hann2d(h, w)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(g * win)))
    mag_s = gaussian_filter(mag, 0.8)

    # Local background via a broad Gaussian: a weave peak is narrow, so the
    # smoothed spectrum is dominated by the surrounding spectral floor.
    bg = gaussian_filter(mag_s, 4.0, mode="nearest")
    ratio = mag_s / (bg + 1e-9)

    fy, fx, radius = frequency_grid((h, w))
    valid = (radius >= min_freq) & (radius <= max_freq)
    if not np.any(valid):
        return []
    floor = float(np.percentile(mag_s[valid], 70.0))

    is_max = mag_s >= maximum_filter(mag_s, size=3, mode="nearest")
    cand = valid & is_max & (ratio >= prominence) & (mag_s >= floor)
    yy, xx = np.nonzero(cand)
    if yy.size == 0:
        return []

    scores = mag_s[yy, xx] * np.sqrt(ratio[yy, xx])
    order = np.argsort(scores)[::-1]

    accepted: list[tuple[float, float]] = []
    peaks: list[dict] = []
    min_sq = float(min_distance**2)
    for idx in order:
        py, px = float(fy[yy[idx], xx[idx]]), float(fx[yy[idx], xx[idx]])
        # Skip if too close (in spectrum pixels) to an accepted peak or its
        # conjugate. Frequency values are cycles/pixel, so scale back by the
        # image size before applying the distance threshold.
        too_close = False
        for ay, ax in accepted:
            if ((py - ay) * h) ** 2 + ((px - ax) * w) ** 2 < min_sq:
                too_close = True
                break
            if ((py + ay) * h) ** 2 + ((px + ax) * w) ** 2 < min_sq:
                too_close = True
                break
        if too_close:
            continue
        accepted.append((py, px))
        peaks.append(
            {
                "fy": py,
                "fx": px,
                "period": float(1.0 / max(np.hypot(py, px), 1e-9)),
                "angle": float(np.degrees(np.arctan2(py, px))),
                "ratio": float(ratio[yy[idx], xx[idx]]),
                "magnitude": float(mag_s[yy[idx], xx[idx]]),
                "score": float(scores[idx]),
            }
        )
        if len(peaks) >= max_peaks:
            break
    return peaks


def _pad(gray: np.ndarray, pad_frac: float) -> tuple[np.ndarray, int, int]:
    h, w = gray.shape
    ph = max(4, int(round(h * pad_frac)))
    pw = max(4, int(round(w * pad_frac)))
    return np.pad(gray, ((ph, ph), (pw, pw)), mode="reflect"), ph, pw


def _fft_freqs(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    return np.fft.fftfreq(h).astype(np.float32).reshape(-1, 1), np.fft.fftfreq(w).astype(np.float32).reshape(1, -1)


def notch_attenuation(
    shape: tuple[int, int],
    peaks: list[dict],
    sigma_px: float,
    reference_side: int,
) -> np.ndarray:
    """Gaussian attenuation map (0..1) containing every peak and conjugate."""
    if not peaks:
        return np.zeros(shape, dtype=np.float32)
    fy, fx = _fft_freqs(shape)
    sigma_f = max(float(sigma_px) / max(1, reference_side), 1e-5)
    att = np.zeros(shape, dtype=np.float32)
    inv = 1.0 / (2.0 * sigma_f**2)
    for p in peaks:
        py, px = float(p["fy"]), float(p["fx"])
        depth = float(p.get("depth", 1.0))
        for sy in (1.0, -1.0):
            for sx in (1.0, -1.0):
                d2 = (fy - sy * py) ** 2 + (fx - sx * px) ** 2
                att = np.maximum(att, depth * np.exp(-d2 * inv))
    return att


def notch_filter(
    gray: np.ndarray,
    peaks: list[dict],
    sigma_px: float = 2.5,
    pad_frac: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply symmetric Gaussian notches; returns (filtered, attenuation)."""
    g = np.asarray(gray, dtype=np.float32)
    if not peaks:
        return g.copy(), np.zeros(g.shape, dtype=np.float32)

    padded, ph, pw = _pad(g, pad_frac)
    h, w = g.shape
    att = notch_attenuation(padded.shape, peaks, sigma_px, reference_side=min(h, w))
    spec = np.fft.fft2(padded)
    filtered = np.real(np.fft.ifft2(spec * (1.0 - att)))
    filtered = filtered[ph : ph + h, pw : pw + w]
    return filtered.astype(np.float32), att


def band_components(
    gray: np.ndarray,
    peaks: list[dict],
    sigma_px: float = 2.5,
    pad_frac: float = 0.12,
) -> list[np.ndarray]:
    """Extract each detected frequency band as a zero-mean spatial component."""
    g = np.asarray(gray, dtype=np.float32)
    if not peaks:
        return []
    padded, ph, pw = _pad(g, pad_frac)
    h, w = g.shape
    fy, fx = _fft_freqs(padded.shape)
    sigma_f = max(float(sigma_px) / max(1, min(h, w)), 1e-5)
    inv = 1.0 / (2.0 * sigma_f**2)
    spec = np.fft.fft2(padded)
    comps: list[np.ndarray] = []
    for p in peaks:
        py, px = float(p["fy"]), float(p["fx"])
        att = np.zeros(padded.shape, dtype=np.float32)
        for sy in (1.0, -1.0):
            for sx in (1.0, -1.0):
                d2 = (fy - sy * py) ** 2 + (fx - sx * px) ** 2
                att = np.maximum(att, np.exp(-d2 * inv))
        comp = np.real(np.fft.ifft2(spec * att))
        comps.append(comp[ph : ph + h, pw : pw + w].astype(np.float32))
    return comps


def band_energy(gray: np.ndarray, peaks: list[dict], sigma_px: float, reference_side: int) -> float:
    """Energy inside the selected notch bands (used before/after comparisons)."""
    g = np.asarray(gray, dtype=np.float32)
    if not peaks:
        return 0.0
    spec = np.fft.fft2(g)
    att = notch_attenuation(g.shape, peaks, sigma_px, reference_side)
    return float(np.sum(np.abs(spec) ** 2 * att))
