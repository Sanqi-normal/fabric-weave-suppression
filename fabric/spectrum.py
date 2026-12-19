"""Frequency-domain tools: periodic peak detection and adaptive notch filtering.

Peaks are detected from a Hann-windowed spectrum using DC-masked, scale-aware
local spectral background estimation so coarse low-frequency weaves are not
suppressed by DC leakage. Actual filtering is performed on reflect-padded data
to reduce circular wrap-around, with optional broadband spectral-excess
attenuation to handle quasi-periodic / warped / harmonic-rich weaves.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import maximum_filter


def hann2d(h: int, w: int) -> np.ndarray:
    return np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)


def _blur2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Fast 2-D Gaussian blur via OpenCV with replicate border."""
    s = float(sigma)
    if s <= 1e-4:
        return arr.astype(np.float32, copy=True)
    return cv2.GaussianBlur(
        arr.astype(np.float32, copy=False),
        (0, 0),
        sigmaX=s,
        sigmaY=s,
        borderType=cv2.BORDER_REPLICATE,
    )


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


def _dc_masked_background(
    mag_s: np.ndarray,
    radius: np.ndarray,
    min_freq: float,
    bg_sigma: float,
) -> np.ndarray:
    """Compute local spectral floor while excluding DC leakage."""
    bg_mask = (radius >= min_freq * 0.7).astype(np.float32)
    num = _blur2d(mag_s * bg_mask, bg_sigma)
    den = _blur2d(bg_mask, bg_sigma) + 1e-9
    return num / den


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
    and is ``prominence`` times brighter than its DC-masked local spectral
    background. Peaks are greedily de-duplicated, including their conjugate
    counterparts.
    """
    g = np.asarray(gray, dtype=np.float32)
    h, w = g.shape
    if min(h, w) < 32:
        return []

    g = g - float(g.mean())
    win = hann2d(h, w)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(g * win)))
    mag_s = _blur2d(mag, 0.8)

    fy, fx, radius = frequency_grid((h, w))
    valid = (radius >= min_freq) & (radius <= max_freq)
    if not np.any(valid):
        return []

    # Scale-aware DC-masked spectral background so low-frequency weave peaks
    # in smaller tiles are not drowned out by DC leakage.
    bg_sigma = float(np.clip(min(h, w) / 64.0, 2.2, 4.5))
    bg = _dc_masked_background(mag_s, radius, min_freq, bg_sigma)
    ratio = mag_s / (bg + 1e-9)

    floor = float(np.percentile(mag_s[valid], 65.0))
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
    return (
        np.fft.fftfreq(h).astype(np.float32).reshape(-1, 1),
        np.fft.fftfreq(w).astype(np.float32).reshape(1, -1),
    )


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


def broadband_notch_filter(
    gray: np.ndarray,
    peaks: list[dict],
    sigma_px: float = 3.6,
    pad_frac: float = 0.12,
    min_freq: float = 0.02,
    max_freq: float = 0.45,
    excess_thresh: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive notch combining explicit peaks with soft spectral-excess suppression.

    In addition to Gaussian notches around detected periodic peaks (and their
    harmonics), any spectral ridge/arc in ``[min_freq, max_freq]`` whose
    magnitude exceeds ``excess_thresh`` times the local DC-masked floor is
    smoothly attenuated. This captures broadened quasi-periodic lobes, curved
    weaves, and intermodulation harmonics without disturbing compact targets.
    """
    g = np.asarray(gray, dtype=np.float32)
    h, w = g.shape
    padded, ph, pw = _pad(g, pad_frac)
    H, W = padded.shape
    spec = np.fft.fft2(padded)

    att = (
        notch_attenuation(padded.shape, peaks, sigma_px, reference_side=min(h, w))
        if peaks
        else np.zeros((H, W), dtype=np.float32)
    )

    mag = np.abs(np.fft.fftshift(spec)).astype(np.float32)
    mag_s = _blur2d(mag, 1.0)
    _, _, radius = frequency_grid((H, W))
    valid = (radius >= min_freq) & (radius <= max_freq)
    bg_sigma = float(np.clip(min(H, W) / 48.0, 3.0, 7.0))
    bg = _dc_masked_background(mag_s, radius, min_freq, bg_sigma)
    ratio = mag_s / (bg + 1e-9)

    excess = np.where(
        valid & (ratio > excess_thresh),
        np.clip((ratio - excess_thresh) / (ratio + 1e-6), 0.0, 0.95),
        0.0,
    ).astype(np.float32)
    excess = _blur2d(excess, 1.2)
    att = np.maximum(att, np.fft.ifftshift(excess))

    filtered = np.real(np.fft.ifft2(spec * (1.0 - att)))
    return filtered[ph : ph + h, pw : pw + w].astype(np.float32), att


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
