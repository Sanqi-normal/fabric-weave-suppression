"""End-to-end fabric texture suppression pipeline.

Output model (as in the project proposal):

    I_out = I_in - s * C * (1 - P) * T

where
    s : user processing strength
    C : local periodicity confidence (0..1)
    P : local detail-protection weight (0..1)
    T : estimated periodic weave component

Three calibrated operating points are exposed for ablation:
    baseline : global notch filter, C = 1, P = 0
    local    : overlapping-window adaptive notch, local C, P = 0
    full     : local adaptive notch + multi-scale detail protection

Real fabric weave is usually not a single stable sinusoid: its spectral energy
is spread and drifts across the photo. The local path therefore estimates the
periodic component on overlapping windows (Hann analysis/synthesis), which
tracks that drift and avoids hard tile seams. The global path remains the
reproducible baseline used for comparison and failure analysis.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .haar import haar_dwt2
from .imageio import to_u8
from .spectrum import (
    band_energy,
    detect_periodic_peaks,
    hann2d,
    notch_filter,
    spectrum_magnitude,
)


@dataclass
class ProcessParams:
    method: str = "full"  # baseline | local | full
    strength: float = 0.9
    max_peaks: int = 10
    notch_sigma: float = 3.2
    min_freq: float = 0.02
    max_freq: float = 0.45
    prominence: float = 2.8
    win_size: int = 192
    win_overlap: float = 0.5
    local_base_sigma: float = 10.0
    protection_gain: float = 1.0
    baseline_harmonics: int = 2
    pad_frac: float = 0.12

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProcessResult:
    rgb: np.ndarray
    original: np.ndarray
    texture: np.ndarray
    confidence: np.ndarray
    protection: np.ndarray
    gain: np.ndarray
    spectrum_before: np.ndarray
    spectrum_after: np.ndarray
    wavelet_levels: list[np.ndarray] = field(default_factory=list)
    peaks: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _to_lab_l(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u8 = to_u8(rgb)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab, lab[..., 0] / 255.0


def _from_lab_l(lab: np.ndarray, lum: np.ndarray) -> np.ndarray:
    lab = lab.copy()
    lab[..., 0] = np.clip(lum, 0.0, 1.0) * 255.0
    rgb = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return rgb.astype(np.float32) / 255.0


def _fast_blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Downsample–blur–upsample for large Gaussian radii (smooth surrounds)."""
    sigma = float(sigma)
    if sigma < 3.0:
        return gaussian_filter(x, sigma, mode="nearest")
    h, w = x.shape
    factor = max(1, int(sigma / 4.0))
    if factor <= 1:
        return gaussian_filter(x, sigma, mode="nearest")
    sw, sh = max(8, w // factor), max(8, h // factor)
    small = cv2.resize(x.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    small = gaussian_filter(small, max(0.6, sigma / factor), mode="nearest")
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def expand_harmonics(peaks: list[dict], orders: int = 2) -> list[dict]:
    """Add weak harmonic notches (2f, 3f, ...) for non-sinusoidal weave."""
    out: list[dict] = []
    for p in peaks:
        out.append(dict(p))
        for o in range(2, int(orders) + 2):
            fy, fx = float(p["fy"]) * o, float(p["fx"]) * o
            if abs(fy) >= 0.48 or abs(fx) >= 0.48:
                break
            q = dict(p)
            q["fy"], q["fx"] = fy, fx
            q["depth"] = 1.0 / (o**1.15)
            q["harmonic"] = o
            out.append(q)
    return out


def _tile_starts(length: int, win: int, step: int) -> list[int]:
    starts = list(range(0, max(1, length - win + 1), step))
    if starts[-1] != length - win:
        starts.append(length - win)
    return starts


def _peak_confidence(peaks: list[dict], lo: float = 1.2, hi: float = 4.5) -> float:
    if not peaks:
        return 0.0
    ratio = max(float(p.get("ratio", 1.0)) for p in peaks)
    c = (np.log(max(ratio, 1.0)) - np.log(lo)) / (np.log(hi) - np.log(lo))
    return float(np.clip(c, 0.0, 1.0))


def local_notch_filter(
    gray: np.ndarray,
    params: ProcessParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Overlapping-window adaptive notch filtering.

    Returns:
        filtered luminance, confidence map, high-pass detail, filtered detail,
        tile statistics.
    """
    h, w = gray.shape
    base_sigma = max(2.0, float(params.local_base_sigma))
    base = _fast_blur(gray, base_sigma)
    detail = gray - base

    win = int(min(params.win_size, h, w))
    win -= win % 2
    if win < 48:
        conf = np.ones((h, w), dtype=np.float32)
        return gray.copy(), conf, detail, detail.copy(), {
            "tiles": 0,
            "tiles_with_peaks": 0,
            "mean_local_peaks": 0.0,
        }

    step = max(8, int(round(win * (1.0 - float(params.win_overlap)))))
    ys = _tile_starts(h, win, step)
    xs = _tile_starts(w, win, step)
    wa = hann2d(win, win)

    acc = np.zeros((h, w), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)
    conf_grid = np.zeros((len(ys), len(xs)), dtype=np.float32)
    peak_counts: list[int] = []

    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            tile = detail[y0 : y0 + win, x0 : x0 + win]
            peaks = detect_periodic_peaks(
                tile,
                min_freq=params.min_freq,
                max_freq=params.max_freq,
                max_peaks=min(int(params.max_peaks), 6),
                prominence=params.prominence,
            )
            filtered_tile, _ = notch_filter(
                tile, expand_harmonics(peaks, orders=1), sigma_px=params.notch_sigma, pad_frac=0.12
            )
            peak_counts.append(len(peaks))
            acc[y0 : y0 + win, x0 : x0 + win] += filtered_tile * wa
            wsum[y0 : y0 + win, x0 : x0 + win] += wa
            conf_grid[iy, ix] = _peak_confidence(peaks)

    filtered_detail = acc / np.maximum(wsum, 1e-6)
    # Interpolate the coarse confidence field smoothly instead of showing the
    # tile grid. The first/last tile centres are inset, so cubic resizing is
    # followed by a light edge-preserving blur.
    confidence = cv2.resize(conf_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    confidence = gaussian_filter(
        np.clip(confidence, 0.0, 1.0), sigma=max(2.0, win / 12.0), mode="nearest"
    )
    confidence = np.clip(confidence, 0.0, 1.0).astype(np.float32)
    filtered = (base + filtered_detail).astype(np.float32)
    stats = {
        "tiles": int(len(peak_counts)),
        "tiles_with_peaks": int(sum(1 for c in peak_counts if c > 0)),
        "mean_local_peaks": float(np.mean(peak_counts)) if peak_counts else 0.0,
    }
    return filtered, confidence, detail, filtered_detail, stats


def localized_band_salience(
    gray: np.ndarray,
    peaks: list[dict],
    sigma_px: float = 3.2,
    max_bands: int = 4,
    pad_frac: float = 0.12,
) -> np.ndarray:
    """Salience of compact narrow-band structures around detected peaks.

    A localized patch at the weave frequency produces a compact bump in the
    analytic amplitude of that band, whereas an extended weave has a smooth
    amplitude. The amplitude centre-surround ratio therefore gives a cue that
    frequency-domain filtering alone cannot provide.
    """
    h, w = gray.shape
    out = np.zeros((h, w), dtype=np.float32)
    if not peaks:
        return out
    ph = max(4, int(round(h * pad_frac)))
    pw = max(4, int(round(w * pad_frac)))
    padded = np.pad(gray, ((ph, ph), (pw, pw)), mode="reflect")
    H, W = padded.shape
    fy = np.fft.fftfreq(H).astype(np.float32).reshape(-1, 1)
    fx = np.fft.fftfreq(W).astype(np.float32).reshape(1, -1)
    spec = np.fft.fft2(padded)
    sigma_f = max(float(sigma_px) / max(1, min(h, w)), 1e-5)
    inv = 1.0 / (2.0 * sigma_f**2)
    ordered = sorted(peaks, key=lambda p: float(p.get("magnitude", 0.0)), reverse=True)[:max_bands]

    for p in ordered:
        py, px = float(p["fy"]), float(p["fx"])
        d2 = (fy - py) ** 2 + (fx - px) ** 2
        band = np.exp(-d2 * inv)
        analytic = np.fft.ifft2(spec * band)[ph : ph + h, pw : pw + w]
        amplitude = np.abs(analytic).astype(np.float32)
        for radius in (max(8.0, min(h, w) / 16.0), max(14.0, min(h, w) / 8.0)):
            surround = _fast_blur(amplitude, radius)
            ratio = amplitude / (surround + 1e-6)
            s = np.clip((ratio - 1.10) / 0.45, 0.0, 1.0)
            out = np.maximum(out, s)
    out = gaussian_filter(out, 1.2, mode="nearest")
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def detail_protection(
    detail: np.ndarray,
    filtered_detail: np.ndarray,
    texture: np.ndarray,
    confidence: np.ndarray,
    band_salience: np.ndarray | None = None,
    gain: float = 1.0,
) -> np.ndarray:
    """Protect irregular / compact detail that the notch stage could remove.

    Two complementary terms are used:
    * residual detail that survives the notch stage (fuzz, pills);
    * center-surround salience at several scales, computed both on the full
      high-pass image and on the removed narrow-band component. Uniform weave
      has similar energy inside and outside the surround, whereas a compact
      same-frequency patch or a pill stands out.
    """
    h, w = detail.shape
    resid = np.abs(filtered_detail).astype(np.float32)

    e1 = np.sqrt(gaussian_filter(resid**2, 2.0, mode="nearest"))
    e2 = np.sqrt(_fast_blur(resid**2, 6.0))
    multi = 0.7 * e1 + 0.3 * e2
    p97 = float(np.percentile(multi, 97.0)) + 1e-6
    residual = np.clip(multi / p97, 0.0, 1.0)
    residual *= 0.2 + 0.8 * np.clip(1.0 - confidence, 0.0, 1.0)

    def salience(plane: np.ndarray) -> np.ndarray:
        e = np.sqrt(gaussian_filter(plane.astype(np.float32) ** 2, 1.5, mode="nearest"))
        best = np.zeros_like(e, dtype=np.float32)
        base = max(5.0, min(h, w) / 64.0)
        for radius in (base, base * 2.0, base * 4.0):
            surround = _fast_blur(e, radius)
            s = np.clip(e - 0.92 * surround, 0.0, None)
            p = float(np.percentile(s, 99.5)) + 1e-6
            best = np.maximum(best, np.clip(s / p, 0.0, 1.0))
        return best

    sal = np.maximum(salience(np.abs(detail)), salience(np.abs(texture)))
    if band_salience is not None:
        sal = np.maximum(sal, band_salience)
    protect = 0.20 * residual + 0.80 * sal
    # Suppress low-level protection noise so that weakly salient weave is not
    # treated as a target; keep compact, high-salience structures.
    protect = np.clip((protect - 0.10) / 0.90, 0.0, 1.0) ** 1.15
    protect = gaussian_filter(protect, 1.2, mode="nearest")
    protect = np.clip(protect * float(gain), 0.0, 1.0)
    return protect.astype(np.float32)


def process_image(
    rgb: np.ndarray,
    params: ProcessParams | None = None,
    analysis: bool = True,
) -> ProcessResult:
    params = params or ProcessParams()
    t_start = time.perf_counter()
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    lab, lum = _to_lab_l(rgb)
    h, w = lum.shape

    # Global peak set: used for the baseline, spectrum annotation and for
    # reporting. Local windows are estimated separately below.
    t0 = time.perf_counter()
    global_peaks = detect_periodic_peaks(
        lum,
        min_freq=params.min_freq,
        max_freq=params.max_freq,
        max_peaks=params.max_peaks,
        prominence=params.prominence,
    )
    t_peaks = time.perf_counter() - t0

    method = params.method if params.method in {"baseline", "local", "full"} else "full"
    local_stats = {"tiles": 0, "tiles_with_peaks": 0, "mean_local_peaks": 0.0}

    t_filter = time.perf_counter()
    if method == "baseline" or not global_peaks:
        if global_peaks:
            notch_peaks = expand_harmonics(global_peaks, orders=params.baseline_harmonics)
            filtered, _ = notch_filter(
                lum, notch_peaks, sigma_px=params.notch_sigma, pad_frac=params.pad_frac
            )
        else:
            filtered = lum.copy()
        texture = lum - filtered
        confidence = np.ones((h, w), dtype=np.float32)
        protection = np.zeros((h, w), dtype=np.float32)
        detail = lum - _fast_blur(lum, params.local_base_sigma)
        filtered_detail = detail - texture
    else:
        filtered, confidence, detail, filtered_detail, local_stats = local_notch_filter(
            lum, params
        )
        texture = lum - filtered
        if method == "full":
            band_sal = localized_band_salience(
                lum, global_peaks, sigma_px=params.notch_sigma
            )
            protection = detail_protection(
                detail,
                filtered_detail,
                texture,
                confidence,
                band_salience=band_sal,
                gain=params.protection_gain,
            )
        else:
            protection = np.zeros((h, w), dtype=np.float32)
    t_filter = time.perf_counter() - t_filter

    strength = float(np.clip(params.strength, 0.0, 1.0))
    # A light compensation keeps background suppression close to the local
    # path while protection still removes gain on compact targets.
    p_mean = float(protection.mean()) if protection.size else 0.0
    compensation = 1.0 / max(1.0 - 0.90 * p_mean, 0.50)
    gain_map = strength * confidence * (1.0 - protection) * compensation
    gain_map = np.clip(gain_map, 0.0, 1.0).astype(np.float32)
    out_lum_raw = lum - gain_map * texture
    clip_frac = float(np.mean((out_lum_raw < 0.0) | (out_lum_raw > 1.0)))
    max_overshoot = float(np.max(np.abs(out_lum_raw - np.clip(out_lum_raw, 0.0, 1.0)))) if out_lum_raw.size else 0.0
    out_lum = np.clip(out_lum_raw, 0.0, 1.0)
    rgb_out = _from_lab_l(lab, out_lum)

    wavelet_levels: list[np.ndarray] = []
    if analysis:
        _, details = haar_dwt2(lum, levels=4)
        for lh, hl, hh in details:
            wavelet_levels.append(np.abs(lh) + np.abs(hl) + np.abs(hh))

    residual_texture = texture * (1.0 - gain_map)
    tex_in = float(np.sqrt(np.mean(texture**2)) + 1e-9)
    tex_out = float(np.sqrt(np.mean(residual_texture**2)) + 1e-9)
    suppression_db = 20.0 * np.log10(max(tex_in / tex_out, 1e-6))

    before_band = band_energy(lum, global_peaks, params.notch_sigma, min(h, w))
    after_band = band_energy(out_lum, global_peaks, params.notch_sigma, min(h, w))
    band_ratio = after_band / max(before_band, 1e-12) if before_band > 0 else 1.0

    stats = {
        "method": method,
        "size": [int(w), int(h)],
        "peak_count": len(global_peaks),
        "strength": strength,
        "mean_confidence": float(confidence.mean()),
        "mean_protection": float(protection.mean()),
        "mean_gain": float(gain_map.mean()),
        "clipping_pct": 100.0 * clip_frac,
        "max_abs_overshoot": max_overshoot,
        "band_energy_reduction_db": float(-10.0 * np.log10(max(band_ratio, 1e-12))),
        "estimated_texture_suppression_db": float(suppression_db),
        "texture_rms": tex_in,
        "residual_texture_rms": tex_out,
        "local_tiles": local_stats["tiles"],
        "tiles_with_peaks": local_stats["tiles_with_peaks"],
        "mean_local_peaks": local_stats["mean_local_peaks"],
        "timing_ms": {
            "peaks": 1000.0 * t_peaks,
            "filter": 1000.0 * t_filter,
            "total": 1000.0 * (time.perf_counter() - t_start),
        },
        "peak_list": [
            {k: round(float(v), 5) for k, v in p.items() if k != "harmonic"}
            for p in global_peaks
        ],
    }

    spec_before = spectrum_magnitude(lum)
    spec_after = spectrum_magnitude(out_lum) if analysis else spec_before

    return ProcessResult(
        rgb=rgb_out,
        original=rgb,
        texture=texture,
        confidence=confidence,
        protection=protection,
        gain=gain_map,
        spectrum_before=spec_before,
        spectrum_after=spec_after,
        wavelet_levels=wavelet_levels,
        peaks=global_peaks,
        stats=stats,
    )

