"""End-to-end fabric texture suppression pipeline.

Output model:

    I_out = I_in - s * C * (1 - P) * T

where
    s : user processing strength
    C : local background-texture confidence (0..1)
    P : local defect / detail-protection weight (0..1)
    T : estimated background texture component (periodic + non-periodic)

Five operating points are exposed for ablation:
    baseline  : global spectral notch filter, C = 1, P = 0
    local     : global-guided local broadband spectral notch + adaptive
                structure-texture (Rolling Guided Filter) residual suppression,
                local C, P = 0
    full      : local + compact anomaly & same-frequency detail protection P
    direction : full + directional yarn-coherent compensation inside protected regions
    repeat    : direction + adjacent-period response constraint on the compensation

Real fabric texture spans a continuum from strongly periodic weaves to curved,
broadband, irregular, or completely non-periodic textures (e.g. linen, slub,
fleece, brushed cotton). Combining global-guided local broadband spectral
suppression with a residual Rolling Guided structure-texture stage ensures
consistent background suppression across both strongly periodic and
non-periodic fabrics while keeping pills, fuzz, stains, holes, and loose
fibres visually prominent.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .haar import haar_dwt2
from .imageio import to_u8
from .spectrum import (
    band_energy,
    broadband_notch_filter,
    detect_periodic_peaks,
    hann2d,
    notch_filter,
    spectrum_magnitude,
)


@dataclass
class ProcessParams:
    method: str = "full"  # baseline | local | full | direction | repeat
    strength: float = 0.9
    max_peaks: int = 10
    notch_sigma: float = 3.6
    min_freq: float = 0.02
    max_freq: float = 0.45
    prominence: float = 2.2
    win_size: int = 192
    win_overlap: float = 0.5
    local_base_sigma: float = 10.0
    protection_gain: float = 1.0
    baseline_harmonics: int = 2
    pad_frac: float = 0.12
    nonperiodic_suppression: bool = True
    directional_beta: float = 0.85  # direction/repeat compensation weight in protected regions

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


def _blur2d(x: np.ndarray, sigma: float) -> np.ndarray:
    s = float(sigma)
    if s <= 1e-4:
        return x.astype(np.float32, copy=True)
    return cv2.GaussianBlur(
        x.astype(np.float32, copy=False),
        (0, 0),
        sigmaX=s,
        sigmaY=s,
        borderType=cv2.BORDER_REPLICATE,
    )


def _fast_blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Downsample–blur–upsample for large Gaussian radii (smooth surrounds)."""
    sigma = float(sigma)
    if sigma < 4.0:
        return _blur2d(x, sigma)
    h, w = x.shape
    factor = max(1, int(sigma / 4.0))
    if factor <= 1:
        return _blur2d(x, sigma)
    sw, sh = max(8, w // factor), max(8, h // factor)
    small = cv2.resize(x.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    small = _blur2d(small, max(0.6, sigma / factor))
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


def _peak_confidence(peaks: list[dict], lo: float = 1.2, hi: float = 3.5) -> float:
    if not peaks:
        return 0.0
    ratio = max(float(p.get("ratio", 1.0)) for p in peaks)
    c = (np.log(max(ratio, 1.0)) - np.log(lo)) / (np.log(hi) - np.log(lo))
    return float(np.clip(c, 0.0, 1.0))


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Fast O(N) edge-preserving Guided Filter using box filters."""
    k = (2 * radius + 1, 2 * radius + 1)
    g = guide.astype(np.float32, copy=False)
    p = src.astype(np.float32, copy=False)
    mean_I = cv2.boxFilter(g, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    corr_I = cv2.boxFilter(g * g, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    corr_Ip = cv2.boxFilter(g * p, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    var_I = np.maximum(corr_I - mean_I * mean_I, 0.0)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    return (mean_a * g + mean_b).astype(np.float32)


def rolling_guided_structure(
    img: np.ndarray,
    sigma_s: float = 4.5,
    eps: float = 0.004,
    n_iter: int = 4,
) -> np.ndarray:
    """Rolling Guidance Filter via iterative Guided Filter.

    Removes zero-mean repetitive texture (periodic or non-periodic) up to
    spatial scale ``sigma_s`` while recovering sharp boundaries of larger
    structures such as pills, fuzz clusters, stains, and holes.
    """
    src = img.astype(np.float32, copy=False)
    guide = _blur2d(src, sigma_s)
    radius = max(2, int(round(sigma_s * 1.35)))
    for _ in range(max(1, int(n_iter))):
        guide = guided_filter(guide, src, radius=radius, eps=eps)
    return guide


def local_notch_filter(
    gray: np.ndarray,
    params: ProcessParams,
    global_peaks: list[dict] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Global-guided overlapping-window adaptive broadband notch filtering.

    Returns:
        filtered luminance, periodic confidence map, high-pass detail,
        filtered detail, tile statistics.
    """
    h, w = gray.shape
    gp = global_peaks or []
    if gp:
        max_period = max(float(p.get("period", 16.0)) for p in gp)
        base_sigma = max(float(params.local_base_sigma), float(np.clip(0.65 * max_period, 12.0, 32.0)))
    else:
        base_sigma = max(float(params.local_base_sigma), 16.0)

    base = _fast_blur(gray, base_sigma)
    detail = gray - base

    win = int(min(params.win_size, h, w))
    win -= win % 2
    if win < 48:
        conf = np.full((h, w), _peak_confidence(gp), dtype=np.float32)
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
    local_prom = max(1.75, float(params.prominence) * 0.80)
    gp_conf = _peak_confidence(gp)

    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            tile = detail[y0 : y0 + win, x0 : x0 + win]
            lp = detect_periodic_peaks(
                tile,
                min_freq=params.min_freq,
                max_freq=params.max_freq,
                max_peaks=min(int(params.max_peaks), 8),
                prominence=local_prom,
                min_distance=4,
            )
            # Merge global peaks not already covered locally so coarse weaves
            # spanning few cycles per tile are never missed.
            merged = list(lp)
            for g in gp[:8]:
                if not any(
                    abs(float(g["fy"]) - float(q["fy"])) < 2.5 / win
                    and abs(float(g["fx"]) - float(q["fx"])) < 2.5 / win
                    for q in merged
                ):
                    merged.append(g)

            filtered_tile, _ = broadband_notch_filter(
                tile,
                expand_harmonics(merged, orders=2),
                sigma_px=params.notch_sigma,
                pad_frac=params.pad_frac,
                min_freq=params.min_freq,
                max_freq=params.max_freq,
                excess_thresh=2.0,
            )
            peak_counts.append(len(lp))
            acc[y0 : y0 + win, x0 : x0 + win] += filtered_tile * wa
            wsum[y0 : y0 + win, x0 : x0 + win] += wa
            conf_grid[iy, ix] = max(_peak_confidence(lp), 0.85 * gp_conf)

    filtered_detail = acc / np.maximum(wsum, 1e-6)
    confidence = cv2.resize(conf_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    confidence = _blur2d(np.clip(confidence, 0.0, 1.0), max(2.0, win / 12.0))
    confidence = np.clip(confidence, 0.0, 1.0).astype(np.float32)
    filtered = (base + filtered_detail).astype(np.float32)
    stats = {
        "tiles": int(len(peak_counts)),
        "tiles_with_peaks": int(sum(1 for c in peak_counts if c > 0)),
        "mean_local_peaks": float(np.mean(peak_counts)) if peak_counts else 0.0,
    }
    return filtered, confidence, detail, filtered_detail, stats


def _filter_compact_components(mask_map: np.ndarray, max_span_frac: float = 0.34, max_aspect: float = 3.2) -> np.ndarray:
    """Keep only spatially compact activated regions, rejecting elongated weave bands."""
    h, w = mask_map.shape
    bw = (mask_map > 0.18).astype(np.uint8)
    if not np.any(bw):
        return np.zeros_like(mask_map, dtype=np.float32)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep = np.zeros((h, w), dtype=np.float32)
    min_side = float(min(h, w))
    max_span = max_span_frac * min_side
    for idx in range(1, n_labels):
        cw = float(stats[idx, cv2.CC_STAT_WIDTH])
        ch = float(stats[idx, cv2.CC_STAT_HEIGHT])
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if area < 12.0:
            continue
        if max(cw, ch) > max_span:
            continue
        aspect = max(cw, ch) / max(min(cw, ch), 1.0)
        if aspect > max_aspect:
            continue
        keep[labels == idx] = 1.0
    if not np.any(keep):
        return np.zeros_like(mask_map, dtype=np.float32)
    keep = _blur2d(keep, 2.0)
    return (mask_map * np.clip(keep * 1.4, 0.0, 1.0)).astype(np.float32)


def localized_band_salience(
    gray: np.ndarray,
    peaks: list[dict],
    sigma_px: float = 3.6,
    max_bands: int = 4,
    pad_frac: float = 0.12,
) -> np.ndarray:
    """Salience of compact narrow-band structures around strong detected peaks.

    A localized patch at the weave frequency produces a compact bump in the
    analytic amplitude of that band, whereas an extended or warped weave
    produces either a uniform field or an elongated stripe. Connected-component
    compactness filtering ensures warped weave bands are not mistaken for
    localized same-frequency targets.
    """
    h, w = gray.shape
    out = np.zeros((h, w), dtype=np.float32)
    if not peaks:
        return out
    strong = [p for p in peaks if float(p.get("ratio", 0.0)) >= 3.0]
    if not strong:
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
    ordered = sorted(strong, key=lambda p: float(p.get("magnitude", 0.0)), reverse=True)[:max_bands]

    for p in ordered:
        py, px = float(p["fy"]), float(p["fx"])
        d2 = (fy - py) ** 2 + (fx - px) ** 2
        band = np.exp(-d2 * inv)
        analytic = np.fft.ifft2(spec * band)[ph : ph + h, pw : pw + w]
        amplitude = np.abs(analytic).astype(np.float32)
        med = float(np.median(amplitude))
        mad = float(np.median(np.abs(amplitude - med))) * 1.4826 + 1e-6
        z_global = (amplitude - med) / mad

        for radius in (max(10.0, min(h, w) / 14.0), max(18.0, min(h, w) / 7.0)):
            surround = _fast_blur(amplitude, radius)
            ratio = amplitude / (surround + 1e-6)
            s = (
                np.clip((ratio - 1.18) / 0.34, 0.0, 1.0)
                * np.clip((z_global - 1.8) / 1.8, 0.0, 1.0)
            )
            if float((s > 0.25).mean()) > 0.14:
                continue
            s = _filter_compact_components(s)
            out = np.maximum(out, np.clip(s * 1.20, 0.0, 1.0))

    out = _blur2d(out, 1.5)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def detail_protection(
    lum_spec: np.ndarray,
    nonperiodic_texture: np.ndarray,
    band_salience: np.ndarray | None = None,
    gain: float = 1.0,
) -> np.ndarray:
    """MAD-calibrated anomaly protection for defects, fibres, and compact patches.

    Large and medium structural defects (pills, fuzz clusters, stains, holes)
    are already preserved by the Rolling Guided structure layer. This protection
    mask specifically guards:
    * compact same-frequency patches (via ``band_salience``);
    * thin high-contrast loose fibres / wisps (MAD outliers in fine high-pass);
    * compact high-energy spikes that the non-periodic texture stage may pick up.

    Using robust median/MAD thresholding ensures clean uniform fabrics have
    near-zero protection (avoiding patchy un-suppressed islands) while genuine
    local anomalies receive strong protection.
    """
    h, w = lum_spec.shape
    p_band = (
        band_salience.astype(np.float32)
        if band_salience is not None
        else np.zeros((h, w), dtype=np.float32)
    )

    # 1) Thin high-contrast loose fibres / wisps / sharp micro-defects
    fine_hp = np.abs(lum_spec - _blur2d(lum_spec, 2.0))
    med_f = float(np.median(fine_hp))
    mad_f = float(np.median(np.abs(fine_hp - med_f))) * 1.4826 + 1e-6
    z_fine = (fine_hp - med_f) / mad_f
    p_fine = np.clip((z_fine - 3.2) / 2.8, 0.0, 1.0)
    p_fine = _blur2d(p_fine, 1.0)

    # 2) Compact high-energy outliers in the non-periodic texture estimate
    if np.any(nonperiodic_texture):
        tn_e = _blur2d(np.abs(nonperiodic_texture), 1.2)
        med_t = float(np.median(tn_e))
        mad_t = float(np.median(np.abs(tn_e - med_t))) * 1.4826 + 1e-6
        z_tn = (tn_e - med_t) / mad_t
        p_tn = np.clip((z_tn - 3.4) / 3.0, 0.0, 1.0)
    else:
        p_tn = np.zeros((h, w), dtype=np.float32)

    protect = np.maximum.reduce([p_band, 0.85 * p_fine, 0.75 * p_tn])
    protect = _blur2d(protect, 1.0)
    protect = np.clip(protect * float(gain), 0.0, 1.0)
    return protect.astype(np.float32)


def _residual_nonperiodic_suppression(
    lum_spec: np.ndarray,
    global_peaks: list[dict],
) -> tuple[np.ndarray, float, float]:
    """Suppress residual broadband / non-periodic background texture.

    Measures the 65th percentile of local residual texture RMS so isolated
    defects (<35% area) do not trigger unnecessary smoothing on already-clean
    periodic backgrounds, while non-periodic, warped, irregular, or
    coarse-yarn residual textures are cleanly decomposed via Rolling Guided
    Filtering.
    """
    hp_spec = lum_spec - _fast_blur(lum_spec, 10.0)
    local_rms = np.sqrt(np.maximum(_blur2d(hp_spec**2, 5.0), 0.0))
    bg_rms = float(np.percentile(local_rms, 65.0))

    if bg_rms <= 0.010:
        return np.zeros_like(lum_spec, dtype=np.float32), bg_rms, 0.0

    weight = float(np.clip((bg_rms - 0.010) / 0.012, 0.0, 1.0))
    if global_peaks and bg_rms > 0.045:
        dom_period = float(global_peaks[0].get("period", 20.0))
        sigma_s = float(np.clip(dom_period * 0.24, 4.5, 9.0))
    else:
        sigma_s = float(np.clip(3.6 + 35.0 * max(0.0, bg_rms - 0.018), 3.6, 6.5))

    # Calibrate range variance eps to background texture energy so homogeneous
    # texture averages out while higher-contrast defects retain sharp edges.
    eps = float(np.clip((bg_rms * 1.15) ** 2, 0.0005, 0.008))
    struct = rolling_guided_structure(lum_spec, sigma_s=sigma_s, eps=eps, n_iter=4)
    t_nonper = ((lum_spec - struct) * weight).astype(np.float32)
    return t_nonper, bg_rms, weight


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

    t0 = time.perf_counter()
    global_peaks = detect_periodic_peaks(
        lum,
        min_freq=params.min_freq,
        max_freq=params.max_freq,
        max_peaks=params.max_peaks,
        prominence=params.prominence,
    )
    t_peaks = time.perf_counter() - t0

    requested_method = params.method if params.method in {
        "baseline", "local", "full", "direction", "repeat"
    } else "full"
    method = requested_method if requested_method in {"baseline", "local", "full"} else "full"
    local_stats = {"tiles": 0, "tiles_with_peaks": 0, "mean_local_peaks": 0.0}
    bg_rms = 0.0
    nonperiodic_weight = 0.0

    t_filter = time.perf_counter()
    if method == "baseline":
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
    else:
        # Stage 1: Global-guided local adaptive broadband spectral notch
        lum_spec, conf_periodic, _, _, local_stats = local_notch_filter(
            lum, params, global_peaks=global_peaks
        )
        t_spec = lum - lum_spec

        # Stage 2: Residual / non-periodic background texture suppression
        if params.nonperiodic_suppression:
            t_nonper, bg_rms, nonperiodic_weight = _residual_nonperiodic_suppression(
                lum_spec, global_peaks
            )
        else:
            t_nonper = np.zeros_like(lum, dtype=np.float32)

        texture = (t_spec + t_nonper).astype(np.float32)

        # Unified confidence: high wherever periodic OR stationary non-periodic
        # background texture is present.
        c_tex = float(np.clip(bg_rms / 0.018, 0.0, 1.0)) if params.nonperiodic_suppression else 0.0
        confidence = np.maximum(conf_periodic, c_tex).astype(np.float32)
        confidence = np.clip(confidence, 0.0, 1.0)

        if method == "full":
            band_sal = (
                localized_band_salience(lum, global_peaks, sigma_px=params.notch_sigma)
                if global_peaks
                else None
            )
            protection = detail_protection(
                lum_spec,
                t_nonper,
                band_salience=band_sal,
                gain=params.protection_gain,
            )
        else:
            protection = np.zeros((h, w), dtype=np.float32)
    t_filter = time.perf_counter() - t_filter

    strength = float(np.clip(params.strength, 0.0, 1.0))
    gain_map = np.clip(strength * confidence * (1.0 - protection), 0.0, 1.0).astype(np.float32)
    out_lum_raw = lum - gain_map * texture
    clip_frac = float(np.mean((out_lum_raw < 0.0) | (out_lum_raw > 1.0)))
    max_overshoot = (
        float(np.max(np.abs(out_lum_raw - np.clip(out_lum_raw, 0.0, 1.0))))
        if out_lum_raw.size
        else 0.0
    )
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
        "residual_bg_rms": float(bg_rms),
        "nonperiodic_weight": float(nonperiodic_weight),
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

    result = ProcessResult(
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
    if requested_method in {"direction", "repeat"}:
        from .directional import apply_directional

        result = apply_directional(
            rgb,
            result,
            requested_method,
            beta=params.directional_beta,
            notch_sigma=params.notch_sigma,
        )
    return result
