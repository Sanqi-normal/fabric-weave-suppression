"""Quantitative evaluation for synthetic and real comparisons."""

from __future__ import annotations

import cv2
import numpy as np

try:
    from skimage.metrics import structural_similarity as _skimage_ssim
except ImportError:
    _skimage_ssim = None


def _ssim_fallback(a: np.ndarray, b: np.ndarray, data_range: float = 1.0, win_size: int = 7) -> float:
    """Pure OpenCV/NumPy SSIM fallback when scikit-image is not installed."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    k = (win_size, win_size)
    a32 = a.astype(np.float32)
    b32 = b.astype(np.float32)
    mu1 = cv2.boxFilter(a32, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.boxFilter(b32, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2
    s1_sq = cv2.boxFilter(a32 * a32, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - mu1_sq
    s2_sq = cv2.boxFilter(b32 * b32, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - mu2_sq
    s12 = cv2.boxFilter(a32 * b32, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - mu12
    num = (2.0 * mu12 + c1) * (2.0 * s12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _ssim(a: np.ndarray, b: np.ndarray, data_range: float = 1.0, win_size: int = 7) -> float:
    if _skimage_ssim is not None:
        return float(_skimage_ssim(a, b, data_range=data_range, win_size=win_size))
    return _ssim_fallback(a, b, data_range=data_range, win_size=win_size)


def luminance(rgb: np.ndarray) -> np.ndarray:
    u8 = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
    return lab[..., 0].astype(np.float32) / 255.0


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)) + 1e-12)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.sum(a**2) * np.sum(b**2)) + 1e-12)
    return float(np.sum(a * b) / denom)


def synthetic_metrics(case, original_rgb: np.ndarray, result_rgb: np.ndarray) -> dict:
    """Background suppression and target fidelity against known ground truth."""
    src = luminance(original_rgb)
    dst = luminance(result_rgb)
    clean = case.clean
    bg = case.background_mask
    tm = case.target_mask

    bg_in = _rmse(src[bg], clean[bg])
    bg_out = _rmse(dst[bg], clean[bg])
    suppression_db = 20.0 * np.log10(max(bg_in / max(bg_out, 1e-12), 1e-6))
    suppression = 1.0 - bg_out / max(bg_in, 1e-12)

    t_ref = case.target[tm].astype(np.float64)
    t_out = (dst[tm] - case.base[tm]).astype(np.float64)
    denom = float(np.dot(t_ref, t_ref) + 1e-12)
    target_amp = float(np.dot(t_out, t_ref) / denom)
    target_corr = _corr(t_out, t_ref)
    target_rmse = _rmse(t_out, t_ref)

    patch_amp = float("nan")
    patch_corr = float("nan")
    pm = case.patch_mask
    if np.any(pm):
        pr = case.target[pm].astype(np.float64)
        po = (dst[pm] - case.base[pm]).astype(np.float64)
        patch_amp = float(np.dot(po, pr) / (np.dot(pr, pr) + 1e-12))
        patch_corr = _corr(po, pr)

    rmse_in = _rmse(src, clean)
    rmse_out = _rmse(dst, clean)
    psnr_in = _psnr(src, clean)
    psnr_out = _psnr(dst, clean)
    side = min(src.shape)
    win = min(7, side if side % 2 == 1 else side - 1)
    ssim_in = _ssim(src, clean, data_range=1.0, win_size=win)
    ssim_out = _ssim(dst, clean, data_range=1.0, win_size=win)

    return {
        "bg_rmse_in": bg_in,
        "bg_rmse_out": bg_out,
        "bg_suppression": float(np.clip(suppression, -1.0, 1.0)),
        "bg_suppression_db": float(suppression_db),
        "target_amp": target_amp,
        "target_corr": target_corr,
        "patch_amp": patch_amp,
        "patch_corr": patch_corr,
        "target_rmse": target_rmse,
        "rmse_in": rmse_in,
        "rmse_out": rmse_out,
        "psnr_in": psnr_in,
        "psnr_out": psnr_out,
        "ssim_in": ssim_in,
        "ssim_out": ssim_out,
    }


def real_image_metrics(
    original_rgb: np.ndarray,
    result_rgb: np.ndarray,
    stats: dict,
) -> dict:
    """No ground truth: report texture-band reduction and structure retention."""
    src = luminance(original_rgb)
    dst = luminance(result_rgb)
    gx0 = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=3)
    gy0 = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=3)
    gx1 = cv2.Sobel(dst, cv2.CV_32F, 1, 0, ksize=3)
    gy1 = cv2.Sobel(dst, cv2.CV_32F, 0, 1, ksize=3)
    g0 = np.hypot(gx0, gy0).ravel()
    g1 = np.hypot(gx1, gy1).ravel()
    return {
        "gradient_corr": _corr(g0, g1),
        "std_in": float(src.std()),
        "std_out": float(dst.std()),
        "mean_abs_change": float(np.mean(np.abs(dst - src))),
        "band_reduction_db": float(stats.get("band_energy_reduction_db", 0.0)),
        "estimated_texture_suppression_db": float(stats.get("estimated_texture_suppression_db", 0.0)),
        "clipping_pct": float(stats.get("clipping_pct", 0.0)),
        "runtime_ms": float(stats.get("timing_ms", {}).get("total", 0.0)),
        "peak_count": int(stats.get("peak_count", 0)),
    }
