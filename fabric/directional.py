"""Directional yarn-coherent compensation on top of the protected pipeline."""
import time

import numpy as np, cv2
from fabric.processing import ProcessResult, process_image,ProcessParams,_to_lab_l,_from_lab_l
from fabric.spectrum import band_energy, spectrum_magnitude

def coherent(t,peaks,protection,length=121,repeat=False):
    h,w=t.shape
    component=np.zeros_like(t)
    axes=[]
    for p in peaks:
        angle=p['angle']%180
        if any(abs((angle-a+90)%180-90)<35 for a in axes): continue
        axes.append(angle)
        # Rotate frequency normal onto x; yarn runs along y.
        M=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
        M[:,2]+= [w/4,h/4]
        u=cv2.warpAffine(t,M,(round(1.5*w),round(1.5*h)),borderMode=cv2.BORDER_REFLECT)
        weight=cv2.warpAffine(1-protection,M,(u.shape[1],u.shape[0]),borderMode=cv2.BORDER_REFLECT)
        smooth=cv2.boxFilter(u*weight,-1,(1,length))/np.maximum(cv2.boxFilter(weight,-1,(1,length)),.25)
        band=smooth-cv2.GaussianBlur(smooth,(61,1),10)
        if repeat:
            # After rotation, the horizontal axis is normal to the yarn.
            d=int(np.clip(round(p["period"]),3,50))
            pad=cv2.copyMakeBorder(band,0,0,d,d,cv2.BORDER_REFLECT)
            neighbor=(pad[:,:-2*d]+pad[:,2*d:])*.5
            # Same signed contrast supports correction. Stabilize near zero.
            gate=np.clip((band*neighbor+2.5e-5)/(band*band+2.5e-5),0,1)
            band=band*gate
        component+=cv2.warpAffine(band,cv2.invertAffineTransform(M),(w,h))
        if len(axes)==2: break
    return component

def render(x,r,pred,beta,strength):
    lab,l=_to_lab_l(x)
    # Keep suppressing the predictable component even inside protected regions.
    estimate=(1-r.protection)*r.texture+beta*r.protection*pred
    return _from_lab_l(lab,l-strength*r.confidence*estimate)

def enhance(x,beta=0.85,strength=.9,repeat=True):
    r=process_image(x,ProcessParams(method='full',strength=strength),analysis=False)
    return render(x,r,coherent(r.texture,r.peaks,r.protection,repeat=repeat),beta,strength)

def apply_directional(x, result, method="repeat", beta=0.85, notch_sigma=3.6):
    """Return a ProcessResult for the ``direction`` / ``repeat`` methods.

    Starts from the protected ``full`` result, estimates the yarn-coherent
    component inside protected regions, and rebuilds the output together with
    consistent spectra, statistics and timing information.
    """
    t0 = time.perf_counter()
    strength = float(result.stats.get("strength", 0.9))
    beta = float(np.clip(beta, 0.0, 1.0))
    repeat = method == "repeat"
    pred = coherent(result.texture, result.peaks, result.protection, repeat=repeat)
    lab, lum_in = _to_lab_l(x)
    estimate = (
        (1.0 - result.protection) * result.texture + beta * result.protection * pred
    ).astype(np.float32)
    raw = lum_in - strength * result.confidence * estimate
    out_lum = np.clip(raw, 0.0, 1.0)
    rgb_out = _from_lab_l(lab, out_lum)

    side = min(lum_in.shape)
    before_band = band_energy(lum_in, result.peaks, notch_sigma, side)
    after_band = band_energy(out_lum, result.peaks, notch_sigma, side)
    reduction_db = (
        float(-10.0 * np.log10(max(after_band / max(before_band, 1e-12), 1e-12)))
        if before_band > 0
        else 0.0
    )
    effective_gain = np.clip(strength * result.confidence, 0.0, 1.0).astype(np.float32)
    residual = estimate * (1.0 - effective_gain)
    tex_in = float(np.sqrt(np.mean(estimate ** 2)) + 1e-9)
    tex_out = float(np.sqrt(np.mean(residual ** 2)) + 1e-9)

    stats = dict(result.stats)
    stats.update(
        {
            "method": method,
            "strength": strength,
            "directional_beta": beta,
            "mean_confidence": float(result.confidence.mean()),
            "mean_protection": float(result.protection.mean()),
            "mean_gain": float(effective_gain.mean()),
            "clipping_pct": float(100.0 * np.mean((raw < 0.0) | (raw > 1.0))),
            "max_abs_overshoot": float(np.max(np.abs(raw - out_lum))) if raw.size else 0.0,
            "band_energy_reduction_db": reduction_db,
            "estimated_texture_suppression_db": float(20.0 * np.log10(max(tex_in / tex_out, 1e-6))),
            "texture_rms": tex_in,
            "residual_texture_rms": tex_out,
        }
    )
    elapsed = 1000.0 * (time.perf_counter() - t0)
    timing = dict(stats.get("timing_ms", {}))
    timing["directional"] = elapsed
    timing["total"] = float(timing.get("total", 0.0)) + elapsed
    stats["timing_ms"] = timing

    return ProcessResult(
        rgb=rgb_out,
        original=result.original,
        texture=estimate,
        confidence=result.confidence,
        protection=result.protection,
        gain=effective_gain,
        spectrum_before=result.spectrum_before,
        spectrum_after=spectrum_magnitude(out_lum),
        wavelet_levels=result.wavelet_levels,
        peaks=result.peaks,
        stats=stats,
    )
