"""Local web demo for fabric texture suppression and detail protection.

Run:
    python app.py
Then open http://127.0.0.1:5000
"""

from __future__ import annotations

import io
import json
import math
import re
import time
import uuid
import zipfile
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from threading import Lock

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

from fabric.imageio import crop_rgb, load_rgb, resize_max, save_rgb, to_u8
from fabric.processing import ProcessParams, process_image
from fabric.viz import (
    encode_jpeg,
    encode_png,
    map_image,
    texture_image,
    wavelet_grid,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SAMPLES = DATA / "samples"
SYNTHETIC = DATA / "synthetic"
UPLOADS = DATA / "uploads"
EXPORTS = DATA / "exports"
RESULTS = ROOT / "results"

for folder in (UPLOADS, EXPORTS):
    folder.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 24 * 1024 * 1024
app.config["JSON_AS_ASCII"] = False

RESULT_CACHE: "OrderedDict[str, dict]" = OrderedDict()
CACHE_LOCK = Lock()
MAX_CACHE = 24
IMAGE_CACHE: "OrderedDict[str, tuple[float, np.ndarray]]" = OrderedDict()
IMAGE_LOCK = Lock()
MAX_IMAGE_CACHE = 8

ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

GROUP_LABELS = {
    "Clean Cotton Blend": "棉混纺 · Clean",
    "Clean Wool Fabric": "羊毛 · Clean",
    "Noise Cotton Blend": "棉混纺 · Noise",
    "Noise Wool Fabric": "羊毛 · Noise",
}


# ---------------------------------------------------------------------------
# data access
# ---------------------------------------------------------------------------
def load_presets() -> list[dict]:
    items: list[dict] = []
    sample_index = SAMPLES / "index.json"
    if sample_index.exists():
        meta = json.loads(sample_index.read_text(encoding="utf-8"))
        for s in meta.get("samples", []):
            item = dict(s)
            item["kind"] = "real"
            item["url"] = f"/samples/{s['file']}"
            item["thumb"] = item["url"]
            item["group_label"] = GROUP_LABELS.get(s.get("group", ""), s.get("group", "公开样本"))
            items.append(item)
    synth_index = SYNTHETIC / "index.json"
    if synth_index.exists():
        meta = json.loads(synth_index.read_text(encoding="utf-8"))
        for s in meta.get("cases", []):
            item = {
                "id": s["id"],
                "file": s["file"],
                "title": f"合成诊断 · {s['id'].split('_')[-1]}",
                "group": "Synthetic",
                "group_label": "合成诊断",
                "grade": None,
                "note": s.get("note", "已知背景与目标的合成案例。"),
                "kind": "synthetic",
                "url": f"/synthetic/{s['file']}",
                "thumb": f"/synthetic/{s['file']}",
                "width": 384,
                "height": 384,
                "clean_url": f"/synthetic/{s.get('clean', '')}",
                "meta": s.get("meta", {}),
            }
            items.append(item)
    return items


PRESETS = load_presets()
PRESET_MAP = {p["id"]: p for p in PRESETS}
DISCLAIMER = (
    "本工具输出为辅助观察结果，不构成毛球检测或起球等级判定。"
    "合成案例仅用于方法评价；公开样本为少量子集，不代表新布样泛化能力。"
)

METHOD_LABELS = {
    "baseline": "全局陷波基线",
    "local": "局部自适应",
    "full": "局部 + 多尺度细节保护",
    "direction": "方向补偿",
    "repeat": "相邻重复性约束",
}


def _preset_path(preset_id: str) -> Path | None:
    p = PRESET_MAP.get(preset_id)
    if not p:
        return None
    base = SAMPLES if p["kind"] == "real" else SYNTHETIC
    path = (base / p["file"]).resolve()
    if base.resolve() not in path.parents:
        return None
    return path


def _upload_path(upload_id: str) -> Path | None:
    if not re.fullmatch(r"[a-f0-9]{12,32}", upload_id or ""):
        return None
    for ext in ALLOWED_EXT:
        path = (UPLOADS / f"{upload_id}{ext}").resolve()
        if path.exists() and UPLOADS.resolve() in path.parents:
            return path
    return None


def resolve_source(source: str) -> tuple[Path, dict]:
    """source is 'preset:<id>' or 'upload:<id>'."""
    if not source or ":" not in source:
        raise ValueError("无效的图像来源")
    kind, ident = source.split(":", 1)
    if kind == "preset":
        path = _preset_path(ident)
        if path and path.exists():
            return path, {"kind": "preset", "id": ident}
    elif kind == "upload":
        path = _upload_path(ident)
        if path:
            return path, {"kind": "upload", "id": ident}
    raise FileNotFoundError("图像不存在或已过期，请重新上传")


def load_cached_image(path: Path) -> np.ndarray:
    key = str(path)
    mtime = path.stat().st_mtime
    with IMAGE_LOCK:
        hit = IMAGE_CACHE.get(key)
        if hit and hit[0] == mtime:
            IMAGE_CACHE.move_to_end(key)
            return hit[1].copy()
    rgb = load_rgb(path)
    with IMAGE_LOCK:
        IMAGE_CACHE[key] = (mtime, rgb)
        IMAGE_CACHE.move_to_end(key)
        while len(IMAGE_CACHE) > MAX_IMAGE_CACHE:
            IMAGE_CACHE.popitem(last=False)
    return rgb.copy()


def parse_crop(raw, width: int, height: int) -> tuple[int, int, int, int] | None:
    if not raw:
        return None
    try:
        x = int(round(float(raw.get("x", 0))))
        y = int(round(float(raw.get("y", 0))))
        w = int(round(float(raw.get("w", width))))
        h = int(round(float(raw.get("h", height))))
    except (TypeError, ValueError):
        return None
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(8, min(w, width - x))
    h = max(8, min(h, height - y))
    return x, y, w, h


def _json_safe(value):
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 6)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    return value


# ---------------------------------------------------------------------------
# processing response
# ---------------------------------------------------------------------------
def run_pipeline(
    source: str,
    crop: tuple[int, int, int, int] | None,
    params: ProcessParams,
    max_side: int = 1400,
) -> dict:
    path, source_meta = resolve_source(source)
    full = load_cached_image(path)
    src_h, src_w = full.shape[:2]
    cropped = crop_rgb(full, crop)
    rgb, applied_scale = resize_max(cropped, max_side)
    ph, pw = rgb.shape[:2]

    result = process_image(rgb, params, analysis=True)

    # Shared spectrum scaling so before/after are directly comparable.
    vmin, vmax = np.percentile(result.spectrum_before, [2.0, 99.9])
    if vmax <= vmin:
        vmax = vmin + 1e-6

    from fabric.viz import colorize

    def _spec(spec):
        arr = np.clip((spec - vmin) / max(vmax - vmin, 1e-9), 0, 1)
        from PIL import Image as PILImage, ImageDraw

        im = PILImage.fromarray(colorize(arr, "inferno")).resize(
            (520, 520), PILImage.Resampling.BILINEAR
        )
        draw = ImageDraw.Draw(im)
        for p in result.peaks:
            cx = (float(p["fx"]) + 0.5) * 520
            cy = (float(p["fy"]) + 0.5) * 520
            r = 6
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(150, 255, 210), width=2)
        draw.line((260 - 6, 260, 260 + 6, 260), fill=(255, 255, 255), width=1)
        draw.line((260, 260 - 6, 260, 260 + 6), fill=(255, 255, 255), width=1)
        return np.asarray(im)

    spectra = {
        "before": encode_jpeg(_spec(result.spectrum_before), 90),
        "after": encode_jpeg(_spec(result.spectrum_after), 90),
    }

    texture_png = encode_png(texture_image(result.texture, stretch=3.0))
    confidence_png = encode_png(map_image(result.confidence, "viridis", size=480))
    protection_png = encode_png(map_image(result.protection, "inferno", size=480))
    gain_png = encode_png(map_image(result.gain, "magma", size=480))
    wave_png = encode_jpeg(wavelet_grid(result.wavelet_levels, tile=240), 90)

    stats = _json_safe(result.stats)
    stats["method_label"] = METHOD_LABELS.get(params.method, params.method)
    stats["image_size"] = [int(pw), int(ph)]
    stats["source_size"] = [int(src_w), int(src_h)]
    stats["crop"] = list(crop) if crop else None
    stats["applied_scale"] = round(applied_scale, 5)
    stats["peaks"] = [
        {
            "period": round(float(p["period"]), 2),
            "angle": round(float(p["angle"]), 1),
            "ratio": round(float(p["ratio"]), 2),
            "magnitude": round(float(p["magnitude"]), 1),
        }
        for p in result.peaks
    ]

    warnings: list[str] = []
    if result.stats["peak_count"] == 0:
        warnings.append("未检测到明确的周期峰：基线会保持原图；可框选织纹更明显的区域。")
    if result.stats["clipping_pct"] > 0.5:
        warnings.append(
            f"有 {result.stats['clipping_pct']:.2f}% 像素越界并被截断，建议降低处理强度。"
        )
    if params.method != "baseline" and result.stats["mean_confidence"] < 0.15:
        warnings.append("局部周期性较弱，方法自动趋于保守，输出接近原图。")
    if len(result.peaks) >= 8:
        warnings.append("检测到多个周期峰，纤维/纱线细节可能同时被削弱，请对照原图检查。")
    if params.method in {"full", "direction", "repeat"} and result.stats["mean_protection"] < 0.05 and result.stats["peak_count"] > 0:
        warnings.append("保护权重整体偏低，目标与底纹可能高度同频。")

    return {
        "ok": True,
        "source": source_meta,
        "method": params.method,
        "method_label": METHOD_LABELS.get(params.method, params.method),
        "params": params.as_dict(),
        "original": encode_jpeg(to_u8(rgb), 93),
        "result": encode_jpeg(to_u8(result.rgb), 94),
        "texture": texture_png,
        "confidence": confidence_png,
        "protection": protection_png,
        "gain": gain_png,
        "spectrum": spectra,
        "wavelets": wave_png,
        "stats": stats,
        "warnings": warnings,
        "disclaimer": DISCLAIMER,
        "elapsed_ms": round(result.stats["timing_ms"]["total"], 1),
    }


def params_from_payload(payload: dict) -> ProcessParams:
    def num(key, default, lo, hi):
        try:
            v = float(payload.get(key, default))
        except (TypeError, ValueError):
            v = default
        return max(lo, min(hi, v))

    method = str(payload.get("method", "repeat"))
    if method not in METHOD_LABELS:
        method = "repeat"
    return ProcessParams(
        method=method,
        strength=num("strength", 0.9, 0.0, 1.0),
        directional_beta=num("beta", 0.85, 0.0, 1.0),
        max_peaks=int(num("max_peaks", 10, 2, 24)),
        notch_sigma=num("notch_sigma", 3.2, 1.0, 8.0),
        win_size=int(num("win_size", 192, 64, 512)),
        win_overlap=num("win_overlap", 0.5, 0.0, 0.85),
        protection_gain=num("protection_gain", 1.0, 0.0, 2.0),
        prominence=num("prominence", 2.8, 1.2, 8.0),
        min_freq=num("min_freq", 0.02, 0.005, 0.2),
        baseline_harmonics=int(num("baseline_harmonics", 2, 0, 4)),
    )


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/presets")
def api_presets():
    return jsonify(
        {
            "presets": PRESETS,
            "groups": sorted({p["group_label"] for p in PRESETS}),
            "disclaimer": DISCLAIMER,
        }
    )


@app.post("/api/upload")
def api_upload():
    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"ok": False, "error": "请选择图片文件"}), 400
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify({"ok": False, "error": "仅支持 PNG / JPG / WEBP / BMP / TIFF"}), 400
    ident = uuid.uuid4().hex[:24]
    try:
        with Image.open(file.stream) as im:
            im = im.convert("RGB")
            if max(im.size) > 6000:
                im.thumbnail((6000, 6000), Image.Resampling.LANCZOS)
            out = UPLOADS / f"{ident}.png"
            im.save(out, format="PNG", optimize=True)
            width, height = im.size
    except Exception:
        return jsonify({"ok": False, "error": "无法读取该图片，请换一张试试"}), 400
    return jsonify(
        {
            "ok": True,
            "id": ident,
            "source": f"upload:{ident}",
            "url": f"/uploads/{ident}.png",
            "width": width,
            "height": height,
            "title": Path(file.filename).stem[:80] or "上传照片",
        }
    )


@app.post("/api/process")
def api_process():
    payload = request.get_json(silent=True) or {}
    source = str(payload.get("source", ""))
    params = params_from_payload(payload)
    try:
        path, _ = resolve_source(source)
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 404

    # Need source size for crop clamping.
    with Image.open(path) as im:
        width, height = im.size
    crop = parse_crop(payload.get("crop"), width, height)

    key = json.dumps(
        {
            "source": source,
            "crop": crop,
            "params": params.as_dict(),
            "mtime": path.stat().st_mtime,
            "max_side": 1400,
        },
        sort_keys=True,
    )
    with CACHE_LOCK:
        if key in RESULT_CACHE:
            RESULT_CACHE.move_to_end(key)
            cached = RESULT_CACHE[key]
            return jsonify({"ok": True, "cached": True, **cached})

    t0 = time.perf_counter()
    try:
        result = run_pipeline(source, crop, params, max_side=1400)
    except Exception as exc:  # noqa: BLE001 - surface a readable error to the UI
        app.logger.exception("processing failed")
        return jsonify({"ok": False, "error": f"处理失败：{exc}"}), 500
    result["elapsed_ms"] = round(1000.0 * (time.perf_counter() - t0), 1)

    with CACHE_LOCK:
        RESULT_CACHE[key] = result
        RESULT_CACHE.move_to_end(key)
        while len(RESULT_CACHE) > MAX_CACHE:
            RESULT_CACHE.popitem(last=False)
    return jsonify({"ok": True, "cached": False, **result})


@app.post("/api/export")
def api_export():
    payload = request.get_json(silent=True) or {}
    source = str(payload.get("source", ""))
    params = params_from_payload(payload)
    kind = str(payload.get("kind", "bundle"))
    try:
        path, _ = resolve_source(source)
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 404
    with Image.open(path) as im:
        width, height = im.size
    crop = parse_crop(payload.get("crop"), width, height)

    try:
        path_resolved, _ = resolve_source(source)
        full = load_cached_image(path_resolved)
        cropped = crop_rgb(full, crop)
        rgb, _ = resize_max(cropped, 2400)
        result = process_image(rgb, params, analysis=True)
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("export failed")
        return jsonify({"ok": False, "error": f"导出失败：{exc}"}), 500

    ident = uuid.uuid4().hex[:20]
    stem = f"fabric_{params.method}_{ident}"
    original_png = EXPORTS / f"{stem}_original.png"
    result_png = EXPORTS / f"{stem}_result.png"
    texture_png = EXPORTS / f"{stem}_texture.png"
    save_rgb(original_png, rgb)
    save_rgb(result_png, result.rgb)
    save_rgb(texture_png, _texture_rgb(result.texture))

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "crop": crop,
        "params": params.as_dict(),
        "method_label": METHOD_LABELS.get(params.method, params.method),
        "stats": _json_safe(result.stats),
        "disclaimer": DISCLAIMER,
    }
    (EXPORTS / f"{stem}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if kind == "result":
        return jsonify({"ok": True, "url": f"/exports/{result_png.name}", "filename": result_png.name})
    if kind == "comparison":
        comp = _comparison_image(rgb, result.rgb)
        comp_path = EXPORTS / f"{stem}_comparison.png"
        save_rgb(comp_path, comp / 255.0)
        return jsonify({"ok": True, "url": f"/exports/{comp_path.name}", "filename": comp_path.name})

    zip_path = EXPORTS / f"{stem}_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(result_png, result_png.name)
        zf.write(original_png, original_png.name)
        zf.write(texture_png, texture_png.name)
        zf.write(EXPORTS / f"{stem}_report.json", f"{stem}_report.json")
    return jsonify({"ok": True, "url": f"/exports/{zip_path.name}", "filename": zip_path.name})


def _texture_rgb(texture: np.ndarray) -> np.ndarray:
    return texture_image(texture, stretch=3.0).astype(np.float32) / 255.0


def _comparison_image(original: np.ndarray, result: np.ndarray) -> np.ndarray:
    a = to_u8(original)
    b = to_u8(result)
    gap = 16
    pad = 22
    h, w = a.shape[:2]
    canvas = np.full((h + pad * 2, w * 2 + gap + pad * 2, 3), 245, dtype=np.uint8)
    canvas[pad : pad + h, pad : pad + w] = a
    canvas[pad : pad + h, pad + w + gap : pad + w * 2 + gap] = b
    return canvas.astype(np.float32) / 255.0


@app.get("/api/experiment-summary")
def api_experiment_summary():
    path = RESULTS / "summary.json"
    if not path.exists():
        return jsonify({"ok": True, "available": False})
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return jsonify({"ok": True, "available": False})
    return jsonify({"ok": True, "available": True, "data": _json_safe(data)})


@app.get("/api/methods")
def api_methods():
    return jsonify(
        {
            "methods": [
                {
                    "id": "baseline",
                    "name": "全局陷波基线",
                    "short": "整图估计周期峰并做高斯陷波",
                    "detail": "可复现的参照；对周期稳定的织纹有效，但可能同时削弱同频目标。",
                },
                {
                    "id": "local",
                    "name": "局部自适应",
                    "short": "重叠窗口估计局部周期并融合",
                    "detail": "跟随纹路方向、疏密与光照变化，减少窗口接缝；对弱周期区域更保守。",
                },
                {
                    "id": "full",
                    "name": "局部 + 细节保护",
                    "short": "多尺度显著性与同频局部目标保护",
                    "detail": "在局部自适应基础上加入 Haar 多尺度、紧凑结构显著性与频带幅度保护。",
                },
                {
                    "id": "direction",
                    "name": "方向补偿",
                    "short": "沿纱线方向补偿保护区残留底纹",
                    "detail": "在局部 + 细节保护基础上，沿纱线方向对保护区做加权平均，降低孤立细线被当成底纹的风险；补偿较积极。",
                },
                {
                    "id": "repeat",
                    "name": "相邻重复性约束",
                    "short": "用相邻周期纹理响应约束方向补偿",
                    "detail": "进一步要求补偿与相邻周期同号响应一致。真实背景验证中比方向补偿只少约 0.10 dB 底纹衰减，却把平行细线明显受损的样本从 19 张降到 3 张。",
                },
            ],
            "formula": "I_out = I_in − s · C · [(1 − P) · T + β · P · pred]",
            "legend": {
                "s": "处理强度",
                "C": "局部周期性置信度",
                "P": "细节保护权重",
                "T": "估计的周期底纹分量",
                "pred": "沿纱线方向估计的保护区底纹（方向补偿 / 重复性约束）",
                "β": "方向补偿系数，默认 0.85",
            },
        }
    )


# Static file routes ---------------------------------------------------------
@app.get("/samples/<path:filename>")
def samples_file(filename):
    return send_from_directory(SAMPLES, filename)


@app.get("/synthetic/<path:filename>")
def synthetic_file(filename):
    return send_from_directory(SYNTHETIC, filename)


@app.get("/uploads/<path:filename>")
def uploads_file(filename):
    return send_from_directory(UPLOADS, filename)


@app.get("/results/<path:filename>")
def results_file(filename):
    return send_from_directory(RESULTS, filename)


@app.get("/exports/<path:filename>")
def exports_file(filename):
    return send_from_directory(EXPORTS, filename, as_attachment=True)


@app.errorhandler(413)
def too_large(_):
    return jsonify({"ok": False, "error": "文件过大（上限 24 MB）"}), 413


def _cleanup_old(folder: Path, days: int = 7) -> None:
    cutoff = time.time() - days * 86400
    for p in folder.glob("*"):
        try:
            if p.is_file() and p.stat().st_mtime < cutoff:
                p.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    _cleanup_old(UPLOADS, days=3)
    _cleanup_old(EXPORTS, days=3)
    print("Fabric texture suppression demo: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
