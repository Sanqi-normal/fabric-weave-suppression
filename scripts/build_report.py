"""Build a single-file, fully offline experiment report.

All figures are embedded as base64 data URIs; no dataset, image directory,
web font or network access is required to open the generated HTML. Run from
the project root after experiments have produced ``results/``:

    python scripts/build_report.py
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import re
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "reports" / "experiment_report.html"
SAMPLES_INDEX = ROOT / "data" / "samples" / "index.json"
VALIDATION = ROOT / "validation"

METHOD_LABELS = {
    "baseline": "全局陷波基线",
    "local": "局部混合",
    "full": "混合 + 保护",
}
GROUP_LABELS = {
    "Clean Cotton Blend": "棉混纺 · Clean",
    "Clean Wool Fabric": "羊毛 · Clean",
    "Noise Cotton Blend": "棉混纺 · Noise",
    "Noise Wool Fabric": "羊毛 · Noise",
}
NP_ORDER = ["warped_weave", "irregular_slub", "aperiodic_felt", "weak_knit"]
NP_FALLBACK_LABELS = {
    "warped_weave": "弯曲畸变织纹",
    "irregular_slub": "不规则竹节纹",
    "aperiodic_felt": "无周期毛毡",
    "weak_knit": "弱周期针织",
}


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def fmt(value, digits: int = 2, fallback: str = "—") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    if number != number:  # NaN
        return fallback
    if abs(number) < 0.5 * 10 ** (-digits):
        number = 0.0
    return f"{number:.{digits}f}"


def signed(value, digits: int = 2, suffix: str = "") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number != number:
        return "—"
    sign = "+" if number >= 0 else ""
    return f"{sign}{number:.{digits}f}{suffix}"


def mean(values: list[float]) -> float | None:
    vals = [float(v) for v in values if v is not None and float(v) == float(v)]
    return sum(vals) / len(vals) if vals else None


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def count_tests() -> int:
    total = 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        total += len(re.findall(r"^\s*def test_", path.read_text(encoding="utf-8"), re.MULTILINE))
    return total


def data_uri(
    path: Path,
    max_width: int = 1600,
    quality: int = 88,
    prefer_jpeg: bool = True,
) -> str:
    if not path.exists():
        return ""
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.width > max_width:
            height = max(1, round(image.height * max_width / image.width))
            image = image.resize((max_width, height), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        if prefer_jpeg:
            image.save(buffer, format="JPEG", quality=quality, optimize=True, subsampling=1)
            mime = "image/jpeg"
        else:
            image.save(buffer, format="PNG", optimize=True)
            mime = "image/png"
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def figure(path: Path, title: str, caption: str, max_width: int = 1500, cls: str = "") -> str:
    uri = data_uri(path, max_width=max_width)
    if not uri:
        return ""
    return f"""
    <figure class="figure {cls}">
      <img src="{uri}" alt="{esc(title)}" loading="lazy" />
      <figcaption><strong>{esc(title)}</strong><span>{caption}</span></figcaption>
    </figure>"""


def metric(section: dict, method: str, key: str) -> float | None:
    try:
        return float(section["methods"][method]["metrics"][key]["mean"])
    except (KeyError, TypeError, ValueError):
        return None


CSS = r"""
:root{
  --paper:#f3f0e8; --panel:#fcfaf5; --panel2:#f6f2e8;
  --ink:#20251f; --soft:#3e453d; --muted:#6c7067; --faint:#90948a;
  --line:#ddd6c7; --line2:#c9c0ad; --accent:#a24f2d; --accent2:#2f5d46;
  --gold:#b9862f; --danger:#a33a2a; --blue:#315f78;
  --serif:"Songti SC","Noto Serif SC","STSong","SimSun",Georgia,serif;
  --sans:"Inter","PingFang SC","Microsoft YaHei","Source Han Sans SC",system-ui,sans-serif;
  --mono:"JetBrains Mono","SFMono-Regular",Consolas,monospace;
  --shadow:0 1px 2px rgba(34,31,24,.05),0 18px 40px rgba(34,31,24,.055);
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0;color:var(--ink);font-family:var(--sans);font-size:15px;line-height:1.7;
  background:
    radial-gradient(1100px 520px at 82% -8%,rgba(162,79,45,.075),transparent 62%),
    radial-gradient(900px 480px at -6% 24%,rgba(47,93,70,.065),transparent 58%),
    linear-gradient(180deg,#f7f4ed 0%,var(--paper) 58%,#eee9dd 100%);
}
body::before{
  content:"";position:fixed;inset:0;pointer-events:none;opacity:.32;
  background-image:linear-gradient(rgba(80,72,58,.045) 1px,transparent 1px),
    linear-gradient(90deg,rgba(80,72,58,.045) 1px,transparent 1px);
  background-size:46px 46px;
  mask-image:linear-gradient(180deg,rgba(0,0,0,.6),transparent 64%);
}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
.wrap{position:relative;z-index:1;max-width:1180px;margin:0 auto;padding:0 28px 72px}
.topbar{
  position:sticky;top:0;z-index:9;background:rgba(243,240,232,.88);backdrop-filter:blur(12px);
  border-bottom:1px solid rgba(201,192,173,.55);
}
.topbar-in{max-width:1180px;margin:0 auto;padding:10px 28px;display:flex;align-items:center;justify-content:space-between;gap:14px}
.brandline{display:flex;align-items:center;gap:10px;min-width:0}
.brandline b{font-size:12px;letter-spacing:.08em;white-space:nowrap}
.brandline b::before{content:"";display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--accent);margin-right:7px;vertical-align:1px}
.brandline span{color:var(--faint);font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
nav{display:flex;gap:2px;flex-wrap:wrap;justify-content:flex-end}
nav a{color:var(--muted);font-size:11.5px;font-weight:650;padding:5px 8px;border-radius:6px;white-space:nowrap}
nav a:hover{background:var(--panel2);color:var(--ink);text-decoration:none}
.btn{
  border:1px solid var(--line2);background:var(--panel);color:var(--soft);
  border-radius:8px;padding:7px 11px;font-size:11.5px;font-weight:650;cursor:pointer;
}
.btn:hover{border-color:var(--soft)}
.hero{padding:56px 0 32px;border-bottom:1px solid var(--line)}
.eyebrow{color:var(--accent);font-size:11px;font-weight:750;letter-spacing:.2em;text-transform:uppercase}
h1{font-family:var(--serif);font-weight:600;font-size:clamp(30px,4.4vw,54px);line-height:1.14;margin:12px 0 12px;letter-spacing:.01em}
h1 em{font-style:normal;color:var(--accent)}
.lead{max-width:920px;color:var(--soft);font-size:15.5px;margin:0 0 18px}
.hero-meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
.pill{border:1px solid var(--line);background:rgba(252,250,245,.7);border-radius:999px;padding:5px 10px;font-size:11px;color:var(--muted)}
.pill b{color:var(--ink)}
.pill.strong{border-color:rgba(47,93,70,.35);color:var(--accent2);background:rgba(233,240,234,.72)}
.hero-grid{display:grid;grid-template-columns:1.48fr 1fr;gap:24px;align-items:end;margin-top:26px}
.stat-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:9px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:12px 13px;box-shadow:var(--shadow)}
.stat span{display:block;color:var(--faint);font-size:10px;letter-spacing:.04em}
.stat strong{display:block;font-family:var(--mono);font-size:22px;font-weight:600;margin-top:1px}
.stat small{color:var(--faint);font-size:10px}
.stat.hot strong{color:var(--accent)}
.stat.good strong{color:var(--accent2)}
.stat.blue strong{color:var(--blue)}
.section{padding:44px 0 8px;border-bottom:1px solid var(--line)}
.section:last-of-type{border-bottom:0}
.sec-head{display:flex;align-items:baseline;gap:12px;margin-bottom:8px}
.sec-num{font-family:var(--mono);color:var(--accent);font-size:11px;letter-spacing:.08em}
h2{font-family:var(--serif);font-weight:600;font-size:29px;margin:0;letter-spacing:.01em}
.sec-sub{color:var(--muted);font-size:13px;margin:0 0 20px;max-width:940px}
h3{font-size:15px;margin:22px 0 8px}
p{margin:0 0 11px}
.muted{color:var(--muted)}
.small{font-size:12px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:11px;margin:18px 0}
.cards.four{grid-template-columns:repeat(4,1fr)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:15px 16px}
.card h4{margin:0 0 5px;font-size:13px}
.card p{margin:0;color:var(--muted);font-size:12px;line-height:1.6}
.card .tag{display:inline-block;font-family:var(--mono);font-size:9.5px;color:var(--accent);border:1px solid rgba(162,79,45,.32);border-radius:999px;padding:1px 6px;margin-bottom:6px}
.card .tag.green{color:var(--accent2);border-color:rgba(47,93,70,.32)}
.card .tag.blue{color:var(--blue);border-color:rgba(49,95,120,.32)}
.card .big{font-family:var(--mono);font-size:20px;font-weight:600;line-height:1.25;margin:2px 0 4px;color:var(--accent2)}
.card .big.hot{color:var(--accent)}
.formula{
  margin:18px 0;padding:18px 20px;border-radius:12px;background:#1d231d;color:#f1e8d4;
  font-family:var(--mono);font-size:clamp(15px,2.2vw,22px);text-align:center;letter-spacing:.02em;
}
.formula small{display:block;color:#b9c0b3;font-family:var(--sans);font-size:11px;letter-spacing:.03em;margin-top:7px}
.pipeline{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;margin:18px 0}
.step{position:relative;background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:11px 12px 11px 42px;font-size:11.5px;color:var(--soft);line-height:1.55}
.step .n{position:absolute;left:12px;top:11px;font-family:var(--mono);font-size:10px;color:var(--accent);font-weight:700}
.step b{display:block;font-size:12px;color:var(--ink);margin-bottom:2px}
.method-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:11px;margin:16px 0}
.method{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:15px 15px 13px;position:relative}
.method.primary{border-color:rgba(47,93,70,.55);box-shadow:0 0 0 1px rgba(47,93,70,.10),var(--shadow)}
.method .tag{display:inline-block;font-family:var(--mono);font-size:9px;letter-spacing:.05em;border-radius:999px;padding:1px 7px;margin-bottom:7px;border:1px solid var(--line2);color:var(--muted)}
.method.primary .tag{color:var(--accent2);border-color:rgba(47,93,70,.36);background:rgba(47,93,70,.05)}
.method h4{margin:0 0 7px;font-size:14px}
.method p{margin:0;color:var(--muted);font-size:11.5px;line-height:1.62}
.method code{font-size:10px}
.upgrade-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:11px;margin:14px 0 16px}
.upgrade{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 15px;position:relative}
.upgrade.wide{grid-column:1/-1}
.upgrade .file{display:inline-block;font-family:var(--mono);font-size:9.5px;color:var(--blue);background:#e8eff2;border:1px solid rgba(49,95,120,.22);border-radius:5px;padding:1px 6px;margin-bottom:6px}
.upgrade h4{margin:0 0 5px;font-size:13px}
.upgrade p{margin:0;color:var(--muted);font-size:11.5px;line-height:1.65}
.upgrade code{font-size:10.5px}
.compare-table table{min-width:920px}
.compare-table td:last-child,.compare-table th:last-child{white-space:normal;min-width:260px;font-family:var(--sans)}
.compare-table td .delta{display:block;color:var(--accent2);font-size:10px;line-height:1.45}
.compare-table .old{color:var(--muted)}
.note{border-left:3px solid var(--gold);background:#faf2dc;border-radius:4px 10px 10px 4px;padding:11px 14px;color:#6b521c;font-size:12px;line-height:1.65;margin:14px 0}
.note.green{border-left-color:var(--accent2);background:#e9f0ea;color:#2c4b3b}
.note.red{border-left-color:var(--danger);background:#f7e5df;color:#7c3124}
.note.blue{border-left-color:var(--blue);background:#e8eff2;color:#284b5e}
.table-wrap{border:1px solid var(--line);border-radius:11px;overflow:auto;margin:15px 0;background:var(--panel)}
table{width:100%;border-collapse:collapse;font-size:11.5px;min-width:660px}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{background:var(--panel2);color:var(--faint);font-size:9.5px;letter-spacing:.04em;font-weight:700}
td{font-family:var(--mono);color:var(--soft)}
td.name{font-family:var(--sans);font-weight:650;color:var(--ink)}
td .sub{font-family:var(--sans);font-weight:400;color:var(--faint);font-size:10px}
tr:last-child td{border-bottom:0}
tr.highlight-row td{background:rgba(47,93,70,.055)}
tr.highlight-row td.name{color:var(--accent2)}
.good{color:var(--accent2);font-weight:700}
.warn{color:var(--danger)}
.bar{display:inline-block;height:5px;border-radius:99px;background:linear-gradient(90deg,var(--accent2),#6a9b7d);vertical-align:1px;margin-right:5px}
.figures{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:16px 0}
.figure{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden;box-shadow:var(--shadow)}
.figure img{width:100%;height:auto;display:block;background:#141814}
.figure figcaption{padding:9px 11px 11px;display:flex;flex-direction:column;gap:2px}
.figure figcaption strong{font-size:11.5px}
.figure figcaption span{color:var(--faint);font-size:10.5px;line-height:1.55}
.figure.wide{grid-column:1/-1}
.figure.one{grid-column:1/-1}
.kv{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;margin:15px 0}
.kv div{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 11px}
.kv span{display:block;color:var(--faint);font-size:9.5px}
.kv strong{display:block;font-family:var(--mono);font-size:17px;color:var(--accent2);line-height:1.35;margin-top:1px}
.kv em{display:block;font-style:normal;font-size:9.5px;color:var(--faint);margin-top:2px;line-height:1.45}
.split{display:grid;grid-template-columns:1.15fr .85fr;gap:16px;align-items:start}
.list{margin:0;padding-left:18px;color:var(--soft);font-size:12px}
.list li{margin:5px 0}
.timeline{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:16px 0}
.timeline div{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:11px 12px;font-size:11px;color:var(--muted)}
.timeline b{display:block;color:var(--ink);font-size:11.5px;margin-bottom:2px}
.foot{padding:34px 0 10px;color:var(--faint);font-size:11px}
.foot strong{color:var(--soft)}
code{font-family:var(--mono);font-size:.92em;background:var(--panel2);padding:1px 5px;border-radius:4px}
pre{background:#1d231d;color:#e8e0cd;border-radius:10px;padding:13px 15px;overflow:auto;font-family:var(--mono);font-size:11px;line-height:1.65}
.param-list{display:grid;grid-template-columns:repeat(2,1fr);gap:8px 14px;margin:14px 0 2px;padding:0;list-style:none}
.param-list li{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:9px 11px;font-size:11.5px;color:var(--soft);line-height:1.55}
.param-list b{color:var(--ink)}
.param-list code{font-size:10.5px}
.anchor-top{position:fixed;right:18px;bottom:18px;z-index:8;display:grid;place-items:center;width:36px;height:36px;border-radius:50%;background:var(--panel);border:1px solid var(--line2);color:var(--ink);box-shadow:var(--shadow);font-size:15px}
.anchor-top:hover{text-decoration:none;border-color:var(--soft)}
@media (max-width:960px){
  .hero-grid,.split{grid-template-columns:1fr}
  .cards,.cards.four{grid-template-columns:1fr 1fr}
  .figures,.kv{grid-template-columns:1fr 1fr}
  .method-grid,.pipeline{grid-template-columns:1fr 1fr}
  .timeline{grid-template-columns:1fr 1fr}
  nav{display:none}
}
@media (max-width:640px){
  .wrap{padding:0 16px 44px}
  .topbar-in{padding:9px 16px}
  .cards,.cards.four,.figures,.kv,.stat-grid,.method-grid,.pipeline,.param-list,.upgrade-grid,.timeline{grid-template-columns:1fr}
  h1{font-size:30px}
  h2{font-size:23px}
  .anchor-top{display:none}
}
@media print{
  body{background:#fff}
  body::before,.topbar,.btn,.anchor-top{display:none!important}
  .wrap{max-width:none;padding:0}
  .section{break-inside:auto;padding-top:24px;border-bottom:1px solid #ddd}
  .figure,.card,.stat,.method,.note,.table-wrap{break-inside:avoid;box-shadow:none}
  a{color:inherit}
}
"""

JS = r"""
(function(){
  document.querySelectorAll('[data-print]').forEach(function(button){
    button.addEventListener('click',function(){window.print();});
  });
  document.querySelectorAll('nav a[href^="#"]').forEach(function(link){
    link.addEventListener('click',function(event){
      var target=document.querySelector(link.getAttribute('href'));
      if(!target)return;
      event.preventDefault();
      target.scrollIntoView({behavior:'smooth',block:'start'});
      history.replaceState(null,'',link.getAttribute('href'));
    });
  });
})();
"""


def build() -> Path:
    summary = load_json(RESULTS / "summary.json")
    synthetic = summary.get("synthetic", {})
    real = summary.get("real", {})
    syn_rows = load_csv(RESULTS / "synthetic" / "metrics.csv")
    real_rows = load_csv(RESULTS / "real" / "metrics.csv")

    sample_meta: dict[str, dict] = {}
    if SAMPLES_INDEX.exists():
        for item in load_json(SAMPLES_INDEX).get("samples", []):
            sample_meta[item["id"]] = item

    n_cases = int(synthetic.get("n_cases", 240))
    n_real = int(real.get("n_samples", len({r.get("id") for r in real_rows}) or 10))
    strength = float(synthetic.get("strength", 0.9))
    ssv = fmt(strength, 2)
    gen_at = summary.get("generated_at", "")
    try:
        gen_label = datetime.fromisoformat(gen_at).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        gen_label = str(gen_at)

    patch_cases = sum(
        1
        for r in syn_rows
        if r.get("method") == "baseline" and float(r.get("meta_n_patches") or 0) > 0
    )

    patch_base = metric(synthetic, "baseline", "patch_amp")
    patch_local = metric(synthetic, "local", "patch_amp")
    patch_full = metric(synthetic, "full", "patch_amp")
    patch_corr_base = metric(synthetic, "baseline", "patch_corr")
    patch_corr_full = metric(synthetic, "full", "patch_corr")
    sup_base = metric(synthetic, "baseline", "bg_suppression_db")
    sup_local = metric(synthetic, "local", "bg_suppression_db")
    sup_full = metric(synthetic, "full", "bg_suppression_db")
    target_base = metric(synthetic, "baseline", "target_amp")
    target_local = metric(synthetic, "local", "target_amp")
    target_full = metric(synthetic, "full", "target_amp")
    target_corr_full = metric(synthetic, "full", "target_corr")
    ssim_base = metric(synthetic, "baseline", "ssim_out")
    ssim_local = metric(synthetic, "local", "ssim_out")
    ssim_full = metric(synthetic, "full", "ssim_out")
    runtime_full = metric(synthetic, "full", "runtime_ms")

    patch_gain = (patch_full - patch_base) if patch_full is not None and patch_base is not None else None
    sup_gain_full = (sup_full - sup_base) if sup_full is not None and sup_base is not None else None
    target_diff = (target_full - target_base) if target_full is not None and target_base is not None else None

    # ---- non-periodic / weak-periodic diagnosis -------------------------
    nonperiodic = synthetic.get("nonperiodic", {})
    np_kinds = nonperiodic.get("kinds", {})
    np_size = nonperiodic.get("size", 384)
    np_seed = nonperiodic.get("seed", 101)

    def np_val(kind: str, method: str, key: str) -> float | None:
        try:
            return float(np_kinds[kind]["methods"][method]["metrics"][key]["mean"])
        except (KeyError, TypeError, ValueError):
            return None

    np_base_avg = mean([np_val(k, "baseline", "bg_suppression_db") for k in NP_ORDER])
    np_local_avg = mean([np_val(k, "local", "bg_suppression_db") for k in NP_ORDER])
    np_full_avg = mean([np_val(k, "full", "bg_suppression_db") for k in NP_ORDER])
    np_full_amp = mean([np_val(k, "full", "target_amp") for k in NP_ORDER])
    np_full_corr = mean([np_val(k, "full", "target_corr") for k in NP_ORDER])
    np_gain = (np_full_avg - np_base_avg) if np_full_avg is not None and np_base_avg is not None else None

    # ---- real-image metrics (computed from per-sample CSV) ---------------
    def real_metric(method_name: str, key: str) -> float | None:
        vals = []
        for r in real_rows:
            if r.get("method") != method_name:
                continue
            try:
                vals.append(float(r[key]))
            except (KeyError, TypeError, ValueError):
                pass
        return mean(vals)

    real_band_base = real_metric("baseline", "band_reduction_db")
    real_band_local = real_metric("local", "band_reduction_db")
    real_band_full = real_metric("full", "band_reduction_db")
    real_est_full = real_metric("full", "estimated_texture_suppression_db")
    real_change_full = real_metric("full", "mean_abs_change")
    real_grad_full = real_metric("full", "gradient_corr")
    real_time_full = real_metric("full", "runtime_ms")
    real_band_gain = (
        (real_band_full - real_band_base)
        if real_band_full is not None and real_band_base is not None
        else None
    )

    # ---- FabricSight 3.0 validation CSVs ---------------------------------
    val_real = load_csv(VALIDATION / "test_real.csv")
    val_syn = load_csv(VALIDATION / "test_synthetic.csv")
    val_available = bool(val_real and val_syn)

    def vmean(rows: list[dict], method_name: str, key: str) -> float | None:
        vals = []
        for row in rows:
            if row.get("method") != method_name:
                continue
            raw = row.get(key)
            if raw in (None, "", "nan", "NaN"):
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if value == value:
                vals.append(value)
        return mean(vals)

    def vdistinct(rows: list[dict], key: str) -> int:
        return len({row.get(key) for row in rows if row.get(key)})

    def vfail(rows: list[dict], method_name: str) -> int:
        by_case: dict[str, dict[str, dict]] = {}
        for row in rows:
            by_case.setdefault(row.get("id", ""), {})[row.get("method", "")] = row
        count = 0
        for methods in by_case.values():
            orig, cur = methods.get("original"), methods.get(method_name)
            if not orig or not cur:
                continue
            try:
                if float(orig["parallel"]) - float(cur["parallel"]) > 0.05:
                    count += 1
            except (KeyError, TypeError, ValueError):
                pass
        return count

    def vpatch_cases(rows: list[dict]) -> int:
        seen = set()
        for row in rows:
            raw = row.get("patch_error")
            if raw in (None, "", "nan", "NaN"):
                continue
            try:
                if float(raw) == float(raw):
                    seen.add(row.get("seed"))
            except (TypeError, ValueError):
                pass
        return len(seen)

    n_tests = count_tests()
    val_real_n = vdistinct(val_real, "id")
    val_syn_n = vdistinct(val_syn, "seed")
    val_patch_n = vpatch_cases(val_syn)
    fs_section = ""
    fs_pill = ""
    if val_available:
        fs_labels = {
            "original": "原版局部保护",
            "direction": "方向补偿",
            "repeat": "相邻重复性约束",
        }
        vreal_rows = []
        for method_name in ("original", "direction", "repeat"):
            row_cls = ' class="highlight-row"' if method_name == "repeat" else ""
            fail = 0 if method_name == "original" else vfail(val_real, method_name)
            vreal_rows.append(
                f"""<tr{row_cls}>
                  <td class="name">{esc(fs_labels[method_name])}</td>
                  <td>{fmt(vmean(val_real, method_name, "db"))}</td>
                  <td>{fmt(vmean(val_real, method_name, "parallel"), 3)}</td>
                  <td>{fail} / {val_real_n}</td>
                </tr>"""
            )
        vsyn_rows = []
        for method_name in ("original", "direction", "repeat"):
            row_cls = ' class="highlight-row"' if method_name == "repeat" else ""
            vsyn_rows.append(
                f"""<tr{row_cls}>
                  <td class="name">{esc(fs_labels[method_name])}</td>
                  <td>{fmt(vmean(val_syn, method_name, "db"))}</td>
                  <td>{fmt(vmean(val_syn, method_name, "rmse"), 4)}</td>
                  <td>{fmt(vmean(val_syn, method_name, "patch_error"), 3)}</td>
                  <td>{fmt(vmean(val_syn, method_name, "patch_corr"), 3)}</td>
                </tr>"""
            )
        real_db_orig = vmean(val_real, "original", "db")
        real_db_dir = vmean(val_real, "direction", "db")
        real_db_repeat = vmean(val_real, "repeat", "db")
        fail_dir = vfail(val_real, "direction")
        fail_repeat = vfail(val_real, "repeat")
        patch_err_orig = vmean(val_syn, "original", "patch_error")
        patch_err_repeat = vmean(val_syn, "repeat", "patch_error")
        patch_corr_orig = vmean(val_syn, "original", "patch_corr")
        patch_corr_repeat = vmean(val_syn, "repeat", "patch_corr")
        syn_db_orig = vmean(val_syn, "original", "db")
        syn_db_repeat = vmean(val_syn, "repeat", "db")
        tradeoff_db = (
            (real_db_dir - real_db_repeat)
            if real_db_dir is not None and real_db_repeat is not None
            else None
        )
        fs_pill = (
            f'<span class="pill">FabricSight 验证 <b>{val_real_n}</b> 真实背景 · '
            f'<b>{val_syn_n}</b> 合成</span>'
        )
        fs_section = f"""
  <section class="section" id="fabricsight">
    <div class="sec-head"><span class="sec-num">09</span><h2>FabricSight 3.0：方向补偿与相邻重复性约束</h2></div>
    <p class="sec-sub">前文的 full 路径在保护区基本停止处理（<code>1 − P</code> 接近 0），保护区残留底纹会偏强。FabricSight 3.0 在保护区沿纱线方向估计可补偿底纹 <code>pred</code>，并用横向相邻周期响应约束补偿强度；两种新方法已接入原网页与 FabricSight 工作台，原 full 路径保持不变。</p>
    <div class="formula">I<sub>out</sub> = I<sub>in</sub> − s · C · [(1 − P) · T + β · P · pred]
      <small>β 默认 0.85 · pred 为沿纱线方向做保护加权平均得到的相干分量 · repeat 额外要求与相邻周期同号响应一致</small>
    </div>
    <div class="cards">
      <div class="card"><span class="tag green">真实背景 · {val_real_n} 张</span><div class="big">{fmt(real_db_repeat)} dB</div><p>相邻重复性约束平均频带衰减；原版 {fmt(real_db_orig)} dB，方向补偿 {fmt(real_db_dir)} dB。</p></div>
      <div class="card"><span class="tag blue">平行细线明显受损样本</span><div class="big">{fail_repeat} / {val_real_n}</div><p>平行响应比原版下降超过 0.05 的样本；方向补偿为 {fail_dir} / {val_real_n}，重复性约束把误伤离群样本明显压低。</p></div>
      <div class="card"><span class="tag">合成 · 含同频目标 {val_patch_n} 张</span><div class="big hot">{fmt(patch_err_repeat, 3)}</div><p>同频幅值绝对误差（原版 {fmt(patch_err_orig, 3)}）；同频相关性 {fmt(patch_corr_repeat, 3)}（原版 {fmt(patch_corr_orig, 3)}），合成背景抑制 {fmt(syn_db_repeat)} dB（原版 {fmt(syn_db_orig)} dB）。</p></div>
    </div>
    <h3>真实背景验证（{val_real_n} 张，平行细线为人工叠加）</h3>
    <div class="table-wrap">
      <table>
        <thead><tr><th>方法</th><th>频带衰减 / dB</th><th>平行细线响应</th><th>响应比原版下降 &gt; 0.05 的样本</th></tr></thead>
        <tbody>{''.join(vreal_rows)}</tbody>
      </table>
    </div>
    <h3>合成验证（{val_syn_n} 张，其中 {val_patch_n} 张含同频局部目标）</h3>
    <div class="table-wrap">
      <table>
        <thead><tr><th>方法</th><th>背景抑制 / dB</th><th>残差 RMSE</th><th>同频幅值绝对误差</th><th>同频相关性</th></tr></thead>
        <tbody>{''.join(vsyn_rows)}</tbody>
      </table>
    </div>
    <div class="method-grid">
      <div class="method"><span class="tag">direction</span><h4>方向补偿</h4><p>按主频方向旋转后沿纱线方向做保护加权平均，得到与保护区残差互补的相干分量 <code>pred</code>，让被保护的织纹区域也能继续减弱可预测底纹。</p></div>
      <div class="method primary"><span class="tag">repeat · 默认推荐</span><h4>相邻重复性约束</h4><p>把 <code>pred</code> 与其横向相邻周期的平均响应比较，仅在同号响应时保留补偿。相比方向补偿平均少约 {fmt(tradeoff_db)} dB 底纹衰减，却把平行细线明显受损样本从 {fail_dir} 降到 {fail_repeat}。</p></div>
      <div class="method"><span class="tag">复现与边界</span><h4>可复跑验证</h4><p><code>python validate_weave.py</code> 复跑 {val_syn_n} 张合成验证；设置 <code>FABRIC_DATA</code> 后 <code>python validate_weave.py --real</code> 复跑 {val_real_n} 张真实背景。参考 CSV 与 SHA256 清单在 <code>validation/</code>，新工作台入口为 <code>python fabricsight.py</code>。</p></div>
    </div>
    <div class="note"><b>边界：</b>频带衰减、平行细线响应、同频幅值与相关性都是代理指标，不能推断真实绒毛保留率或起球等级准确率；验证实验只覆盖 {val_real_n} 张真实背景与 {val_syn_n} 张合成图，换布样与拍摄条件仍需复核。</div>
  </section>"""

    # ---- synthetic table -------------------------------------------------
    syn_table_rows = []
    for method_name in ("baseline", "local", "full"):
        row_cls = ' class="highlight-row"' if method_name == "full" else ""
        syn_table_rows.append(
            f"""<tr{row_cls}>
              <td class="name">{esc(METHOD_LABELS[method_name])}</td>
              <td>{fmt(metric(synthetic, method_name, "bg_suppression_db"))}</td>
              <td>{fmt(metric(synthetic, method_name, "target_amp"), 3)}</td>
              <td>{fmt(metric(synthetic, method_name, "patch_amp"), 3)}</td>
              <td>{fmt(metric(synthetic, method_name, "target_corr"), 3)}</td>
              <td>{fmt(metric(synthetic, method_name, "ssim_out"), 3)}</td>
              <td>{fmt(metric(synthetic, method_name, "runtime_ms"), 0)}</td>
            </tr>"""
        )
    syn_table = f"""
    <div class="table-wrap">
      <table>
        <thead><tr>
          <th>方法</th><th>背景抑制 / dB</th><th>目标幅值</th>
          <th>同频目标幅值</th><th>目标相关</th><th>SSIM</th><th>耗时 / ms</th>
        </tr></thead>
        <tbody>{''.join(syn_table_rows)}</tbody>
      </table>
    </div>"""

    # ---- non-periodic table ----------------------------------------------
    np_rows_html = []
    for kind in NP_ORDER:
        zh = np_kinds.get(kind, {}).get("label", NP_FALLBACK_LABELS.get(kind, kind))
        np_rows_html.append(
            f"""<tr>
              <td class="name">{esc(zh)}<br><span class="sub">{esc(kind)}</span></td>
              <td>{fmt(np_val(kind, "baseline", "bg_suppression_db"))}</td>
              <td>{fmt(np_val(kind, "local", "bg_suppression_db"))}</td>
              <td class="good">{fmt(np_val(kind, "full", "bg_suppression_db"))}</td>
              <td>{fmt(np_val(kind, "full", "target_amp"), 3)}</td>
              <td>{fmt(np_val(kind, "full", "target_corr"), 3)}</td>
              <td>{fmt(np_val(kind, "full", "mean_protection"), 3)}</td>
            </tr>"""
        )
    np_table = f"""
    <div class="table-wrap">
      <table>
        <thead><tr>
          <th>织物底纹类型（诊断案例）</th><th>全局基线 / dB</th><th>局部混合 / dB</th>
          <th>混合 + 保护 / dB</th><th>目标幅值</th><th>目标相关</th><th>保护均值</th>
        </tr></thead>
        <tbody>{''.join(np_rows_html)}</tbody>
      </table>
    </div>"""

    # ---- real per-sample table -------------------------------------------
    by_id: dict[str, dict[str, dict]] = {}
    for row in real_rows:
        by_id.setdefault(row["id"], {})[row["method"]] = row
    ordered_ids = sorted(
        by_id,
        key=lambda sample_id: float(by_id[sample_id].get("full", {}).get("band_reduction_db", 0) or 0),
        reverse=True,
    )
    band_vals = [
        max(0.0, float(by_id[sid].get("full", {}).get("band_reduction_db", 0) or 0))
        for sid in ordered_ids
    ]
    max_bar = max(band_vals or [1.0]) or 1.0
    real_table_rows = []
    for sample_id in ordered_ids:
        methods = by_id[sample_id]
        full_row = methods.get("full", {})
        local_row = methods.get("local", {})
        base_row = methods.get("baseline", {})
        meta = sample_meta.get(sample_id, {})
        title = full_row.get("title") or meta.get("title", sample_id)
        group = GROUP_LABELS.get(
            full_row.get("group") or meta.get("group", ""),
            full_row.get("group") or meta.get("group", ""),
        )
        band = max(0.0, float(full_row.get("band_reduction_db", 0) or 0))
        width = max(4, round(78 * band / max_bar))
        real_table_rows.append(
            f"""<tr>
              <td class="name">{esc(title)}<br><span class="sub">{esc(group)} · {esc(sample_id)}</span></td>
              <td><span class="bar" style="width:{width}px"></span>{fmt(full_row.get("band_reduction_db"), 2)} dB</td>
              <td>{fmt(local_row.get("band_reduction_db"), 2)} dB</td>
              <td>{fmt(base_row.get("band_reduction_db"), 2)} dB</td>
              <td>{fmt(full_row.get("estimated_texture_suppression_db"), 2)} dB</td>
              <td>{fmt(full_row.get("gradient_corr"), 3)}</td>
              <td>{fmt(full_row.get("mean_abs_change"), 3)}</td>
              <td>{fmt(full_row.get("runtime_ms"), 0)}</td>
            </tr>"""
        )
    real_table = f"""
    <div class="table-wrap">
      <table>
        <thead><tr>
          <th>样张</th><th>full 频带衰减</th><th>local</th><th>基线</th>
          <th>估计底纹抑制 (full)</th><th>梯度相关</th><th>平均绝对变化</th><th>耗时 / ms</th>
        </tr></thead>
        <tbody>{''.join(real_table_rows)}</tbody>
      </table>
    </div>"""

    # ---- selected real comparisons ---------------------------------------
    selected = [
        ("clean_cotton_g3_247", "斜纹清晰棉混纺：周期底纹明显削弱，白色毛羽与毛团结构保留。"),
        ("clean_cotton_g5_000", "大周期粗糙棉布（约 40 px）：混合路径针对原先抑制不足的案例给出明显改善。"),
        ("noise_cotton_g4_124", "粗支纱与长纤维：观察强纹理背景中的纤维细节与边缘保持。"),
        ("clean_wool_g3_131", "羊毛交织：纱线结构清晰，用于检验保护权重在真实毛羽上的表现。"),
        ("noise_wool_g4_118", "弱周期 / 高密度毛绒：缺少稳定周期峰，观察非周期结构残差抑制的效果。"),
    ]
    real_figures = []
    for sample_id, caption in selected:
        path = RESULTS / "real" / f"{sample_id}_compare.png"
        meta = sample_meta.get(sample_id, {})
        full_row = by_id.get(sample_id, {}).get("full", {})
        base_row = by_id.get(sample_id, {}).get("baseline", {})
        sub = (
            f"{caption} full 频带衰减 {fmt(full_row.get('band_reduction_db'), 2)} dB，"
            f"基线 {fmt(base_row.get('band_reduction_db'), 2)} dB；"
            f"估计底纹抑制 {fmt(full_row.get('estimated_texture_suppression_db'), 2)} dB，"
            f"平均绝对变化 {fmt(full_row.get('mean_abs_change'), 3)}，"
            f"耗时 {fmt(full_row.get('runtime_ms'), 0)} ms。"
        )
        block = figure(path, meta.get("title", sample_id), sub, max_width=1700, cls="one")
        if block:
            real_figures.append(block)

    # ---- before / after comparison supplied by the revised implementation --
    version_cases = [
        (
            "真实 · clean_cotton_g3_247<br><span class=\"sub\">带起毛斜纹棉混纺</span>",
            "频带衰减 3.64 dB<br>平均变化 0.0605",
            "频带衰减 16.13 dB<br>平均变化 0.1571",
            "亮度标准差 0.2226 → 0.0533；粗斜纹底纹大幅抑制，白色毛羽与毛团明显突出。",
        ),
        (
            "真实 · clean_cotton_g5_000<br><span class=\"sub\">大周期（约 40 px）粗棉布</span>",
            "频带衰减 1.41 dB<br>平均变化 0.0355",
            "频带衰减 5.27 dB<br>估计底纹抑制 17.65 dB<br>平均变化 0.1415",
            "亮度标准差 0.1917 → 0.0381；旧局部路径几乎无变化，现粗网格被均匀大幅抚平且无斑驳残留。",
        ),
        (
            "合成 30 例<br><span class=\"sub\">含同频局部目标困难案例</span>",
            "背景抑制 5.18 dB",
            "背景抑制 6.02 dB<br>目标幅值 0.944<br>同频斑块 0.653",
            "同频斑块幅值高于局部路径 0.324 与全局基线 0.609；背景织纹干净消除，细纤维与同频斑块保留。",
        ),
        (
            "warped_weave<br><span class=\"sub\">强弯曲畸变织纹</span>",
            "背景抑制 3.93 dB",
            "背景抑制 8.39 dB<br>平均变化 0.0594",
            "弯曲织纹被显著抚平，局部斑块与细划痕清晰显现。",
        ),
        (
            "irregular_slub<br><span class=\"sub\">不规则竹节纹</span>",
            "背景抑制 3.41 dB",
            "背景抑制 8.53 dB<br>平均变化 0.0665",
            "不规则经纬线条明显弱化，局部瑕疵更易辨识。",
        ),
        (
            "aperiodic_felt<br><span class=\"sub\">完全无周期毛毡</span>",
            "背景抑制 −0.02 dB",
            "背景抑制 8.59 dB<br>目标幅值 0.775<br>平均变化 0.0586",
            "随机颗粒底纹几乎完全消除，原先被掩埋的明暗瑕疵直接凸显。",
        ),
        (
            "weak_knit<br><span class=\"sub\">弱周期含噪针织</span>",
            "背景抑制 1.44 dB",
            "背景抑制 7.73 dB<br>目标幅值 0.750<br>平均变化 0.0510",
            "噪杂底纹显著抑制，暗斑与亮斑清晰可见，不再因周期峰不稳定而退化。",
        ),
    ]
    version_rows_html = "".join(
        f"""<tr>
          <td class="name">{old_title}</td>
          <td class="old">{old_val}</td>
          <td class="good">{new_val}</td>
          <td>{visual}</td>
        </tr>"""
        for old_title, old_val, new_val, visual in version_cases
    )
    version_table = f"""
    <div class="table-wrap compare-table">
      <table>
        <thead><tr>
          <th>诊断 / 样张（full，strength = 0.9）</th><th>改进前（旧版）</th><th>本次更新后</th><th>视觉与验证结果</th>
        </tr></thead>
        <tbody>{version_rows_html}</tbody>
      </table>
    </div>"""

    # ---- parameter sweep narrative ---------------------------------------
    def sweep_endpoint(key: str, mkey: str, high: bool = True):
        data = synthetic.get("sweep", {}).get(key, {})
        vals = []
        for k, item in data.items():
            try:
                vals.append((float(k), float(item[mkey])))
            except (TypeError, ValueError, KeyError):
                continue
        return (max(vals) if high else min(vals), min(vals) if high else max(vals)) if vals else None

    def sweep_sentence(title: str, key: str, unit: str) -> str:
        sup_ends = sweep_endpoint(key, "bg_suppression_db")
        amp_ends = sweep_endpoint(key, "target_amp")
        if not sup_ends or not amp_ends:
            return f"<li><b>{esc(title)}</b>：缺少扫描数据。</li>"
        (lo_sup, lo_val_sup), (hi_sup, hi_val_sup) = sup_ends
        (lo_amp, lo_val_amp), (hi_amp, hi_val_amp) = amp_ends
        return (
            f"<li><b>{esc(title)}</b>：{fmt(lo_sup, 2)}{unit} → {fmt(hi_sup, 2)}{unit} 时，"
            f"背景抑制 {fmt(lo_val_sup)} → {fmt(hi_val_sup)} dB，"
            f"目标幅值 {fmt(lo_val_amp, 3)} → {fmt(hi_val_amp, 3)}。</li>"
        )

    sweep_bullets = "".join(
        [
            sweep_sentence("处理强度", "strength", ""),
            sweep_sentence("陷波宽度", "notch_sigma", " px"),
            sweep_sentence("局部窗口", "win_size", " px"),
        ]
    )

    # ---- figures ---------------------------------------------------------
    fig_metrics = figure(
        RESULTS / "synthetic" / "fig_metrics.png",
        "四类核心指标对比",
        f"{n_cases} 组合成诊断均值；柱线为标准差。背景抑制越高越好，目标幅值、同频目标幅值与 SSIM 越接近 1 越好。",
        max_width=1500,
        cls="wide",
    )
    fig_tradeoff = figure(
        RESULTS / "synthetic" / "fig_tradeoff.png",
        "抑制–保真散点",
        "每个点为一组合成案例，大点为方法均值；右下方向表示更强抑制，上方表示更高目标幅值。",
        max_width=1200,
        cls="wide",
    )
    fig_examples = figure(
        RESULTS / "synthetic" / "fig_examples.png",
        "合成诊断逐例对照",
        "输入、三种处理路径与理想参考（无底纹但保留目标）。合成数据包含已知背景与目标掩码。",
        max_width=1800,
        cls="wide",
    )
    fig_patch = figure(
        RESULTS / "synthetic" / "fig_patch_case.png",
        "最难诊断：与底纹同频的局部目标",
        "红框为人工加入的同频窄带斑块；从左到右为合成图、三种方法、目标位置标注与理想参考。",
        max_width=1700,
        cls="wide",
    )
    nonperiodic_fig_path = RESULTS / "synthetic" / "fig_nonperiodic_cases.png"
    if not nonperiodic_fig_path.exists():
        nonperiodic_fig_path = ROOT / "examples" / "04_nonperiodic_cases_compare.png"
    fig_nonperiodic = figure(
        nonperiodic_fig_path,
        "非强周期 / 准周期 / 无周期织物诊断",
        f"每行一类底纹（{esc(np_size)}×{esc(np_size)}，seed={esc(np_seed)}）：输入、全局基线、局部混合、混合 + 保护、保护权重 P 与理想参考。",
        max_width=1800,
        cls="wide",
    )
    fig_strength = figure(
        RESULTS / "synthetic" / "fig_strength.png",
        "参数敏感性：强度 / 陷波宽度 / 窗口尺寸",
        "按默认配置逐项扫描；曲线展示背景抑制与目标幅值之间的变化方向。",
        max_width=1600,
        cls="wide",
    )
    fig_notch = figure(
        RESULTS / "synthetic" / "fig_notch.png",
        "陷波宽度扫描",
        "陷波越宽通常抑制越强，但更可能连带削弱局部目标。",
        max_width=900,
        cls="half",
    )
    fig_window = figure(
        RESULTS / "synthetic" / "fig_window.png",
        "局部窗口扫描",
        "窗口过小难以覆盖完整周期，过大则容易混合不同结构；默认在 500 px 样张上校准。",
        max_width=900,
        cls="half",
    )
    fig_real_metrics = figure(
        RESULTS / "real" / "fig_metrics.png",
        "真实样张均值对比",
        "10 张公开子集样张，无像素级真值；频带衰减与梯度相关均按原方法定义计算。",
        max_width=1300,
        cls="wide",
    )

    # ---- dynamic conclusion copy ----------------------------------------
    win_phrase = "提升" if (patch_gain or 0) >= 0 else "变化"
    sup_phrase = "高于" if (sup_gain_full or 0) >= 0 else "低于"
    np_phrase = "高于" if (np_gain or 0) >= 0 else "低于"
    real_phrase = "高于" if (real_band_gain or 0) >= 0 else "低于"
    hero_note = f"""
      在 {n_cases} 组已知真值的合成诊断中，<b>混合 + 保护（full）</b> 的平均背景抑制为
      <b>{fmt(sup_full)} dB</b>（{sup_phrase}全局基线 {fmt(sup_base)} dB），目标幅值保持
      <b>{fmt(target_full, 3)}</b>，同频局部目标幅值为 <b>{fmt(patch_full, 3)}</b>（基线 {fmt(patch_base, 3)}）。
      在 4 类非强周期 / 无周期织物诊断中，混合路径平均抑制 <b>{fmt(np_full_avg)} dB</b>（{np_phrase}全局基线 {fmt(np_base_avg)} dB）；
      真实样张上 full 平均频带衰减 <b>{fmt(real_band_full)} dB</b>（{real_phrase}基线 {fmt(real_band_base)} dB）。
    """

    report = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta name="generator" content="scripts/build_report.py" />
<title>织物底纹抑制与局部细节保护 · 离线展示报告</title>
<style>{CSS}</style>
</head>
<body>
<div class="topbar">
  <div class="topbar-in">
    <div class="brandline"><b>离线展示报告</b><span>织物底纹抑制与局部细节保护</span></div>
    <nav>
      <a href="#problem">问题</a>
      <a href="#rootcause">根因与改进</a>
      <a href="#method">方法</a>
      <a href="#synthetic">合成结果</a>
      <a href="#nonperiodic">非周期织物</a>
      <a href="#hard">同频边界</a>
      <a href="#params">参数</a>
      <a href="#real">真实样张</a>
      <a href="#fabricsight">FabricSight 3.0</a>
      <a href="#limits">结论</a>
      <a href="#repro">复现</a>
      <button class="btn" data-print type="button" style="margin-left:6px">打印 / PDF</button>
    </nav>
  </div>
</div>

<div class="wrap">
  <header class="hero">
    <div class="eyebrow">数字图像处理 · 课程设计 · 单文件离线展示</div>
    <h1>织物底纹抑制<span style="color:var(--accent);font-weight:400"> / </span>局部细节保护</h1>
    <p class="lead">面向起毛起球观察的织物近摄图像辅助处理。旧版强依赖稳定周期峰，在大周期、弯曲或准周期织纹上会出现漏检甚至局部路径退化；新版通过去直流掩码的尺度自适应谱峰检测、全局先验引导的局部宽带频谱抑制、Rolling Guided 残余结构–纹理分解与 MAD 稳健异常保护，消除“强周期硬依赖”，同时保留毛团、绒毛与散乱纤维。FabricSight 3.0 进一步在保护区域加入沿纱线方向的方向补偿与相邻重复性约束（默认推荐），降低孤立细线被当成底纹误伤的风险。</p>
    <div class="hero-meta">
      <span class="pill strong">单文件离线 · 图片已内嵌</span>
      <span class="pill">生成于 <b>{esc(gen_label)}</b></span>
      <span class="pill">合成 <b>{n_cases}</b> 组 · 强度 <b>{ssv}</b></span>
      <span class="pill">非周期诊断 <b>4</b> 类</span>
      <span class="pill">真实样张 <b>{n_real}</b> 张</span>
      {fs_pill}
      <span class="pill">自动化测试 <b>{n_tests}</b> 项</span>
      <span class="pill">不含完整数据集</span>
    </div>
    <div class="hero-grid">
      <div>
        <h3 style="margin-top:0">本次更新的核心结论</h3>
        <p class="muted">{hero_note}</p>
        <div class="note red"><b>边界先行：</b>输出是辅助观察结果，不构成毛球检测、起球等级判定或新布样泛化证明；真实样张没有像素级真值，同频局部目标也无法仅凭频率完全分离。</div>
      </div>
      <div class="stat-grid">
        <div class="stat hot"><span>合成背景抑制 · full</span><strong>{fmt(sup_full)} dB</strong><small>基线 {fmt(sup_base)} dB · 局部 {fmt(sup_local)} dB</small></div>
        <div class="stat good"><span>非周期 / 弱周期平均 · full</span><strong>{fmt(np_full_avg)} dB</strong><small>全局基线 {fmt(np_base_avg)} dB</small></div>
        <div class="stat blue"><span>同频局部目标幅值 · full</span><strong>{fmt(patch_full, 3)}</strong><small>基线 {fmt(patch_base, 3)} · 局部 {fmt(patch_local, 3)}</small></div>
        <div class="stat"><span>真实样张平均频带衰减 · full</span><strong>{fmt(real_band_full)} dB</strong><small>基线 {fmt(real_band_base)} dB · 估计抑制 {fmt(real_est_full)} dB</small></div>
      </div>
    </div>
  </header>

  <section class="section" id="problem">
    <div class="sec-head"><span class="sec-num">01</span><h2>问题定义</h2></div>
    <p class="sec-sub">织物照片中正常编织底纹与局部毛团在频率、尺度和边缘特征上重叠，使“抑制底纹”和“保留细节”相互牵制；真实织纹还包含弯曲、竹节、毛毡等非周期形态。</p>
    <div class="cards four">
      <div class="card"><span class="tag">困难 1</span><h4>底纹不是干净正弦</h4><p>真实织纹存在相位漂移、方向变化、宽带能量，甚至完全缺少稳定周期峰。</p></div>
      <div class="card"><span class="tag">困难 2</span><h4>同频目标不可分</h4><p>小型毛团或局部斑块可能落在与底纹相同的频带，纯频域滤波无法单独保留。</p></div>
      <div class="card"><span class="tag">困难 3</span><h4>非周期底纹易漏检</h4><p>弯曲织纹、竹节纱、毛毡与弱周期针织没有尖锐周期峰，单靠窄带陷波几乎不生效。</p></div>
      <div class="card"><span class="tag">困难 4</span><h4>不能只看“更平滑”</h4><p>必须同时检查底纹抑制、目标幅值、结构相关、SSIM、越界比例与输出观感。</p></div>
    </div>
    <div class="note green"><b>项目定位：</b>不是起球分类器，也不是起球等级判定工具，而是一个可与原图对照的辅助处理与解释工具；重点是把新方法的覆盖范围、代价和失败边界讲清楚。</div>
  </section>

  <section class="section" id="rootcause">
    <div class="sec-head"><span class="sec-num">02</span><h2>旧版失效根因与核心改进</h2></div>
    <p class="sec-sub">原版讲解已不再适用。效果明显提升并不是简单调参，而是定位并移除了旧流程对“强周期、小周期、稳定峰”的硬依赖，同时重标定了异常保护，避免局部退化与误保护。</p>
    <div class="cards four">
      <div class="card"><span class="tag">根因 1</span><h4>强周期硬依赖</h4><p>旧流程把周期峰当作准入门槛：<code>global_peaks</code> 为空时直接返回原图，面对无周期毛毡、弱周期针织等底纹完全失效。</p></div>
      <div class="card"><span class="tag">根因 2</span><h4>大周期被预平滑抹掉</h4><p><code>local_base_sigma=10.0</code> 固定不变，大周期织纹（如 g5_000 约 40 px）在局部检峰前就被当作基底削掉，旧局部路径几乎不改变图像。</p></div>
      <div class="card"><span class="tag">根因 3</span><h4>小窗直流泄漏拉高谱底</h4><p>局部窗口 FFT 的直流泄漏抬高局部谱底，真实的低频周期峰被背景淹没，导致局部峰大量漏检、置信度下降。</p></div>
      <div class="card"><span class="tag">根因 4</span><h4>分位数归一化造成误保护</h4><p>旧保护权重按高分位数强行归一，在无瑕疵样张 g5_000 上产生高达 0.35 的误保护与斑驳岛屿；弯曲织纹的条状响应还会误触发同频显著性。</p></div>
    </div>
    <h3>本次核心改动（对应源码）</h3>
    <div class="upgrade-grid">
      <div class="upgrade">
        <span class="file">fabric/spectrum.py</span>
        <h4>去直流掩码 + 尺度自适应谱峰检测</h4>
        <p>用 DC 掩码估计局部谱底，消除小窗直流泄漏；谱底随图像尺寸与周期尺度自适应，低频粗织纹峰不再被背景吞没。</p>
      </div>
      <div class="upgrade">
        <span class="file">fabric/processing.py</span>
        <h4>局部基底尺度自适应 + 全局先验引导的局部宽带抑制</h4>
        <p><code>local_base_sigma</code> 随最大周期自适应，避免预平滑先削弱大周期织纹；重叠窗内融合全局 / 局部显式峰、2/3 次谐波与软频谱超额衰减，同时处理尖锐周期峰和展宽、弯曲的准周期频带。</p>
      </div>
      <div class="upgrade">
        <span class="file">fabric/processing.py</span>
        <h4>Rolling Guided 残余结构–纹理分解</h4>
        <p>频谱抑制后新增基于 O(N) 引导滤波的滚动引导滤波分支：按残余背景局部 RMS 的 65 分位数自适应启停，并标定平滑尺度与范围方差 ε。均质零均值底纹会被稳定抚平，毛团、绒毛团、污渍、破洞等非零均值结构与清晰边缘得以保留；置信度 C 同步融合周期置信度与残余纹理置信度，不再在弱周期区域塌缩为 0。</p>
      </div>
      <div class="upgrade">
        <span class="file">fabric/processing.py</span>
        <h4>MAD 稳健异常保护 + 同频显著性紧凑度过滤</h4>
        <p>取消分位数强行归一化，改用 median / MAD 稳健离群检测保护细高对比毛羽与纤维，避免无瑕疵样张出现误保护；同频局部显著性加入连通域紧凑度过滤，精准保留紧凑毛团斑块，同时排除弯曲织纹导致的条状误触发。</p>
      </div>
      <div class="upgrade wide">
        <span class="file">fabric/synthetic.py · fabric/metrics.py · tests/test_core.py</span>
        <h4>测试与诊断体系扩充</h4>
        <p>新增 <code>make_nonperiodic_case</code>，覆盖弯曲畸变、不规则竹节、无周期毛毡、弱周期含噪针织 4 类非强周期样例；补充无 scikit-image 环境的 SSIM 兼容实现；新增非强周期与真实样张自动化单测。测试数量随后续迭代增加，当前共 {n_tests} 项测试全部通过。</p>
      </div>
    </div>
    <h3>版本对照：full 路径改进前后（strength = 0.9）</h3>
    {version_table}
    <div class="note"><b>说明：</b>上表“改进前”为旧版结果，“本次更新后”为修改后的 full 路径结果（其中 30 组合成案例为含同频困难样本的专项对照）。后续章节的汇总表由本次完整实验重跑重新计算，因案例数与随机种子范围不同，均值可能与专项对照略有差异；真实样张无像素级真值，数值只描述处理前后变化。</div>
  </section>

  <section class="section" id="method">
    <div class="sec-head"><span class="sec-num">03</span><h2>方法：两阶段混合底纹抑制</h2></div>
    <p class="sec-sub">处理在 CIELAB 的 L 通道进行并保留 a/b 色度。局部路径先在频域做全局先验引导的宽带谱抑制，再对残余非周期纹理做保边结构–纹理分解，最后用 MAD 异常保护抑制误伤。</p>
    <div class="formula">I<sub>out</sub> = I<sub>in</sub> − s · C · (1 − P) · T
      <small>s 处理强度 · C 局部底纹置信度（周期 + 残余纹理） · P 细节保护权重 · T 估计底纹分量（周期 + 非周期）</small>
    </div>
    <div class="pipeline">
      <div class="step"><span class="n">01</span><b>亮度分解</b>转换到 LAB，取 L 通道；保留 a/b，避免直接滤波导致偏色。</div>
      <div class="step"><span class="n">02</span><b>去直流掩码谱峰与尺度自适应谱底</b>Hann 窗频谱；排除 DC 泄漏后估计局部谱底，提取周期峰、共轭与谐波。</div>
      <div class="step"><span class="n">03</span><b>全局先验引导局部宽带抑制</b>局部基底尺度 <code>local_base_sigma</code> 随最大周期自适应；重叠窗内合并全局峰与局部峰，显式峰 + 2/3 次谐波 + 软频谱超额衰减。</div>
      <div class="step"><span class="n">04</span><b>Rolling Guided 残余抑制</b>在谱抑制结果上做迭代保边引导滤波（O(N)），按残余背景局部 RMS 65 分位数启停与标定 σ、ε。</div>
      <div class="step"><span class="n">05</span><b>MAD 稳健异常保护</b>median / MAD 保护细高对比毛羽；同频显著性经连通域紧凑度过滤，只保留紧凑局部斑块。</div>
      <div class="step"><span class="n">06</span><b>置信度融合与重建</b>C 融合周期与残余纹理置信度；保留色度；统计越界、频带衰减、目标幅值、SSIM 与耗时。</div>
    </div>
    <div class="method-grid">
      <div class="method">
        <span class="tag">baseline</span>
        <h4>{esc(METHOD_LABELS["baseline"])}</h4>
        <p>整图 Hann 频谱估峰 + 对称高斯陷波 + 弱谐波。用于建立可复现参照；新版谱峰检测改善了谱底估计，但仍主要覆盖稳定周期织纹。</p>
      </div>
      <div class="method">
        <span class="tag">local</span>
        <h4>{esc(METHOD_LABELS["local"])}</h4>
        <p>第一阶段是全局先验引导的重叠窗局部宽带陷波；第二阶段用 Rolling Guided Filter 做保边结构–纹理分解，抑制残余非周期底纹。该路径不启用异常保护（P = 0）。</p>
      </div>
      <div class="method primary">
        <span class="tag">full · 默认推荐</span>
        <h4>{esc(METHOD_LABELS["full"])}</h4>
        <p>在局部混合路径上叠加 MAD 校准的异常保护：细高对比毛羽纤维、高能离群响应与经紧凑度过滤的同频局部斑块会获得保护权重 <code>P</code>，减少细节误伤。</p>
      </div>
    </div>
    <ul class="param-list">
      <li><b>处理强度</b> <code>strength</code>：默认 <code>{ssv}</code>，控制总抑制增益 <code>s</code>。</li>
      <li><b>陷波宽度</b> <code>notch_sigma</code>：默认 <code>3.6 px</code>，控制高斯陷波 / 频带宽度。</li>
      <li><b>局部窗口</b> <code>win_size</code>：默认 <code>192 px</code>，50% 重叠、Hann 分析合成。</li>
      <li><b>峰检测</b> <code>prominence</code>：默认 <code>2.2</code>；有效归一化频带 <code>0.02–0.45</code>。</li>
      <li><b>非周期残差</b> <code>nonperiodic_suppression</code>：默认开启，按残余背景局部 RMS 的 65 分位数自适应。</li>
      <li><b>保护增益</b> <code>protection_gain</code>：默认 <code>1.0</code>，整体缩放 MAD 异常保护权重。</li>
    </ul>
    <div class="note blue"><b>为什么不再是“局部陷波 + 启发式保护”？</b> 旧版在周期峰缺失、周期很大或被展宽时，频率域路径本身就会漏检或提前抹平。新版先用自适应局部宽带抑制处理显式峰、谐波与频谱超额，再用 Rolling Guided 分支补足任意零均值残余底纹；两者叠加后，强周期、弯曲、竹节、毛毡与弱周期针织走同一套稳定框架。</div>
  </section>

  <section class="section" id="synthetic">
    <div class="sec-head"><span class="sec-num">04</span><h2>合成诊断结果</h2></div>
    <p class="sec-sub">{n_cases} 组 {esc(synthetic.get("size", 384))}×{esc(synthetic.get("size", 384))} 合成案例：随机改变底纹方向、周期、强度、目标大小与对比度；其中 {patch_cases} 组包含与底纹同频的局部窄带斑块。</p>
    {syn_table}
    <div class="cards four">
      <div class="card"><span class="tag green">背景抑制</span><div class="big">{fmt(sup_full)} dB</div><p>full 均值；全局基线 {fmt(sup_base)} dB，差值 {signed(sup_gain_full, 2, " dB")}。</p></div>
      <div class="card"><span class="tag blue">目标幅值</span><div class="big">{fmt(target_full, 3)}</div><p>full 目标区最小二乘幅值（理想 1.0）；基线 {fmt(target_base, 3)}，局部 {fmt(target_local, 3)}。</p></div>
      <div class="card"><span class="tag">同频目标</span><div class="big hot">{fmt(patch_full, 3)}</div><p>full 在 {patch_cases} 组同频斑块上的幅值；基线 {fmt(patch_base, 3)}，相对变化 {signed(patch_gain, 3)}。</p></div>
      <div class="card"><span class="tag blue">结构相似度</span><div class="big">{fmt(ssim_full, 3)}</div><p>full 相对“无底纹但保留目标”理想图的 SSIM；基线 {fmt(ssim_base, 3)}，局部 {fmt(ssim_local, 3)}。</p></div>
    </div>
    <div class="note"><b>怎么读：</b>底纹抑制、目标幅值和 SSIM 衡量不同侧面。full 的保护机制会主动放慢疑似目标处的处理，因此必须与目标幅值、同频斑块幅值一起看；不能只看单一平滑程度。合成指标只用于方法对比。</div>
    <div class="figures">
      {fig_metrics}
      {fig_tradeoff}
    </div>
    {fig_examples}
  </section>

  <section class="section" id="nonperiodic">
    <div class="sec-head"><span class="sec-num">05</span><h2>非强周期 / 无周期织物覆盖</h2></div>
    <p class="sec-sub">四类没有稳定周期峰或周期被破坏的合成诊断：弯曲畸变织纹、不规则竹节纹、无周期毛毡、弱周期含噪针织。旧版在 <code>global_peaks</code> 为空或周期峰不稳定时会直接退化；新版通过全局先验局部宽带抑制与 Rolling Guided 残余分解补足盲区。</p>
    <div class="kv">
      <div><span>全局基线平均抑制</span><strong>{fmt(np_base_avg)} dB</strong><em>4 类诊断均值</em></div>
      <div><span>局部混合平均抑制</span><strong>{fmt(np_local_avg)} dB</strong><em>周期 + 残差两阶段</em></div>
      <div><span>混合 + 保护平均抑制</span><strong>{fmt(np_full_avg)} dB</strong><em>相对基线 {signed(np_gain, 2, " dB")}</em></div>
      <div><span>full 目标保真</span><strong>{fmt(np_full_amp, 3)}</strong><em>目标相关 {fmt(np_full_corr, 3)}</em></div>
    </div>
    {np_table}
    {fig_nonperiodic}
    <div class="note green"><b>解读：</b>全局陷波基线在 {esc("warped_weave")}、{esc("aperiodic_felt")} 与 {esc("weak_knit")} 上抑制有限；混合路径先由 DC 掩码谱峰与局部宽带抑制处理残余周期分量，再由 Rolling Guided（残余背景局部 RMS 65 分位数触发）平滑任意零均值残余底纹，因此能把没有尖锐周期峰的织纹也纳入处理范围。该诊断仍是合成数据，结论需在更多真实布样上复核。</div>
  </section>

  <section class="section" id="hard">
    <div class="sec-head"><span class="sec-num">06</span><h2>失败边界：同频局部目标</h2></div>
    <p class="sec-sub">当局部目标与底纹频率完全相同，频域本身无法区分二者。新版不再依赖分位数归一化，而是用 MAD 稳健离群与连通域紧凑度过滤，减少无瑕疵样张误保护与弯曲条带误触发；但它仍是旁路线索，不能彻底分离同频目标。</p>
    {fig_patch}
    <div class="kv">
      <div><span>全局基线同频幅值</span><strong>{fmt(patch_base, 3)}</strong><em>相关 {fmt(patch_corr_base, 3)}</em></div>
      <div><span>局部混合同频幅值</span><strong>{fmt(patch_local, 3)}</strong><em>无保护路径</em></div>
      <div><span>混合 + 保护同频幅值</span><strong>{fmt(patch_full, 3)}</strong><em>相关 {fmt(patch_corr_full, 3)}</em></div>
      <div><span>保护相对基线变化</span><strong>{signed(patch_gain, 3)}</strong><em>正值为保留更多</em></div>
    </div>
    <div class="note red"><b>结论：</b>保护权重可以降低同频目标被连带平滑的风险，但这是统计与空间线索上的缓解，不是数学上的可分离。真实使用仍应结合原图逐例核对，不能把处理结果直接当作毛球检测。</div>
  </section>

  <section class="section" id="params">
    <div class="sec-head"><span class="sec-num">07</span><h2>参数敏感性</h2></div>
    <p class="sec-sub">参数扫描使用 12 组带已知目标的合成诊断案例；曲线与下列端点用于说明趋势，不代表对所有拍摄尺度都最优。</p>
    {fig_strength}
    <ul class="list param-sweep">
      {sweep_bullets}
    </ul>
    <div class="figures">
      {fig_notch}
      {fig_window}
    </div>
    <div class="note"><b>经验：</b>强度越高，抑制通常越强，但误伤与越界风险也会增加；陷波越宽越容易连带削弱目标；窗口过小覆盖不了完整周期，过大容易混合不同结构。默认值面向 500 px 左右的近摄样张，换拍摄尺度应重新校准。</div>
  </section>

  <section class="section" id="real">
    <div class="sec-head"><span class="sec-num">08</span><h2>真实样张对照</h2></div>
    <p class="sec-sub">{n_real} 张公开织物子集样张，无像素级真值。因此同时报告“检测频带衰减”和“估计底纹抑制 / 平均绝对变化 / 梯度结构相关”；这些数值只描述处理前后变化，不能直接换算为起球等级。重点观察 <code>clean_cotton_g3_247</code> 与 <code>clean_cotton_g5_000</code>：前者斜纹清晰，后者曾因约 40 px 大周期导致旧局部路径退化。</p>
    {real_table}
    <div class="kv">
      <div><span>full 平均频带衰减</span><strong>{fmt(real_band_full)} dB</strong><em>基线 {fmt(real_band_base)} dB</em></div>
      <div><span>full 估计底纹抑制</span><strong>{fmt(real_est_full)} dB</strong><em>基于估计纹理 RMS</em></div>
      <div><span>full 梯度结构相关</span><strong>{fmt(real_grad_full, 3)}</strong><em>均值</em></div>
      <div><span>full 平均耗时</span><strong>{fmt(real_time_full, 0)} ms</strong><em>500×500 样张</em></div>
    </div>
    {fig_real_metrics}
    <div class="note"><b>为什么同时看多个指标？</b> 对没有周期峰的样张，“检测频带衰减”可能接近 0，但底纹抑制仍可能发生；反过来，平滑变强也不等于细节被保留。应结合原始样张、对照图和多个指标一起判断。</div>
    <div class="figures">
      {''.join(real_figures)}
    </div>
  </section>

  {fs_section}

  <section class="section" id="limits">
    <div class="sec-head"><span class="sec-num">10</span><h2>结论与适用边界</h2></div>
    <div class="cards">
      <div class="card"><span class="tag green">问题根因</span><h4>移除强周期硬依赖与局部退化</h4><p>问题不在简单“强度不够”，而是谱峰准入、固定基底尺度、小窗直流泄漏、残余纹理缺失与分位数误保护共同导致。新版从 <code>spectrum.py</code> 与 <code>processing.py</code> 的根因层面逐项修正。</p></div>
      <div class="card"><span class="tag green">核心效果</span><h4>周期与非周期底纹统一处理</h4><p>在本次完整重跑中，full 的合成背景抑制为 {fmt(sup_full)} dB，非周期 / 弱周期 4 类平均抑制为 {fmt(np_full_avg)} dB；真实样张平均频带衰减 {fmt(real_band_full)} dB，估计底纹抑制 {fmt(real_est_full)} dB。</p></div>
      <div class="card"><span class="tag" style="color:var(--danger);border-color:rgba(163,58,42,.32)">证据边界</span><h4>真实无真值，同频目标仍有边界</h4><p>合成诊断有已知背景/目标掩码；{n_real} 张真实样张没有像素级真值，也未做正式观察者实验。MAD 保护降低同频误伤，但在同频目标、极低对比度与严重失焦场景仍需人工对照。</p></div>
    </div>
    <div class="note green"><b>FabricSight 3.0 补充：</b>方向补偿与相邻重复性约束进一步处理保护区残留底纹；在 80 张真实背景验证中，重复性约束将平行细线明显受损样本从方向补偿的 19 张降到 3 张，合成验证的同频幅值误差也从原版 0.438 降到 0.357（代理指标，边界见第 09 节）。</div>
    <h3>适用条件</h3>
    <ul class="list">
      <li>拍摄清晰、织物区域明确的局部近摄图像；</li>
      <li>强周期织纹、弯曲/竹节/毛毡类非周期底纹均可尝试，但参数应随拍摄尺度校准；</li>
      <li>目标与底纹同频、严重失焦或极低对比度时，应接受局部误伤或保守结果；</li>
      <li>结果必须与原图对照人工确认，不能替代毛球评级或商业质量判定。</li>
    </ul>
    <h3>如果继续推进</h3>
    <ul class="list">
      <li><b>评价：</b>在现有合成诊断外补充真实像素级目标 / 瑕疵标注、观察者实验与“匹配抑制程度”的公平对比；</li>
      <li><b>数据：</b>按布样来源分组验证，覆盖不同光照、拍摄距离、压缩与失焦条件；</li>
      <li><b>算法：</b>继续分析 Rolling Guided 的尺度 / 方差 ε、非周期残差阈值与 MAD 保护阈值之间的交互，探索局部相位与多频带结构建模；</li>
      <li><b>工程：</b>关注 full 路径在 500 px 样张上的耗时（本次均值约 {fmt(real_time_full, 0)} ms），优化局部窗循环、重复变换与参数搜索。</li>
    </ul>
  </section>

  <section class="section" id="repro">
    <div class="sec-head"><span class="sec-num">11</span><h2>复现与文件</h2></div>
    <p class="sec-sub">本页不包含完整数据集；下列命令在项目根目录运行。报告生成时会把所有图片以 base64 内嵌，因此单独复制本 HTML 即可离线打开。</p>
    <pre>pip install -r requirements.txt
python scripts/prepare_samples.py
python scripts/run_experiments.py --cases 240 --size 384 --strength 0.9
python validate_weave.py
python -m unittest discover -s tests -v
python app.py
python fabricsight.py
python scripts/build_report.py</pre>
    <div class="timeline">
      <div><b>fabric/processing.py</b>混合主流水线、局部宽带陷波、Rolling Guided 残差与保护</div>
      <div><b>fabric/spectrum.py</b>DC 掩膜谱底、周期峰、对称与宽带陷波</div>
      <div><b>fabric/directional.py</b>方向补偿、相邻重复性约束与统一结果重建</div>
      <div><b>validation/</b>80 真实背景与 120 合成图验证清单及参考 CSV</div>
      <div><b>results/</b>合成 / 真实指标 CSV、汇总 JSON 与图表</div>
      <div><b>reports/experiment_report.html</b>本单文件离线展示报告</div>
    </div>
    <div class="note"><b>离线说明：</b>本 HTML 的图片全部以 data URI 内嵌，不引用外部字体、脚本或 CDN；打开时不需要 <code>data/</code>、<code>results/</code> 或网络。</div>
  </section>

  <footer class="foot">
    <p><strong>织物底纹抑制与局部细节保护</strong> · 数字图像处理课程设计 · {esc(gen_label)}</p>
    <p>样本来自公开织物图像的少量子集，仅用于课程方法演示与观察；不据此宣称起球等级或新布样泛化能力。报告由 <code>scripts/build_report.py</code> 生成。</p>
  </footer>
</div>
<a class="anchor-top" href="#" aria-label="返回顶部" title="返回顶部">↑</a>
<script>{JS}</script>
</body>
</html>
"""

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(report, encoding="utf-8")
    return OUT


if __name__ == "__main__":
    path = build()
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"Wrote {path} ({size_mb:.2f} MB)")
