"""Build a single-file, fully offline experiment report.

All figures are embedded as base64 data URIs; no dataset or external asset is
required to open the generated HTML. Run from the project root:

    python scripts/build_report.py
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "reports" / "experiment_report.html"
SAMPLES_INDEX = ROOT / "data" / "samples" / "index.json"

METHOD_LABELS = {
    "baseline": "全局陷波基线",
    "local": "局部自适应",
    "full": "局部 + 细节保护",
}
GROUP_LABELS = {
    "Clean Cotton Blend": "棉混纺 · Clean",
    "Clean Wool Fabric": "羊毛 · Clean",
    "Noise Cotton Blend": "棉混纺 · Noise",
    "Noise Wool Fabric": "羊毛 · Noise",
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


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def data_uri(path: Path, max_width: int = 1600, quality: int = 86, prefer_jpeg: bool = True) -> str:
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
  --gold:#b9862f; --danger:#a33a2a;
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
    radial-gradient(1100px 520px at 82% -8%,rgba(162,79,45,.07),transparent 62%),
    radial-gradient(900px 480px at -6% 24%,rgba(47,93,70,.055),transparent 58%),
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
  position:sticky;top:0;z-index:9;background:rgba(243,240,232,.86);backdrop-filter:blur(12px);
  border-bottom:1px solid rgba(201,192,173,.55);
}
.topbar-in{max-width:1180px;margin:0 auto;padding:10px 28px;display:flex;align-items:center;justify-content:space-between;gap:14px}
.brandline{display:flex;align-items:center;gap:10px;min-width:0}
.brandline b{font-size:12px;letter-spacing:.08em;white-space:nowrap}
.brandline span{color:var(--faint);font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
nav{display:flex;gap:2px;flex-wrap:wrap;justify-content:flex-end}
nav a{color:var(--muted);font-size:11.5px;font-weight:650;padding:5px 8px;border-radius:6px;white-space:nowrap}
nav a:hover{background:var(--panel2);color:var(--ink);text-decoration:none}
.btn{
  border:1px solid var(--line2);background:var(--panel);color:var(--soft);
  border-radius:8px;padding:7px 11px;font-size:11.5px;font-weight:650;cursor:pointer;
}
.btn:hover{border-color:var(--soft)}
.hero{padding:58px 0 30px;border-bottom:1px solid var(--line)}
.eyebrow{color:var(--accent);font-size:11px;font-weight:750;letter-spacing:.2em;text-transform:uppercase}
h1{font-family:var(--serif);font-weight:600;font-size:clamp(30px,4.4vw,54px);line-height:1.14;margin:12px 0 12px;letter-spacing:.01em}
h1 em{font-style:normal;color:var(--accent)}
.lead{max-width:850px;color:var(--soft);font-size:16px;margin:0 0 18px}
.hero-meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
.pill{border:1px solid var(--line);background:rgba(252,250,245,.7);border-radius:999px;padding:5px 10px;font-size:11px;color:var(--muted)}
.pill b{color:var(--ink)}
.hero-grid{display:grid;grid-template-columns:1.55fr 1fr;gap:24px;align-items:end;margin-top:28px}
.stat-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:9px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:12px 13px;box-shadow:var(--shadow)}
.stat span{display:block;color:var(--faint);font-size:10px;letter-spacing:.04em}
.stat strong{display:block;font-family:var(--mono);font-size:22px;font-weight:600;margin-top:1px}
.stat small{color:var(--faint);font-size:10px}
.stat.hot strong{color:var(--accent)}
.stat.good strong{color:var(--accent2)}
.section{padding:44px 0 8px;border-bottom:1px solid var(--line)}
.section:last-of-type{border-bottom:0}
.sec-head{display:flex;align-items:baseline;gap:12px;margin-bottom:8px}
.sec-num{font-family:var(--mono);color:var(--accent);font-size:11px;letter-spacing:.08em}
h2{font-family:var(--serif);font-weight:600;font-size:29px;margin:0;letter-spacing:.01em}
.sec-sub{color:var(--muted);font-size:13px;margin:0 0 20px;max-width:900px}
h3{font-size:15px;margin:22px 0 8px}
p{margin:0 0 11px}
.muted{color:var(--muted)}
.small{font-size:12px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:11px;margin:18px 0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:15px 16px}
.card h4{margin:0 0 5px;font-size:13px}
.card p{margin:0;color:var(--muted);font-size:12px;line-height:1.6}
.card .tag{display:inline-block;font-family:var(--mono);font-size:9.5px;color:var(--accent);border:1px solid rgba(162,79,45,.32);border-radius:999px;padding:1px 6px;margin-bottom:6px}
.formula{
  margin:18px 0;padding:18px 20px;border-radius:12px;background:#1d231d;color:#f1e8d4;
  font-family:var(--mono);font-size:clamp(15px,2.2vw,22px);text-align:center;letter-spacing:.02em;
}
.formula small{display:block;color:#b9c0b3;font-family:var(--sans);font-size:11px;letter-spacing:.03em;margin-top:7px}
.flow{display:grid;grid-template-columns:repeat(5,1fr);gap:7px;margin:18px 0}
.flow div{position:relative;background:var(--panel2);border:1px solid var(--line);border-radius:9px;padding:10px 11px;font-size:11px;color:var(--soft);line-height:1.45}
.flow div:not(:last-child)::after{content:"→";position:absolute;right:-8px;top:50%;transform:translateY(-50%);color:var(--line2);font-size:12px;z-index:2}
.flow b{display:block;font-size:11.5px;color:var(--ink);margin-bottom:2px}
.note{border-left:3px solid var(--gold);background:#faf2dc;border-radius:4px 10px 10px 4px;padding:11px 14px;color:#6b521c;font-size:12px;line-height:1.6;margin:14px 0}
.note.green{border-left-color:var(--accent2);background:#e9f0ea;color:#2c4b3b}
.note.red{border-left-color:var(--danger);background:#f7e5df;color:#7c3124}
.table-wrap{border:1px solid var(--line);border-radius:11px;overflow:auto;margin:15px 0;background:var(--panel)}
table{width:100%;border-collapse:collapse;font-size:11.5px;min-width:620px}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{background:var(--panel2);color:var(--faint);font-size:9.5px;letter-spacing:.04em;font-weight:700}
td{font-family:var(--mono);color:var(--soft)}
td.name{font-family:var(--sans);font-weight:650;color:var(--ink)}
tr:last-child td{border-bottom:0}
.best{color:var(--accent2);font-weight:700}
.warn{color:var(--danger)}
.bar{display:inline-block;height:5px;border-radius:99px;background:linear-gradient(90deg,var(--accent2),#6a9b7d);vertical-align:1px;margin-right:5px}
.figures{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:16px 0}
.figure{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden;box-shadow:var(--shadow)}
.figure img{width:100%;height:auto;display:block;background:#141814}
.figure figcaption{padding:9px 11px 11px;display:flex;flex-direction:column;gap:2px}
.figure figcaption strong{font-size:11.5px}
.figure figcaption span{color:var(--faint);font-size:10.5px;line-height:1.5}
.figure.wide{grid-column:1/-1}
.figure.one{grid-column:1/-1}
.figure.half{grid-column:auto}
.kv{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;margin:15px 0}
.kv div{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 11px}
.kv span{display:block;color:var(--faint);font-size:9.5px}
.kv strong{font-family:var(--mono);font-size:17px;color:var(--accent2)}
.kv em{font-style:normal;font-size:9.5px;color:var(--faint)}
.split{display:grid;grid-template-columns:1.15fr .85fr;gap:16px;align-items:start}
.list{margin:0;padding-left:18px;color:var(--soft);font-size:12px}
.list li{margin:5px 0}
.timeline{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:16px 0}
.timeline div{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:11px 12px;font-size:11px;color:var(--muted)}
.timeline b{display:block;color:var(--ink);font-size:11.5px;margin-bottom:2px}
.foot{padding:34px 0 10px;color:var(--faint);font-size:11px}
.foot strong{color:var(--soft)}
code{font-family:var(--mono);font-size:.92em;background:var(--panel2);padding:1px 5px;border-radius:4px}
pre{background:#1d231d;color:#e8e0cd;border-radius:10px;padding:13px 15px;overflow:auto;font-family:var(--mono);font-size:11px;line-height:1.6}
@media (max-width:900px){
  .hero-grid,.split{grid-template-columns:1fr}
  .cards,.figures,.kv{grid-template-columns:1fr 1fr}
  .flow,.timeline{grid-template-columns:1fr 1fr}
  nav{display:none}
}
@media (max-width:620px){
  .wrap{padding:0 16px 44px}
  .topbar-in{padding:9px 16px}
  .cards,.figures,.kv,.stat-grid{grid-template-columns:1fr}
  h1{font-size:30px}
  h2{font-size:23px}
}
@media print{
  body{background:#fff}
  body::before,.topbar,.btn{display:none!important}
  .wrap{max-width:none;padding:0}
  .section{break-inside:avoid;padding-top:24px}
  .figure,.card,.stat,.table-wrap{break-inside:avoid;box-shadow:none}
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
    real_rows = load_csv(RESULTS / "real" / "metrics.csv")

    sample_meta: dict[str, dict] = {}
    if SAMPLES_INDEX.exists():
        for item in load_json(SAMPLES_INDEX).get("samples", []):
            sample_meta[item["id"]] = item

    n_cases = synthetic.get("n_cases", 240)
    n_real = real.get("n_samples", 10)
    strength = synthetic.get("strength", 0.9)
    ssv = fmt(strength, 2)
    gen_at = summary.get("generated_at", "")
    try:
        gen_label = datetime.fromisoformat(gen_at).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        gen_label = gen_at

    patch_base = metric(synthetic, "baseline", "patch_amp")
    patch_local = metric(synthetic, "local", "patch_amp")
    patch_full = metric(synthetic, "full", "patch_amp")
    sup_base = metric(synthetic, "baseline", "bg_suppression_db")
    sup_local = metric(synthetic, "local", "bg_suppression_db")
    sup_full = metric(synthetic, "full", "bg_suppression_db")
    patch_gain = (patch_full - patch_base) if patch_full is not None and patch_base is not None else None
    sup_cost = (sup_full - sup_base) if sup_full is not None and sup_base is not None else None

    # ---- synthetic table -------------------------------------------------
    syn_rows = []
    for method in ("baseline", "local", "full"):
        cls = "best" if method == "full" else ""
        syn_rows.append(
            f"""<tr>
              <td class="name {cls}">{esc(METHOD_LABELS[method])}</td>
              <td>{fmt(metric(synthetic, method, "bg_suppression_db"))}</td>
              <td>{fmt(metric(synthetic, method, "target_amp"), 3)}</td>
              <td>{fmt(metric(synthetic, method, "patch_amp"), 3)}</td>
              <td>{fmt(metric(synthetic, method, "target_corr"), 3)}</td>
              <td>{fmt(metric(synthetic, method, "ssim_out"), 3)}</td>
              <td>{fmt(metric(synthetic, method, "runtime_ms"), 0)}</td>
            </tr>"""
        )
    syn_table = f"""
    <div class="table-wrap">
      <table>
        <thead><tr>
          <th>方法</th><th>底纹抑制 / dB</th><th>目标幅值</th>
          <th>同频目标幅值</th><th>目标相关</th><th>SSIM</th><th>耗时 / ms</th>
        </tr></thead>
        <tbody>{''.join(syn_rows)}</tbody>
      </table>
    </div>"""

    # ---- real per-sample table ------------------------------------------
    by_id: dict[str, dict[str, dict]] = {}
    for row in real_rows:
        by_id.setdefault(row["id"], {})[row["method"]] = row
    real_table_rows = []
    ordered_ids = sorted(
        by_id,
        key=lambda sample_id: float(by_id[sample_id].get("full", {}).get("band_reduction_db", 0) or 0),
        reverse=True,
    )
    max_band = max(
        [float(r.get("band_reduction_db", 0) or 0) for r in real_rows] or [1.0]
    )
    for sample_id in ordered_ids:
        methods = by_id[sample_id]
        full_row = methods.get("full", {})
        base_row = methods.get("baseline", {})
        meta = sample_meta.get(sample_id, {})
        title = meta.get("title", sample_id)
        group = GROUP_LABELS.get(meta.get("group", ""), meta.get("group", ""))
        band = float(full_row.get("band_reduction_db", 0) or 0)
        width = max(4, round(100 * band / max(max_band, 1e-6)))
        real_table_rows.append(
            f"""<tr>
              <td class="name">{esc(title)}<br><span class="small muted">{esc(group)}</span></td>
              <td>{fmt(full_row.get("band_reduction_db"), 2)} dB</td>
              <td><span class="bar" style="width:{width}px"></span>{fmt(full_row.get("gradient_corr"), 3)}</td>
              <td>{fmt(base_row.get("band_reduction_db"), 2)} dB</td>
              <td>{fmt(full_row.get("clipping_pct"), 2)}%</td>
              <td>{fmt(full_row.get("peak_count"), 0)}</td>
            </tr>"""
        )
    real_table = f"""
    <div class="table-wrap">
      <table>
        <thead><tr>
          <th>样张</th><th>保护后频带衰减</th><th>梯度结构相关</th>
          <th>基线频带衰减</th><th>越界像素</th><th>周期峰</th>
        </tr></thead>
        <tbody>{''.join(real_table_rows)}</tbody>
      </table>
    </div>"""

    # ---- selected real comparisons --------------------------------------
    selected = [
        ("clean_cotton_g3_247", "斜纹清晰：保护后仍能明显削弱底纹"),
        ("noise_cotton_g4_124", "粗支纱与长纤维：检查是否误伤细节"),
        ("clean_wool_g3_131", "羊毛交织：保护权重更保守"),
        ("noise_wool_g4_118", "弱周期/毛团：方法趋于保守的失败边界"),
    ]
    real_figures = []
    for sample_id, caption in selected:
        path = RESULTS / "real" / f"{sample_id}_compare.png"
        meta = sample_meta.get(sample_id, {})
        full_row = by_id.get(sample_id, {}).get("full", {})
        base_row = by_id.get(sample_id, {}).get("baseline", {})
        sub = (
            f"{caption}。保护后频带衰减 {fmt(full_row.get('band_reduction_db'), 2)} dB，"
            f"基线 {fmt(base_row.get('band_reduction_db'), 2)} dB；"
            f"周期峰 {fmt(full_row.get('peak_count'), 0)}。"
        )
        block = figure(
            path,
            meta.get("title", sample_id),
            sub,
            max_width=1500,
            cls="one",
        )
        if block:
            real_figures.append(block)

    # ---- main figures ----------------------------------------------------
    fig_metrics = figure(
        RESULTS / "synthetic" / "fig_metrics.png",
        "四类指标对比",
        "背景抑制、目标幅值、同频目标保持与 SSIM；柱高为 240 组均值。",
        max_width=1400,
        cls="wide",
    )
    fig_tradeoff = figure(
        RESULTS / "synthetic" / "fig_tradeoff.png",
        "抑制–保真散点",
        "每个点为一组合成案例；大点为方法均值。右下方向代表更强抑制，上方代表更好保真。",
        max_width=1100,
        cls="wide",
    )
    fig_patch = figure(
        RESULTS / "synthetic" / "fig_patch_case.png",
        "最难案例：与底纹同频的局部目标",
        "红框为人工加入的同频窄带斑块。基线会连带削弱，局部自适应更激进，保护模块减少误伤。",
        max_width=1700,
        cls="wide",
    )
    fig_examples = figure(
        RESULTS / "synthetic" / "fig_examples.png",
        "合成诊断逐例对照",
        "输入、三种方法与理想参考；合成数据含已知背景与目标。",
        max_width=1800,
        cls="wide",
    )
    fig_strength = figure(
        RESULTS / "synthetic" / "fig_strength.png",
        "参数敏感性",
        "强度、陷波宽度、窗口尺寸对底纹抑制与目标幅值的影响。",
        max_width=1500,
        cls="wide",
    )
    fig_notch = figure(
        RESULTS / "synthetic" / "fig_notch.png",
        "陷波宽度扫描",
        "陷波越宽，底纹抑制越强，但目标幅值下降；需要在两者之间取舍。",
        max_width=800,
        cls="half",
    )
    fig_window = figure(
        RESULTS / "synthetic" / "fig_window.png",
        "局部窗口扫描",
        "窗口过小无法覆盖完整周期，过大容易混合不同结构；默认值在 500 px 样张上校准。",
        max_width=800,
        cls="half",
    )

    report = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta name="generator" content="scripts/build_report.py" />
<title>织物底纹抑制与局部细节保护 · 实验报告</title>
<style>{CSS}</style>
</head>
<body>
<div class="topbar">
  <div class="topbar-in">
    <div class="brandline"><b>实验报告</b><span>织物底纹抑制与局部细节保护</span></div>
    <nav>
      <a href="#problem">问题</a>
      <a href="#method">方法</a>
      <a href="#synthetic">合成结果</a>
      <a href="#hard">同频目标</a>
      <a href="#params">参数</a>
      <a href="#real">真实样张</a>
      <a href="#limits">结论</a>
      <a href="#repro">复现</a>
      <button class="btn" data-print type="button" style="margin-left:6px">打印 / PDF</button>
    </nav>
  </div>
</div>

<div class="wrap">
  <header class="hero">
    <div class="eyebrow">数字图像处理 · 课程设计 · 离线实验报告</div>
    <h1>织物底纹抑制<span style="color:var(--accent);font-weight:400"> / </span>局部细节保护</h1>
    <p class="lead">面向起毛起球观察的局部近摄图像辅助处理：削弱规则编织底纹，同时尽量保留毛团、绒毛与散乱纤维。报告汇总 {n_cases} 组合成诊断与 {n_real} 张真实样张的基线、消融与参数实验。</p>
    <div class="hero-meta">
      <span class="pill">单文件离线报告 · 图片已内嵌</span>
      <span class="pill">生成于 <b>{esc(gen_label)}</b></span>
      <span class="pill">合成 <b>{n_cases}</b> 组 · 强度 <b>{ssv}</b></span>
      <span class="pill">真实 <b>{n_real}</b> 张</span>
      <span class="pill">不包含完整数据集</span>
    </div>
    <div class="hero-grid">
      <div>
        <h3 style="margin-top:0">一句话结论</h3>
        <p class="muted">保护模块不是全面碾压基线，而是用少量底纹抑制换取同频目标保真：合成同频目标幅值 <b>{fmt(patch_base, 3)} → {fmt(patch_full, 3)}</b>，代价约 <b>{fmt(abs(sup_cost), 2) if sup_cost is not None else '—'} dB</b> 的背景抑制。这个取舍正是选题要研究的核心。</p>
        <div class="note red"><b>先明确边界：</b>输出是辅助观察结果，不构成毛球检测、起球等级判定或新布样泛化能力证明。同频目标无法仅凭频率完全分离。</div>
      </div>
      <div class="stat-grid">
        <div class="stat hot"><span>同频目标提升</span><strong>{'+' if (patch_gain or 0) >= 0 else ''}{fmt(patch_gain, 3)}</strong><small>保护 vs 基线</small></div>
        <div class="stat"><span>抑制代价</span><strong>{fmt(sup_cost, 2)} dB</strong><small>保护 vs 基线</small></div>
        <div class="stat good"><span>保护后目标幅值</span><strong>{fmt(metric(synthetic, 'full', 'target_amp'), 3)}</strong><small>理想值 1.0</small></div>
        <div class="stat"><span>合成底纹抑制</span><strong>{fmt(sup_full, 2)} dB</strong><small>保护方法</small></div>
      </div>
    </div>
  </header>

  <section class="section" id="problem">
    <div class="sec-head"><span class="sec-num">01</span><h2>问题定义</h2></div>
    <p class="sec-sub">织物照片中正常编织底纹与局部毛团在频率、尺度、边缘特征上重叠，导致“抑制底纹”和“保留细节”互相牵制。</p>
    <div class="cards">
      <div class="card"><span class="tag">困难 1</span><h4>底纹不是干净正弦</h4><p>真实织纹存在相位漂移、方向变化和宽带能量，单一频率陷波只能去掉一部分。</p></div>
      <div class="card"><span class="tag">困难 2</span><h4>同频目标不可分</h4><p>小型毛团或局部斑块可能落在与底纹相同的频带，频域滤波无法单独保留。</p></div>
      <div class="card"><span class="tag">困难 3</span><h4>评价不能只看“更平滑”</h4><p>必须同时报告背景抑制、目标幅值、形状相关、结构相似度与越界/光晕风险。</p></div>
    </div>
    <div class="note green"><b>项目定位：</b>不是起球分类器，而是一个“可与原图对照”的辅助处理工具；重点是把方法的效果、代价与适用边界说清楚。</div>
  </section>

  <section class="section" id="method">
    <div class="sec-head"><span class="sec-num">02</span><h2>方法</h2></div>
    <p class="sec-sub">处理在 CIELAB 亮度通道进行，保留色度；局部路径使用重叠窗口，保护权重融合多尺度与频带显著性。</p>
    <div class="formula">I<sub>out</sub> = I<sub>in</sub> − s · C · (1 − P) · T
      <small>s 处理强度 · C 局部周期性置信度 · P 细节保护权重 · T 估计周期底纹分量</small>
    </div>
    <div class="flow">
      <div><b>亮度分解</b>LAB L 通道，保留 a/b</div>
      <div><b>周期峰估计</b>Hann 频谱、局部谱底、突出度</div>
      <div><b>陷波 / 局部自适应</b>高斯陷波、重叠窗口、Hann 融合</div>
      <div><b>多尺度保护</b>Haar、中心–周围、频带幅度</div>
      <div><b>重建与检查</b>越界、光晕、接缝、耗时</div>
    </div>
    <div class="split">
      <div>
        <h3>三条消融路径</h3>
        <ul class="list">
          <li><b>全局陷波基线</b>：整图 FFT + 高斯陷波 + 弱谐波，用于建立可复现参照。</li>
          <li><b>局部自适应</b>：重叠窗口独立估计周期峰，置信度插值控制增益。</li>
          <li><b>局部 + 保护</b>：在局部路径上加入残余细节、中心–周围显著性与同频窄带幅度保护。</li>
        </ul>
      </div>
      <div class="note"><b>为什么保护权重不是“高频=绒毛”？</b><br>方法没有把高频直接当作毛球，而是比较“局部能量与其周围”的差异，并结合周期置信度与频带幅度。均匀织纹的内部/周围能量接近，紧凑结构才会突出。</div>
    </div>
  </section>

  <section class="section" id="synthetic">
    <div class="sec-head"><span class="sec-num">03</span><h2>合成诊断结果</h2></div>
    <p class="sec-sub">240 组 384×384 合成案例，随机改变底纹方向、周期、强度，以及目标大小、对比度和频率关系；其中 153 组包含与底纹同频的局部窄带斑块。</p>
    {syn_table}
    <div class="note"><b>怎么读：</b>底纹抑制越高越好；目标幅值、同频目标幅值越接近 1 越好；SSIM 相对“无底纹但保留目标”的理想图计算。保护方法的 SSIM 低于局部路径，部分原因是它刻意少抑制，残留底纹会拉低 SSIM，因此不能只看单一指标。</div>
    <div class="figures">
      {fig_metrics}
      {fig_tradeoff}
    </div>
    <div class="kv">
      <div><span>基线同频目标</span><strong>{fmt(patch_base, 3)}</strong><em>240 组中 153 组有同频目标</em></div>
      <div><span>局部自适应</span><strong>{fmt(patch_local, 3)}</strong><em>更激进，误伤更明显</em></div>
      <div><span>局部 + 保护</span><strong>{fmt(patch_full, 3)}</strong><em>用抑制换保真</em></div>
      <div><span>保护提升</span><strong>+{fmt(patch_gain, 3)}</strong><em>相对基线</em></div>
    </div>
    {fig_examples}
  </section>

  <section class="section" id="hard">
    <div class="sec-head"><span class="sec-num">04</span><h2>失败分析：同频目标</h2></div>
    <p class="sec-sub">当局部目标与底纹完全同频时，频率域无法区分。项目把这类案例单独加入合成数据，作为“不可完全解决”的边界，而不是隐藏失败。</p>
    {fig_patch}
    <div class="note red"><b>结论：</b>保护模块只能利用空间紧凑性等旁路线索减少误伤，不能把同频目标与底纹彻底分离。真实照片中应结合原图逐例核对，不能把处理结果直接当作毛球检测。</div>
  </section>

  <section class="section" id="params">
    <div class="sec-head"><span class="sec-num">05</span><h2>参数敏感性</h2></div>
    <p class="sec-sub">参数扫描使用 12 组合成案例，观察强度、陷波宽度、局部窗口对抑制与保真的影响。</p>
    {fig_strength}
    <div class="figures">
      {fig_notch}
      {fig_window}
    </div>
    <div class="note"><b>经验：</b>强度越高，抑制越强但误伤风险越高；陷波越宽，越容易连带削弱目标；窗口过小无法覆盖完整周期，过大容易混合不同结构。默认值用于 500 px 样张，换拍摄尺度应重新校准。</div>
  </section>

  <section class="section" id="real">
    <div class="sec-head"><span class="sec-num">06</span><h2>真实样张</h2></div>
    <p class="sec-sub">10 张公开数据子集，无像素级真值，因此只报告频带能量衰减、梯度结构相关、越界比例与耗时；不据此宣称起球等级或泛化能力。</p>
    {real_table}
    <div class="note"><b>为什么平均抑制不高？</b>子集包含弱周期、失焦与几乎无织纹的样张，方法会自动保守处理。强周期样张（如斜纹清晰的棉混纺）可达到约 3–4 dB 的可见抑制；逐例结果更能说明适用条件。</div>
    <div class="figures">
      {''.join(real_figures)}
    </div>
  </section>

  <section class="section" id="limits">
    <div class="sec-head"><span class="sec-num">07</span><h2>结论与适用边界</h2></div>
    <div class="cards">
      <div class="card"><span class="tag">达成</span><h4>工程闭环</h4><p>方法、240 组合成实验、10 张真实对照、网页演示、导出与说明文档均已完成。</p></div>
      <div class="card"><span class="tag">有条件达成</span><h4>方法效果</h4><p>保护模块减少同频误伤，但以底纹抑制和 SSIM 为代价；不是全面优于基线。</p></div>
      <div class="card"><span class="tag">未完成</span><h4>观察者实验</h4><p>尚无正式观察者漏看/误认统计，真实部分只能作为探索性证据。</p></div>
    </div>
    <h3>适用条件</h3>
    <ul class="list">
      <li>拍摄清晰、织物区域明确的局部近摄照片；</li>
      <li>织纹方向与周期相对稳定时效果更明显；</li>
      <li>弱周期、底纹弯曲、目标与底纹同频、清晰度不足时应接受保守或失败结果；</li>
      <li>结果必须与原图对照人工确认，不能替代起球评级。</li>
    </ul>
    <h3>如果继续改进</h3>
    <ul class="list">
      <li><b>评价：</b>做“匹配抑制程度”的对比，把 full 的强度调到与 baseline 相同抑制后再比较目标保真；</li>
      <li><b>数据：</b>补充同布样配对真值、像素级毛球/绒毛标注、清晰微距与观察者实验；</li>
      <li><b>算法：</b>用频谱脊检测、各向异性陷波、局部相位解调或结构–纹理分解替代单一窄带陷波；</li>
      <li><b>表现：</b>把“失败边界”和“取舍”作为主叙事，而不是强行宣称显著优于基线。</li>
    </ul>
    <div class="note green"><b>课设定位：</b>项目完成了可运行方法、消融实验与网页演示，适合作为数字图像处理课程设计；若追求“优秀”，优先补评价设计与真实观察实验，而不是继续堆界面或盲调参数。</div>
  </section>

  <section class="section" id="repro">
    <div class="sec-head"><span class="sec-num">08</span><h2>复现与文件</h2></div>
    <p class="sec-sub">本页不包含完整数据集；原始样张需按 README 从公开 zip 抽取。以下命令在项目根目录运行。</p>
    <pre>pip install -r requirements.txt
python scripts/prepare_samples.py
python scripts/run_experiments.py --cases 240 --size 384 --strength 0.9
python app.py
python scripts/build_report.py</pre>
    <div class="timeline">
      <div><b>data/samples</b>10 张公开子集与来源记录</div>
      <div><b>results/synthetic</b>指标 CSV、汇总 JSON、图表</div>
      <div><b>results/real</b>真实样张逐例结果与对照图</div>
      <div><b>app.py / static</b>本地网页演示与导出</div>
    </div>
    <div class="note"><b>离线说明：</b>本 HTML 的图片全部以 base64 内嵌，打开时不需要网络、不需要数据目录，也不依赖外部字体或 CDN。</div>
  </section>

  <footer class="foot">
    <p><strong>织物底纹抑制与局部细节保护</strong> · 数字图像处理课程设计 · {esc(gen_label)}</p>
    <p>样本来自公开织物图像的少量子集，仅用于课程方法演示与观察；不据此宣称起球等级或新布样泛化能力。报告由 <code>scripts/build_report.py</code> 生成。</p>
  </footer>
</div>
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
