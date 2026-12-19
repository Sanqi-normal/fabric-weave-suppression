"""Experiment runners: synthetic benchmark, parameter sweeps and real cases."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .imageio import load_rgb, save_rgb
from .metrics import real_image_metrics, synthetic_metrics
from .processing import ProcessParams, process_image
from .synthetic import make_case, make_nonperiodic_case

ROOT = Path(__file__).resolve().parents[1]

METHODS = [
    ("baseline", "Global notch"),
    ("local", "Local hybrid"),
    ("full", "Hybrid + protection"),
]
COLORS = {"baseline": "#c25a3a", "local": "#3f7f8f", "full": "#2f5d46"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def _agg(values: list[float]) -> dict:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "count": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "count": int(arr.size),
    }


def _save_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run_synthetic(
    out_dir: str | Path,
    n_cases: int = 240,
    size: int = 384,
    strength: float = 0.9,
    overwrite_showcase: bool = True,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for i in range(n_cases):
        seed = 5000 + i
        case = make_case(seed, size=size)
        for method, label in METHODS:
            params = ProcessParams(method=method, strength=strength)
            result = process_image(case.composite, params, analysis=False)
            metrics = synthetic_metrics(case, case.composite, result.rgb)
            rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "label": label,
                    **metrics,
                    "clipping_pct": result.stats["clipping_pct"],
                    "runtime_ms": result.stats["timing_ms"]["total"],
                    "peak_count": result.stats["peak_count"],
                    **{f"meta_{k}": v for k, v in case.meta.items() if isinstance(v, (int, float))},
                }
            )
        if (i + 1) % 40 == 0:
            print(f"  synthetic {i + 1}/{n_cases}", flush=True)

    _save_csv(out / "metrics.csv", rows)

    by_method: dict[str, list[dict]] = {m: [] for m, _ in METHODS}
    for row in rows:
        by_method[row["method"]].append(row)

    keys = [
        "bg_suppression_db",
        "bg_suppression",
        "target_amp",
        "target_corr",
        "patch_amp",
        "patch_corr",
        "target_rmse",
        "psnr_out",
        "psnr_in",
        "ssim_out",
        "ssim_in",
        "clipping_pct",
        "runtime_ms",
        "peak_count",
    ]
    summary_methods = {}
    for method, label in METHODS:
        mrows = by_method[method]
        summary_methods[method] = {
            "label": label,
            "metrics": {k: _agg([r[k] for r in mrows]) for k in keys},
        }

    # Paired comparisons per case.
    by_seed: dict[int, dict[str, dict]] = {}
    for row in rows:
        by_seed.setdefault(row["seed"], {})[row["method"]] = row
    paired = {}
    for other in ("local", "full"):
        diffs_amp, diffs_patch, diffs_sup, diffs_ssim, wins = [], [], [], [], []
        for seed, group in by_seed.items():
            b, o = group["baseline"], group[other]
            diffs_amp.append(o["target_amp"] - b["target_amp"])
            if np.isfinite(o["patch_amp"]) and np.isfinite(b["patch_amp"]):
                diffs_patch.append(o["patch_amp"] - b["patch_amp"])
            diffs_sup.append(o["bg_suppression_db"] - b["bg_suppression_db"])
            diffs_ssim.append(o["ssim_out"] - b["ssim_out"])
            wins.append(
                float(
                    (o["target_amp"] >= b["target_amp"] - 0.01)
                    and (o["bg_suppression_db"] >= b["bg_suppression_db"] - 0.1)
                )
            )
        paired[other] = {
            "vs": "baseline",
            "target_amp_diff": _agg(diffs_amp),
            "patch_amp_diff": _agg(diffs_patch),
            "bg_suppression_db_diff": _agg(diffs_sup),
            "ssim_diff": _agg(diffs_ssim),
            "both_not_worse_rate": float(np.mean(wins)),
        }

    # Example montages: choose seeds with a range of target coverage.
    example_ids = [0, min(60, n_cases - 1), min(140, n_cases - 1)]
    example_cases = {idx: make_case(5000 + idx, size=size) for idx in example_ids}
    _plot_examples(out, example_cases, example_ids, strength)
    patch_candidates = [make_case(5000 + i, size=size) for i in range(min(60, n_cases))]
    patch_case = max(patch_candidates, key=lambda c: float(c.patch_mask.mean()))
    _plot_patch_example(out, patch_case, strength)

    _plot_metric_bars(out, summary_methods)
    _plot_tradeoff(out, rows)

    sweep = _run_parameter_sweep(out, strength)
    nonperiodic = run_nonperiodic_cases(out, strength=strength, size=384, seed=101)

    if overwrite_showcase:
        from .synthetic import save_showcase

        save_showcase(ROOT / "data" / "synthetic", n=6, size=384)

    summary = {
        "n_cases": n_cases,
        "size": size,
        "strength": strength,
        "methods": summary_methods,
        "paired": paired,
        "sweep": sweep,
        "nonperiodic": nonperiodic,
        "figures": {
            "bars": "results/synthetic/fig_metrics.png",
            "tradeoff": "results/synthetic/fig_tradeoff.png",
            "examples": "results/synthetic/fig_examples.png",
            "patch_case": "results/synthetic/fig_patch_case.png",
            "strength": "results/synthetic/fig_strength.png",
            "notch": "results/synthetic/fig_notch.png",
            "window": "results/synthetic/fig_window.png",
            "nonperiodic": "results/synthetic/fig_nonperiodic_cases.png",
        },
        "notes": (
            "合成案例含已知背景与目标；背景抑制用背景区相对清洁参考的 RMSE 衰减衡量，"
            "目标保真用目标分量幅值 alpha 与相关系数衡量。结果仅用于方法对比。"
        ),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def _plot_metric_bars(out: Path, summary_methods: dict) -> None:
    labels = [summary_methods[m]["label"] for m, _ in METHODS]
    colors = [COLORS[m] for m, _ in METHODS]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    axes = axes.ravel()
    specs = [
        ("bg_suppression_db", "Background suppression (dB)"),
        ("target_amp", "Target amplitude retention"),
        ("patch_amp", "Same-frequency patch retention"),
        ("ssim_out", "SSIM vs ideal"),
    ]
    for ax, (key, title) in zip(axes, specs):
        means = [summary_methods[m]["metrics"][key]["mean"] for m, _ in METHODS]
        stds = [summary_methods[m]["metrics"][key]["std"] for m, _ in METHODS]
        ax.bar(labels, means, yerr=stds, color=colors, alpha=0.88, capsize=4, width=0.62)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=12)
        for i, v in enumerate(means):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_metrics.png", dpi=150)
    plt.close(fig)


def _plot_tradeoff(out: Path, rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for method, label in METHODS:
        pts = [
            (r["bg_suppression_db"], r["target_amp"])
            for r in rows
            if r["method"] == method
        ]
        arr = np.asarray(pts)
        ax.scatter(
            arr[:, 0], arr[:, 1], s=12, alpha=0.35, color=COLORS[method], label=label
        )
        ax.scatter(
            [arr[:, 0].mean()],
            [arr[:, 1].mean()],
            s=95,
            color=COLORS[method],
            edgecolor="white",
            linewidth=1.2,
            zorder=5,
        )
    ax.axhline(1.0, color="#777", lw=1, ls="--", label="ideal target amplitude")
    ax.set_xlabel("Background suppression (dB)")
    ax.set_ylabel("Target amplitude retention")
    ax.set_title("Suppression–fidelity trade-off (240 synthetic cases)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_tradeoff.png", dpi=150)
    plt.close(fig)


def _plot_examples(out: Path, cache: dict, ids: list[int], strength: float) -> None:
    rows = []
    for idx in ids:
        case = cache[idx]
        panels = [("Composite", case.composite)]
        for method, _ in METHODS:
            res = process_image(
                case.composite, ProcessParams(method=method, strength=strength), analysis=False
            )
            panels.append((dict(METHODS)[method], res.rgb))
        clean_rgb = np.repeat(case.clean[..., None], 3, axis=2)
        panels.append(("Ideal (base + target)", clean_rgb))
        rows.append((case, panels))

    fig, axes = plt.subplots(len(rows), len(rows[0][1]), figsize=(19, 4.0 * len(rows)))
    if len(rows) == 1:
        axes = axes[None, :]
    for r, (case, panels) in enumerate(rows):
        for c, (title, img) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_title(title if r == 0 else "", fontsize=11)
            ax.axis("off")
        axes[r, 0].set_ylabel(f"seed {case.seed}", fontsize=9)
    fig.suptitle("Synthetic diagnostics: known weave + pilling targets", y=0.995)
    fig.tight_layout()
    fig.savefig(out / "fig_examples.png", dpi=130)
    plt.close(fig)


def _plot_patch_example(out: Path, case, strength: float) -> None:
    if not np.any(case.patch_mask):
        return
    panels = [("Composite", case.composite)]
    for method, _ in METHODS:
        res = process_image(
            case.composite, ProcessParams(method=method, strength=strength), analysis=False
        )
        panels.append((dict(METHODS)[method], res.rgb))
    overlay = case.composite.copy()
    overlay[case.patch_mask] = (
        overlay[case.patch_mask] * 0.35 + np.array([0.95, 0.25, 0.25]) * 0.65
    )
    panels.append(("Same-frequency patch", overlay))
    clean_rgb = np.repeat(case.clean[..., None], 3, axis=2)
    panels.append(("Ideal", clean_rgb))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.8))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(np.clip(img, 0.0, 1.0))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("Hard case: localized target at the same frequency as the weave")
    fig.tight_layout()
    fig.savefig(out / "fig_patch_case.png", dpi=140)
    plt.close(fig)


def _run_parameter_sweep(out: Path, base_strength: float) -> dict:
    seeds = [7000 + i for i in range(12)]
    cases = [make_case(s, size=320) for s in seeds]
    result: dict = {"strength": {}, "notch_sigma": {}, "win_size": {}}

    def evaluate(method: str, strength: float, **kwargs) -> tuple[float, float, float]:
        sups, amps, ssims = [], [], []
        for case in cases:
            params = ProcessParams(method=method, strength=strength, **kwargs)
            res = process_image(case.composite, params, analysis=False)
            m = synthetic_metrics(case, case.composite, res.rgb)
            sups.append(m["bg_suppression_db"])
            amps.append(m["target_amp"])
            ssims.append(m["ssim_out"])
        return float(np.mean(sups)), float(np.mean(amps)), float(np.mean(ssims))

    strengths = [0.3, 0.5, 0.7, 0.9, 1.0]
    for s in strengths:
        result["strength"][str(s)] = dict(
            zip(("bg_suppression_db", "target_amp", "ssim_out"), evaluate("full", s))
        )
    sigmas = [1.5, 2.5, 3.5, 5.0]
    for sig in sigmas:
        result["notch_sigma"][str(sig)] = dict(
            zip(
                ("bg_suppression_db", "target_amp", "ssim_out"),
                evaluate("full", base_strength, notch_sigma=sig),
            )
        )
    wins = [96, 128, 192, 256]
    for win in wins:
        result["win_size"][str(win)] = dict(
            zip(
                ("bg_suppression_db", "target_amp", "ssim_out"),
                evaluate("full", base_strength, win_size=win),
            )
        )

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))
    specs = [
        ("strength", strengths, "Strength"),
        ("notch_sigma", sigmas, "Notch width (px)"),
        ("win_size", wins, "Window size (px)"),
    ]
    for ax, (key, xs, xlabel) in zip(axes, specs):
        ys_sup = [result[key][str(x)]["bg_suppression_db"] for x in xs]
        ys_amp = [result[key][str(x)]["target_amp"] for x in xs]
        ax.plot(xs, ys_sup, "o-", color="#2f5d46", label="Suppression (dB)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Suppression (dB)", color="#2f5d46")
        ax.tick_params(axis="y", labelcolor="#2f5d46")
        ax2 = ax.twinx()
        ax2.plot(xs, ys_amp, "s--", color="#c25a3a", label="Target amp")
        ax2.set_ylabel("Target amplitude", color="#c25a3a")
        ax2.tick_params(axis="y", labelcolor="#c25a3a")
        ax2.grid(False)
        ax2.set_ylim(0.0, 1.15)
        ax.set_title(f"{xlabel} sweep")
    fig.tight_layout()
    fig.savefig(out / "fig_strength.png", dpi=150)
    plt.close(fig)

    # Separate notch / window figures for the web report.
    for key, xs, xlabel, fname in [
        ("notch_sigma", sigmas, "Notch width (px)", "fig_notch.png"),
        ("win_size", wins, "Window size (px)", "fig_window.png"),
    ]:
        fig, ax = plt.subplots(figsize=(5.6, 3.9))
        vals = [result[key][str(x)]["bg_suppression_db"] for x in xs]
        amps = [result[key][str(x)]["target_amp"] for x in xs]
        ax.plot(xs, vals, "o-", color="#2f5d46", label="Suppression (dB)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Suppression (dB)", color="#2f5d46")
        ax2 = ax.twinx()
        ax2.plot(xs, amps, "s--", color="#c25a3a")
        ax2.set_ylabel("Target amplitude", color="#c25a3a")
        ax2.set_ylim(0.0, 1.15)
        ax2.grid(False)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)

    return result


def run_real(
    samples_index: str | Path,
    out_dir: str | Path,
    strength: float = 0.9,
    limit: int | None = None,
) -> dict:
    idx_path = Path(samples_index)
    meta = json.loads(idx_path.read_text(encoding="utf-8"))
    samples = meta.get("samples", [])
    if limit:
        samples = samples[:limit]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for i, sample in enumerate(samples):
        src = idx_path.parent / sample["file"]
        rgb = load_rgb(src)
        panels = [("Original", rgb)]
        for method, label in METHODS:
            res = process_image(
                rgb, ProcessParams(method=method, strength=strength), analysis=True
            )
            save_rgb(out / sample["id"] / f"{method}.png", res.rgb)
            m = real_image_metrics(rgb, res.rgb, res.stats)
            rows.append(
                {
                    "id": sample["id"],
                    "title": sample["title"],
                    "group": sample["group"],
                    "method": method,
                    **m,
                }
            )
            panels.append((label, res.rgb))
        # Full texture / maps for the strongest case.
        res_full = process_image(
            rgb, ProcessParams(method="full", strength=strength), analysis=True
        )
        panels.append(("Removed texture (full)", _texture_preview(res_full.texture)))
        _plot_real_case(out / f"{sample['id']}_compare.png", sample["id"], panels)
        print(f"  real {i + 1}/{len(samples)}: {sample['id']}")

    _save_csv(out / "metrics.csv", rows)
    summary_methods = {}
    for method, label in METHODS:
        mrows = [r for r in rows if r["method"] == method]
        summary_methods[method] = {
            "label": label,
            "metrics": {
                key: _agg([float(r[key]) for r in mrows])
                for key in (
                    "gradient_corr",
                    "band_reduction_db",
                    "estimated_texture_suppression_db",
                    "clipping_pct",
                    "runtime_ms",
                    "mean_abs_change",
                    "std_in",
                    "std_out",
                    "peak_count",
                )
            },
        }
    summary = {
        "n_samples": len(samples),
        "strength": strength,
        "methods": summary_methods,
        "disclaimer": meta.get("disclaimer", ""),
        "figures": {
            "metrics": "results/real/fig_metrics.png",
        },
    }
    _plot_real_bars(out, summary_methods)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def _texture_preview(texture: np.ndarray) -> np.ndarray:
    from .viz import texture_image

    return texture_image(texture, stretch=2.5) / 255.0


def _plot_real_case(path: Path, title: str, panels: list[tuple[str, np.ndarray]]) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(4.1 * len(panels), 4.4))
    for ax, (label, img) in zip(axes, panels):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    fig.suptitle(title, y=0.99)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_real_bars(out: Path, summary_methods: dict) -> None:
    labels = [summary_methods[m]["label"] for m, _ in METHODS]
    colors = [COLORS[m] for m, _ in METHODS]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, (key, title) in zip(
        axes,
        [
            ("band_reduction_db", "Detected-band energy reduction (dB)"),
            ("gradient_corr", "Gradient-structure correlation"),
        ],
    ):
        means = [summary_methods[m]["metrics"][key]["mean"] for m, _ in METHODS]
        stds = [summary_methods[m]["metrics"][key]["std"] for m, _ in METHODS]
        ax.bar(labels, means, yerr=stds, color=colors, alpha=0.88, capsize=4, width=0.6)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=12)
        for i, v in enumerate(means):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_metrics.png", dpi=150)
    plt.close(fig)


NONPERIODIC_KINDS = [
    ("warped_weave", "弯曲畸变织纹"),
    ("irregular_slub", "不规则竹节纹"),
    ("aperiodic_felt", "无周期毛毡"),
    ("weak_knit", "弱周期针织"),
]


def run_nonperiodic_cases(
    out_dir: str | Path,
    strength: float = 0.9,
    size: int = 384,
    seed: int = 101,
) -> dict:
    """Evaluate the updated hybrid path on non-periodic / weak-periodic fabrics."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    fig_rows: list[tuple[str, dict[str, np.ndarray], float, np.ndarray]] = []

    for kind, zh_label in NONPERIODIC_KINDS:
        case = make_nonperiodic_case(kind, seed=seed, size=size)
        panels: dict[str, np.ndarray] = {}
        protection = np.zeros((size, size), dtype=np.float32)
        for method, label in METHODS:
            res = process_image(
                case.composite,
                ProcessParams(method=method, strength=strength),
                analysis=(method == "full"),
            )
            metrics = synthetic_metrics(case, case.composite, res.rgb)
            rows.append(
                {
                    "kind": kind,
                    "label": zh_label,
                    "method": method,
                    "seed": seed,
                    "size": size,
                    **metrics,
                    "clipping_pct": res.stats["clipping_pct"],
                    "runtime_ms": res.stats["timing_ms"]["total"],
                    "peak_count": res.stats["peak_count"],
                    "mean_protection": float(res.protection.mean()),
                }
            )
            panels[method] = res.rgb
            if method == "full":
                protection = res.protection
        fig_rows.append((kind, panels, float(protection.mean()), protection))

    _save_csv(out / "nonperiodic_metrics.csv", rows)

    kinds_summary: dict[str, dict] = {}
    for kind, zh_label in NONPERIODIC_KINDS:
        krows = [r for r in rows if r["kind"] == kind]
        methods_summary = {}
        for method, label in METHODS:
            mrows = [r for r in krows if r["method"] == method]
            methods_summary[method] = {
                "label": label,
                "metrics": {
                    k: _agg([float(r[k]) for r in mrows])
                    for k in (
                        "bg_suppression_db",
                        "target_amp",
                        "target_corr",
                        "ssim_out",
                        "clipping_pct",
                        "runtime_ms",
                        "peak_count",
                        "mean_protection",
                    )
                },
            }
        kinds_summary[kind] = {"label": zh_label, "methods": methods_summary}

    # Visualization: input, global baseline, local hybrid, hybrid + protection,
    # protection weight map and ideal reference for each texture family.
    fig, axes = plt.subplots(len(fig_rows), 6, figsize=(18.6, 3.25 * len(fig_rows)))
    headers = [
        "Input",
        "Global notch (baseline)",
        "Local hybrid",
        "Hybrid + protection (full)",
        "Protection P",
        "Ideal clean",
    ]
    for r, (kind, panels, p_mean, protection) in enumerate(fig_rows):
        case = make_nonperiodic_case(kind, seed=seed, size=size)
        clean_rgb = np.repeat(case.clean[..., None], 3, axis=2)
        seq = [
            (case.composite, False),
            (panels["baseline"], False),
            (panels["local"], False),
            (panels["full"], False),
            (protection, True),
            (clean_rgb, False),
        ]
        for c, ((img, is_map), header) in enumerate(zip(seq, headers)):
            ax = axes[r, c]
            if is_map:
                ax.imshow(img, cmap="magma", vmin=0.0, vmax=max(0.05, float(np.max(img))))
                ax.set_title(f"P mean={p_mean:.3f}", fontsize=10)
            else:
                ax.imshow(np.clip(img, 0.0, 1.0))
                if r == 0:
                    ax.set_title(header, fontsize=10)
            if c == 0:
                ax.text(
                    -0.04,
                    0.5,
                    kind,
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="right",
                    fontsize=10,
                )
            ax.axis("off")
    fig.suptitle(
        f"Non-periodic / quasi-periodic fabric diagnostics (seed={seed}, size={size})",
        y=0.996,
    )
    fig.tight_layout(rect=(0.015, 0.0, 1.0, 0.975))
    fig.savefig(out / "fig_nonperiodic_cases.png", dpi=130)
    plt.close(fig)

    return {
        "strength": strength,
        "size": size,
        "seed": seed,
        "kinds": kinds_summary,
        "figure": "results/synthetic/fig_nonperiodic_cases.png",
    }
