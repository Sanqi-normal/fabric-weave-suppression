"""Run the synthetic benchmark and real-photo comparison.

Examples:
    python scripts/run_experiments.py --quick
    python scripts/run_experiments.py --cases 240 --size 384
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fabric.experiments import run_real, run_synthetic  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Fabric texture suppression experiments")
    parser.add_argument("--cases", type=int, default=240, help="number of synthetic cases")
    parser.add_argument("--size", type=int, default=384, help="synthetic image size")
    parser.add_argument("--strength", type=float, default=0.9)
    parser.add_argument("--real-limit", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="small smoke run")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--skip-real", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.cases = min(args.cases, 12)
        args.size = min(args.size, 320)
        args.real_limit = args.real_limit or 3

    t0 = time.perf_counter()
    results: dict = {"generated_at": datetime.now().isoformat(timespec="seconds")}
    if not args.skip_synthetic:
        print(f"[synthetic] {args.cases} cases @ {args.size}px ...")
        results["synthetic"] = run_synthetic(
            ROOT / "results" / "synthetic",
            n_cases=args.cases,
            size=args.size,
            strength=args.strength,
        )
    if not args.skip_real:
        print("[real] sample subset ...")
        results["real"] = run_real(
            ROOT / "data" / "samples" / "index.json",
            ROOT / "results" / "real",
            strength=args.strength,
            limit=args.real_limit,
        )

    # Merge any previously generated half so the web report always has both.
    summary_path = ROOT / "results" / "summary.json"
    if summary_path.exists():
        try:
            old = json.loads(summary_path.read_text(encoding="utf-8"))
            for key in ("synthetic", "real"):
                if key not in results and key in old:
                    results[key] = old[key]
        except Exception:
            pass
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
