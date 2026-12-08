"""Extract a small, reproducible demo subset from the four public zip archives.

The archives are expected in the repository root (they are not copied into the
repo). Run:  python scripts/prepare_samples.py
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "samples"

SAMPLES = [
    {
        "id": "clean_cotton_g1_000",
        "zip": "Clean Cotton Blend.zip",
        "member": "Clean Cotton Blend/1/0.png",
        "title": "棉混纺 · 等级 1",
        "group": "Clean Cotton Blend",
        "grade": 1,
        "note": "组织结构细密、方向性较弱，用作弱周期对照。",
    },
    {
        "id": "clean_cotton_g3_247",
        "zip": "Clean Cotton Blend.zip",
        "member": "Clean Cotton Blend/3/247.png",
        "title": "棉混纺 · 等级 3",
        "group": "Clean Cotton Blend",
        "grade": 3,
        "note": "斜纹方向清晰，适合观察陷波抑制后的底纹残留。",
    },
    {
        "id": "clean_cotton_g5_000",
        "zip": "Clean Cotton Blend.zip",
        "member": "Clean Cotton Blend/5/0.png",
        "title": "棉混纺 · 等级 5",
        "group": "Clean Cotton Blend",
        "grade": 5,
        "note": "纹理与散乱纤维并存，用于检查细节保护。",
    },
    {
        "id": "clean_wool_g1_000",
        "zip": "Clean Wool Fabric.zip",
        "member": "Clean Wool Fabric/1/0.png",
        "title": "羊毛织物 · 等级 1",
        "group": "Clean Wool Fabric",
        "grade": 1,
        "note": "毛绒感强，局部结构不规则，检验保护权重。",
    },
    {
        "id": "clean_wool_g3_131",
        "zip": "Clean Wool Fabric.zip",
        "member": "Clean Wool Fabric/3/131.png",
        "title": "羊毛织物 · 等级 3",
        "group": "Clean Wool Fabric",
        "grade": 3,
        "note": "纱线交织清楚，含细小毛羽。",
    },
    {
        "id": "noise_cotton_g1_000",
        "zip": "Noise Cotton Blend.zip",
        "member": "Noise Cotton Blend/1/0.png",
        "title": "棉混纺（Noise 组）· 等级 1",
        "group": "Noise Cotton Blend",
        "grade": 1,
        "note": "含较多散乱纤维，底纹与纤维细节重叠。",
    },
    {
        "id": "noise_cotton_g4_124",
        "zip": "Noise Cotton Blend.zip",
        "member": "Noise Cotton Blend/4/124.png",
        "title": "棉混纺（Noise 组）· 等级 4",
        "group": "Noise Cotton Blend",
        "grade": 4,
        "note": "粗支纱与长纤维明显，用于观察误伤风险。",
    },
    {
        "id": "noise_cotton_g5_000",
        "zip": "Noise Cotton Blend.zip",
        "member": "Noise Cotton Blend/5/0.png",
        "title": "棉混纺（Noise 组）· 等级 5",
        "group": "Noise Cotton Blend",
        "grade": 5,
        "note": "局部毛团与底纹共存，适合演示保护权重。",
    },
    {
        "id": "noise_wool_g4_118",
        "zip": "Noise Wool Fabric.zip",
        "member": "Noise Wool Fabric/4/118.png",
        "title": "羊毛织物（Noise 组）· 等级 4",
        "group": "Noise Wool Fabric",
        "grade": 4,
        "note": "深色区域含明显毛团和长纤维。",
    },
    {
        "id": "noise_wool_g5_000",
        "zip": "Noise Wool Fabric.zip",
        "member": "Noise Wool Fabric/5/0.png",
        "title": "羊毛织物（Noise 组）· 等级 5",
        "group": "Noise Wool Fabric",
        "grade": 5,
        "note": "高密度毛绒，用于难度较高的对照。",
    },
]

DISCLAIMER = (
    "样本来自公开织物图像的少量子集，仅用于课程方法的演示与观察；"
    "不据此宣称起球等级或新布样泛化能力。"
)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    index: list[dict] = []
    missing: list[str] = []
    for s in SAMPLES:
        zip_path = ROOT / s["zip"]
        if not zip_path.exists():
            missing.append(s["zip"])
            continue
        try:
            with zipfile.ZipFile(zip_path) as z:
                data = z.read(s["member"])
        except KeyError:
            print(f"[skip] member not found: {s['member']}", file=sys.stderr)
            continue
        im = Image.open(io.BytesIO(data)).convert("RGB")
        rel = f"{s['id']}.png"
        im.save(OUT / rel, format="PNG", optimize=True)
        item = {
            "id": s["id"],
            "file": rel,
            "title": s["title"],
            "group": s["group"],
            "grade": s["grade"],
            "note": s["note"],
            "source": f"{s['zip']} :: {s['member']}",
            "width": im.width,
            "height": im.height,
        }
        index.append(item)
        print(f"[ok] {rel}  {im.width}x{im.height}")

    meta = {"disclaimer": DISCLAIMER, "samples": index}
    (OUT / "index.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {len(index)} samples to {OUT}")
    if missing:
        print("Missing archives: " + ", ".join(sorted(set(missing))), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
