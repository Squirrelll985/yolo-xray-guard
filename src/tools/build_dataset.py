from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .convert_coco import CLASS_NAMES, build, load_coco
except ImportError:
    from convert_coco import CLASS_NAMES, build, load_coco

DV_CAPS = {"knife": 60, "scissors": 60, "firearm": 60, "lighter": 60, "sprayer": 60, "fireworks": 60}
SIX_CAPS = {"knife": 70, "scissors": 50, "firearm": 100, "lighter": 0, "sprayer": 0, "fireworks": 0}

PROJECT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT.parent / "_data"
RAW = DATA_ROOT / "raw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dv-ann", default=str(RAW / "dvxray" / "annotations.json"))
    ap.add_argument("--dv-images", default=str(RAW / "dvxray" / "images"))
    ap.add_argument("--six-ann", default=str(RAW / "sixray" / "annotations.json"))
    ap.add_argument("--six-images", default=str(RAW / "sixray" / "images"))
    ap.add_argument("--out", default=str(PROJECT / "03_数据集" / "xray6"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    records = []
    if Path(args.dv_ann).exists():
        records += load_coco(args.dv_ann, args.dv_images, "dvxray", DV_CAPS, 150, args.seed)
    if Path(args.six_ann).exists():
        records += load_coco(args.six_ann, args.six_images, "sixray", SIX_CAPS, 50, args.seed + 1)
    syn_ann = Path(args.dv_ann).parent.parent / "synthetic" / "annotations.json"
    syn_images = Path(args.dv_ann).parent.parent / "synthetic" / "images" / "synthetic"
    if syn_ann.exists():
        syn = load_coco(syn_ann, syn_images, "synthetic", {c: 10**9 for c in ("knife", "scissors", "firearm", "lighter", "sprayer", "fireworks")}, 0, args.seed + 2)
        for r in syn:
            r["group"] = "synthetic:" + Path(r["path"]).stem.split("_")[0]
        records += syn
    records = [r for r in records if Path(r["path"]).exists()]
    print("records available", len(records))
    stats = build(records, args.out, seed=args.seed)
    print(json.dumps({k: stats[k] for k in ("total_images", "total_boxes", "splits", "sources")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
