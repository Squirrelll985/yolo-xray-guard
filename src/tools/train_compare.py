from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
WEIGHTS = ROOT / "models"
RESULTS = ROOT.parent / "04_实验结果"
WEIGHTS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("yolov5n", "yolov5nu.pt"),
    ("yolov8n", "yolov8n.pt"),
    ("yolo11n", "yolo11n.pt"),
]


def metrics_row(model, name, key):
    info = model.model
    params = sum(p.numel() for p in info.parameters()) / 1e6
    return {
        "key": key,
        "name": name,
        "params_m": round(params, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "03_数据集" / "xray6" / "data.yaml"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    data_path = Path(args.data).resolve()
    os.chdir(data_path.parent)
    data_arg = data_path.name
    only = set(x.strip() for x in args.only.split(",") if x.strip())
    summary_path = RESULTS / "summary.json"
    summary = json.load(open(summary_path, encoding="utf-8")) if summary_path.exists() else {"models": []}
    existing = {m["key"]: m for m in summary.get("models", [])}

    for key, pretrained in MODELS:
        if only and key not in only:
            continue
        print(f"\n===== training {key} =====", flush=True)
        local = ROOT / pretrained
        model = YOLO(str(local) if local.exists() else pretrained)
        model.train(
            data=data_arg,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            cache="ram",
            project=str(RUNS),
            name=key,
            exist_ok=True,
            seed=42,
            deterministic=True,
            patience=15,
            optimizer="auto",
            cos_lr=True,
            close_mosaic=15,
            amp=True,
            plots=True,
            verbose=True,
            hsv_h=0.0,
            hsv_s=0.3,
            hsv_v=0.4,
            degrees=5,
            translate=0.1,
            scale=0.4,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.1,
            copy_paste=0.1,
        )
        best = Path(model.trainer.save_dir) / "weights" / "best.pt"
        target = WEIGHTS / f"{key}_best.pt"
        if best.exists():
            shutil.copy2(best, target)
        tuned = YOLO(target)
        val = tuned.val(data=data_arg, split="test", imgsz=args.imgsz, batch=args.batch, device=args.device, project=str(RUNS), name=f"{key}_test", exist_ok=True)
        row = metrics_row(tuned, key, key)
        row.update({
            "precision": round(float(val.box.mp), 4),
            "recall": round(float(val.box.mr), 4),
            "map50": round(float(val.box.map50), 4),
            "map50_95": round(float(val.box.map), 4),
            "latency_ms": round(float(val.speed.get("inference", 0.0)), 2),
            "weights": str(target),
        })
        existing[key] = row
        summary["models"] = list(existing.values())
        summary["dataset"] = str(args.data)
        summary["epochs"] = args.epochs
        summary["imgsz"] = args.imgsz
        json.dump(summary, open(summary_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
