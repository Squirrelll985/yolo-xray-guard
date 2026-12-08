from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

from src.models.cbam import CBAMWrapper

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models"
RESULTS = ROOT.parent / "04_实验结果"
DATA = ROOT.parent / "03_数据集" / "xray6" / "data.yaml"


def evaluate(model_path, key, name, data, imgsz, batch, device, augment=False):
    model = YOLO(str(model_path))
    val = model.val(data=str(data), split="test", imgsz=imgsz, batch=batch, device=device, augment=augment, plots=True, project=str(ROOT / "runs"), name=f"eval_{key}", exist_ok=True)
    try:
        flops = get_flops(model.model, imgsz)
    except Exception:
        flops = 0.0
    params = sum(p.numel() for p in model.model.parameters()) / 1e6
    latency = float(val.speed.get("inference", 0.0))
    maps = [float(x) for x in getattr(val.box, "maps", [])]
    return {
        "key": key,
        "name": name,
        "precision": round(float(val.box.mp), 4),
        "recall": round(float(val.box.mr), 4),
        "map50": round(float(val.box.map50), 4),
        "map50_95": round(float(val.box.map), 4),
        "params_m": round(params, 3),
        "gflops": round(float(flops), 2),
        "latency_ms": round(latency, 2),
        "fps": round(1000.0 / latency, 1) if latency > 0 else 0.0,
        "per_class_map50": maps,
        "weights": str(model_path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    data_path = Path(args.data).resolve()
    os.chdir(data_path.parent)
    data_arg = data_path.name
    specs = [
        ("yolov5n", "yolov5n_best.pt", "YOLOv5n"),
        ("yolov8n", "yolov8n_best.pt", "YOLOv8n"),
        ("yolo11n", "yolo11n_best.pt", "YOLO11n"),
        ("yolo11n_cbam", "yolo11n_cbam_best.pt", "YOLO11n-CBAM"),
    ]
    only = set(x.strip() for x in args.only.split(",") if x.strip())
    rows = []
    for key, filename, name in specs:
        if only and key not in only:
            continue
        path = WEIGHTS / filename
        if not path.exists():
            print("missing", path)
            continue
        row = evaluate(path, key, name, data_arg, args.imgsz, args.batch, args.device)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    if not only or "yolo11n_tta" in only:
        tta_path = WEIGHTS / "yolo11n_best.pt"
        if tta_path.exists():
            row = evaluate(tta_path, "yolo11n_tta", "YOLO11n-TTA", data_arg, args.imgsz, args.batch, args.device, augment=True)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    out = {"models": rows, "dataset": str(args.data), "imgsz": args.imgsz}
    json.dump(out, open(RESULTS / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    import csv
    with open(RESULTS / "summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        fields = ["key", "name", "precision", "recall", "map50", "map50_95", "params_m", "gflops", "latency_ms", "fps"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    print("saved", RESULTS / "summary.json")


if __name__ == "__main__":
    main()
