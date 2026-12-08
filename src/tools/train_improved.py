from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from ultralytics import YOLO

from src.models.cbam import CBAMWrapper

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
WEIGHTS = ROOT / "models"
RESULTS = ROOT.parent / "04_实验结果"


def wrap_attention(model):
    net = model.model
    targets = []
    for i, module in enumerate(net.model):
        name = type(module).__name__
        if name in ("C3k2", "C2PSA"):
            targets.append(i)
    chosen = targets[-4:] if len(targets) >= 4 else targets
    for i in chosen:
        net.model[i] = CBAMWrapper(net.model[i])
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "03_数据集" / "xray6" / "data.yaml"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--init", default="")
    args = ap.parse_args()
    data_path = Path(args.data).resolve()
    os.chdir(data_path.parent)
    data_arg = data_path.name

    if args.init:
        model = YOLO(args.init)
    else:
        local = ROOT / "yolo11n.pt"
        model = YOLO(str(local) if local.exists() else "yolo11n.pt")
    chosen = wrap_attention(model)
    if args.init:
        import torch
        ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        base = ckpt.get("model", ckpt)
        base_sd = base.state_dict() if hasattr(base, "state_dict") else base
        new_sd = model.model.state_dict()
        copied = 0
        for key, value in new_sd.items():
            old_key = key.replace(".module.", ".")
            if old_key in base_sd and base_sd[old_key].shape == value.shape:
                value.copy_(base_sd[old_key])
                copied += 1
        print("CBAM inserted at layers", chosen, "transferred", copied, "tensors", flush=True)
    else:
        print("CBAM inserted at layers", chosen, flush=True)
    model.train(
        data=data_arg,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        cache="ram",
        project=str(RUNS),
        name="yolo11n_cbam",
        exist_ok=True,
        seed=42,
        deterministic=True,
        patience=15,
        optimizer="auto",
        cos_lr=True,
        close_mosaic=15,
        amp=True,
        pretrained=not bool(args.init),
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
    target = WEIGHTS / "yolo11n_cbam_best.pt"
    shutil.copy2(best, target)
    tuned = YOLO(target)
    val = tuned.val(data=data_arg, split="test", imgsz=args.imgsz, batch=args.batch, device=args.device, project=str(RUNS), name="yolo11n_cbam_test", exist_ok=True)
    params = sum(p.numel() for p in tuned.model.parameters()) / 1e6
    row = {
        "key": "yolo11n_cbam",
        "name": "YOLO11n-CBAM",
        "precision": round(float(val.box.mp), 4),
        "recall": round(float(val.box.mr), 4),
        "map50": round(float(val.box.map50), 4),
        "map50_95": round(float(val.box.map), 4),
        "latency_ms": round(float(val.speed.get("inference", 0.0)), 2),
        "params_m": round(params, 3),
        "weights": str(target),
    }
    summary_path = RESULTS / "summary.json"
    summary = json.load(open(summary_path, encoding="utf-8")) if summary_path.exists() else {"models": []}
    existing = {m["key"]: m for m in summary.get("models", [])}
    existing["yolo11n_cbam"] = row
    summary["models"] = list(existing.values())
    summary["dataset"] = str(args.data)
    summary["epochs"] = args.epochs
    summary["imgsz"] = args.imgsz
    json.dump(summary, open(summary_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
