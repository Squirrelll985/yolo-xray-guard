from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT.parent / "03_数据集" / "xray6"
ASSETS = ROOT / "assets"
RESULTS = ROOT.parent / "04_实验结果"
MODELS = ROOT / "models"

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
try:
    import PyQt5
    _plugins = Path(PyQt5.__file__).resolve().parent / "Qt5" / "plugins"
    os.environ.setdefault("QT_PLUGIN_PATH", str(_plugins))
    os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(_plugins / "platforms"))
except Exception:
    pass


def imread(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def make_demo():
    ASSETS.mkdir(exist_ok=True, parents=True)
    rows = []
    for p in sorted((DATASET / "labels" / "test").glob("*.txt")):
        lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(lines) >= 3:
            rows.append((len(lines), p.stem))
    rows.sort(reverse=True)
    if rows:
        best = DATASET / "images" / "test" / f"{rows[0][1]}.jpg"
        if best.exists():
            shutil.copy2(best, ASSETS / "demo.jpg")
    frames = []
    for p in list((DATASET / "images" / "test").glob("*.jpg"))[:8]:
        img = imread(p)
        if img is None:
            continue
        img = cv2.resize(img, (800, 600))
        frames.append(img)
    if frames:
        tmp = Path(r"C:\Windows\Temp\xray_demo.mp4")
        writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 12, (800, 600))
        for _ in range(4):
            for img in frames:
                writer.write(img)
        writer.release()
        if tmp.exists():
            shutil.copy2(tmp, ASSETS / "demo.mp4")
    return rows[0][1] if rows else ""


def load_detector(model_path, device, augment=False):
    from src.detector import Detector
    t0 = time.perf_counter()
    det = Detector(model_path, device=device, augment=augment)
    det.load()
    return det, time.perf_counter() - t0


def main():
    from src.detector import read_image
    from src.records import RecordStore

    use_key = "yolo11n_tta" if (MODELS / "yolo11n_best.pt").exists() else "yolo11n"
    model_path = MODELS / "yolo11n_best.pt" if use_key == "yolo11n_tta" else MODELS / f"{use_key}_best.pt"
    demo = make_demo()
    imgs = sorted((DATASET / "images" / "test").glob("*.jpg"))
    pos = []
    for p in imgs:
        lbl = DATASET / "labels" / "test" / (p.stem + ".txt")
        if lbl.exists() and lbl.stat().st_size > 0:
            pos.append(p)
    sample = pos[:12] or imgs[:12]

    gpu, load_gpu = load_detector(model_path, "0", augment=True)
    cpu, load_cpu = load_detector(model_path, "cpu", augment=False)

    def bench(det, files, n=10):
        frames = [read_image(p) for p in files[:n]]
        for f in frames[:2]:
            det.infer(f)
        times = []
        for f in frames:
            t0 = time.perf_counter()
            det.infer(f)
            times.append((time.perf_counter() - t0) * 1000)
        return sum(times) / len(times), times

    gpu_ms, gpu_times = bench(gpu, sample, min(12, len(sample)))
    cpu_ms, cpu_times = bench(cpu, sample[:4] or sample, min(4, len(sample)))

    video_path = ASSETS / "demo.mp4"
    video_fps = 0.0
    if video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        frames = 0
        t0 = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gpu.infer(frame)
            frames += 1
            if frames >= 60:
                break
        cap.release()
        video_fps = frames / max(1e-6, time.perf_counter() - t0)

    t0 = time.perf_counter()
    store = RecordStore(RESULTS / "tmp_records.db", RESULTS / "tmp_records")
    for i in range(10):
        store.add("图片", f"test_{i}.jpg", "YOLO11n-CBAM", [], 10.0 + i, None)
    db_ms = (time.perf_counter() - t0) * 1000 / 10

    from PyQt5.QtWidgets import QApplication
    from src.ui.main_window import MainWindow
    app = QApplication.instance() or QApplication([])
    t0 = time.perf_counter()
    win = MainWindow()
    win.resize(1440, 900)
    win.show()
    app.processEvents()
    startup = time.perf_counter() - t0
    win.close()

    result = {
        "perf": {
            "load_gpu": f"{load_gpu:.1f} s",
            "load_cpu": f"{load_cpu:.1f} s",
            "image_gpu": f"{gpu_ms:.0f} ms",
            "image_cpu": f"{cpu_ms:.0f} ms",
            "video_fps": f"{video_fps:.1f}",
            "startup": f"{startup:.1f} s",
            "db_ms": f"{db_ms:.1f} ms",
        },
        "raw": {
            "model": use_key,
            "gpu_times_ms": gpu_times,
            "cpu_times_ms": cpu_times,
            "demo": demo,
        },
        "functional": [],
    }
    json.dump(result, open(RESULTS / "test_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
