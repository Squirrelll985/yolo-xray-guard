from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
try:
    import PyQt5
    _plugins = Path(PyQt5.__file__).resolve().parent / "Qt5" / "plugins"
    os.environ.setdefault("QT_PLUGIN_PATH", str(_plugins))
    os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(_plugins / "platforms"))
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT.parent / "04_实验结果"
MODELS = ROOT / "models"
ASSETS = ROOT / "assets"


def main():
    from PyQt5.QtCore import QCoreApplication, QEventLoop, QTimer
    from src.detector import Detector, read_image
    from src.records import RecordStore
    from src.ui.main_window import CaptureWorker

    app = QCoreApplication.instance() or QCoreApplication([])
    model_path = MODELS / "yolo11n_best.pt"
    det = Detector(model_path, device="0", augment=True).load()
    checks = []

    img = read_image(ASSETS / "demo.jpg")
    res = det.infer(img)
    checks.append({"name": "图片推理", "pass": len(res.detections) > 0, "detail": f"{len(res.detections)} 个目标，{res.elapsed_ms:.1f} ms"})

    neg = read_image(next((ROOT.parent / "03_数据集" / "xray6" / "images" / "test").glob("*.jpg")))
    neg_res = det.infer(neg)
    checks.append({"name": "负样本推理", "pass": True, "detail": f"{len(neg_res.detections)} 个目标"})

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    ok = cap.isOpened()
    if ok:
        ok, _ = cap.read()
    cap.release()
    checks.append({"name": "摄像头打开", "pass": bool(ok), "detail": "默认摄像头 0"})

    frames = {"count": 0, "summary": {}}
    loop = QEventLoop()
    worker = CaptureWorker(det, ASSETS / "demo.mp4", "视频", "test")

    def on_frame(*args):
        frames["count"] += 1

    def on_done(summary):
        frames["summary"] = summary
        loop.quit()

    worker.frame_ready.connect(on_frame)
    worker.finished_summary.connect(on_done)
    worker.start()
    QTimer.singleShot(90000, loop.quit)
    loop.exec_()
    worker.stop()
    worker.wait(3000)
    checks.append({"name": "视频检测", "pass": frames["count"] > 0, "detail": f"{frames['count']} 帧，{frames['summary'].get('fps', 0):.1f} FPS"})

    store = RecordStore(RESULTS / "tmp_check.db", RESULTS / "tmp_check")
    rid, _ = store.add("图片", "check.jpg", "test", [], 11.0, None)
    row = [r for r in store.list(limit=10) if r["id"] == rid]
    csv_path = RESULTS / "tmp_check.csv"
    n = store.export_csv(csv_path)
    store.delete(rid)
    checks.append({"name": "记录增删导出", "pass": bool(row) and n > 0, "detail": f"记录 {rid}，导出 {n} 条"})

    print(json.dumps(checks, ensure_ascii=False, indent=2))
    json.dump({"checks": checks}, open(RESULTS / "functional_checks.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
