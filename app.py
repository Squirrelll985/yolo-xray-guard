from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import APP_NAME, APP_TITLE, MODEL_DIR, available_models


def _bootstrap_qt():
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    if sys.platform == "win32":
        os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
    import PyQt5
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QFont, QIcon
    from PyQt5.QtWidgets import QApplication

    plugins = Path(PyQt5.__file__).resolve().parent / "Qt5" / "plugins"
    if plugins.exists():
        os.environ.setdefault("QT_PLUGIN_PATH", str(plugins))
        os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(plugins / "platforms"))
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_TITLE)
    app.setFont(QFont("Microsoft YaHei UI", 9))
    icon = BASE_DIR / "assets" / "logo.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    return app


def smoke_test(image_path=None, model_key=None):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = _bootstrap_qt()
    from src.detector import Detector, read_image
    from src.records import RecordStore

    rows = available_models()
    row = next((r for r in rows if r["key"] == model_key), None) or next((r for r in rows if r["exists"]), None)
    if row is None:
        print(json.dumps({"ok": False, "error": "no model weights found"}, ensure_ascii=False))
        return 2
    det = Detector(row["path"], device="cpu").load()
    image_path = image_path or str(BASE_DIR / "assets" / "demo.jpg")
    frame = read_image(image_path)
    if frame is None:
        print(json.dumps({"ok": False, "error": f"cannot read {image_path}"}, ensure_ascii=False))
        return 3
    result = det.infer(frame)
    store = RecordStore()
    rid, ts = store.add("图片", image_path, row["name"], result.detections, result.elapsed_ms, None)
    print(json.dumps({
        "ok": True,
        "model": row["name"],
        "detections": [d.as_dict() for d in result.detections],
        "elapsed_ms": round(result.elapsed_ms, 2),
        "record_id": rid,
        "app": app.applicationName(),
    }, ensure_ascii=False, indent=2))
    return 0


def screenshot(image_path, output_path, model_key=None, page=0, conf=0.25):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = _bootstrap_qt()
    from src.ui.main_window import MainWindow

    win = MainWindow()
    win.resize(1440, 1000)
    win.show()
    win.conf_slider.setValue(int(round(conf * 100)))
    app.processEvents()
    if image_path and Path(image_path).exists():
        win.detect_image_path(image_path)
        app.processEvents()
    if page:
        win._switch_page(page)
        app.processEvents()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    win.grab().save(str(output_path), "PNG")
    print(output_path)
    return 0


def main():
    ap = argparse.ArgumentParser(description=APP_TITLE)
    ap.add_argument("--smoke-test", action="store_true", help="run a headless detection check")
    ap.add_argument("--image", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--screenshot", default=None, help="save a UI screenshot and exit")
    ap.add_argument("--page", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    if args.smoke_test:
        raise SystemExit(smoke_test(args.image, args.model))
    if args.screenshot:
        raise SystemExit(screenshot(args.image, args.screenshot, args.model, args.page, args.conf))

    _bootstrap_qt()
    from src.ui.main_window import MainWindow

    win = MainWindow()
    win.show()
    sys.exit(app_exec())


def app_exec():
    from PyQt5.QtWidgets import QApplication

    return QApplication.instance().exec_()


if __name__ == "__main__":
    main()
