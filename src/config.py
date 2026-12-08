from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
DELIVERY_DIR = APP_DIR.parent
MODEL_DIR = APP_DIR / "models"
DATA_DIR = APP_DIR / "data"
RECORD_DIR = DATA_DIR / "records"
DB_PATH = DATA_DIR / "records.db"
RESULT_DIR = DELIVERY_DIR / "04_实验结果"

APP_NAME = "XrayGuard"
APP_TITLE = "X 光安检管制物品智能识别系统"
APP_VERSION = "1.0.0"

CLASS_NAMES = ["knife", "scissors", "firearm", "lighter", "sprayer", "fireworks"]
CLASS_CN = {
    "knife": "管制刀具",
    "scissors": "剪刀",
    "firearm": "枪支",
    "lighter": "打火机",
    "sprayer": "喷雾罐",
    "fireworks": "烟花爆竹",
}
CLASS_DESC = {
    "knife": "匕首、菜刀、折叠刀、美工刀等",
    "scissors": "各类剪刀及剪切工具",
    "firearm": "手枪、步枪等枪械",
    "lighter": "打火机等引火器具",
    "sprayer": "喷雾罐、压力容器",
    "fireworks": "烟花爆竹等易爆物品",
}
CLASS_COLORS = {
    "knife": (225, 29, 72),
    "scissors": (234, 88, 12),
    "firearm": (185, 28, 28),
    "lighter": (217, 119, 6),
    "sprayer": (124, 58, 237),
    "fireworks": (190, 18, 60),
}

MODEL_SPECS = [
    {"key": "yolov5n", "name": "YOLOv5n", "file": "yolov5n_best.pt", "note": "轻量基线模型"},
    {"key": "yolov8n", "name": "YOLOv8n", "file": "yolov8n_best.pt", "note": "Anchor-Free 基线"},
    {"key": "yolo11n", "name": "YOLO11n", "file": "yolo11n_best.pt", "note": "新一代轻量模型"},
    {"key": "yolo11n_tta", "name": "YOLO11n-TTA", "file": "yolo11n_best.pt", "note": "测试时增强（推荐）", "augment": True},
    {"key": "yolo11n_cbam", "name": "YOLO11n-CBAM", "file": "yolo11n_cbam_best.pt", "note": "注意力改进实验"},
]

FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\msyhbd.ttc"),
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
]


def available_models():
    rows = []
    for spec in MODEL_SPECS:
        path = MODEL_DIR / spec["file"]
        rows.append({**spec, "path": path, "exists": path.exists()})
    return rows


def model_by_key(key):
    for row in available_models():
        if row["key"] == key:
            return row
    return None
