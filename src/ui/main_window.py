from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PyQt5.QtCore import QSettings, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..config import (
    APP_TITLE,
    APP_VERSION,
    CLASS_CN,
    CLASS_COLORS,
    CLASS_DESC,
    CLASS_NAMES,
    MODEL_DIR,
    MODEL_SPECS,
    RECORD_DIR,
    RESULT_DIR,
    available_models,
)
from ..detector import Detector, InferenceResult, read_image
from ..records import RecordStore
from .theme import QSS
from .widgets import Card, MetricCard, PreviewLabel, make_button


def bgr_to_qimage(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


def save_bgr(path, bgr):
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if ok:
        buf.tofile(str(path))
    return ok


class CaptureWorker(QThread):
    frame_ready = pyqtSignal(object, object, float, int, int)
    progress = pyqtSignal(int, int)
    finished_summary = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, detector, source, mode, model_name, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.source = source
        self.mode = mode
        self.model_name = model_name
        self._running = True
        self._snapshot = None

    def stop(self):
        self._running = False

    def run(self):
        cap = None
        started = time.perf_counter()
        frames = 0
        processed = 0
        max_dets = []
        alarm_frames = 0
        total = 0
        fps_src = 25.0
        error = ""
        try:
            if isinstance(self.source, int):
                cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(str(self.source))
            if not cap.isOpened():
                self.failed.emit("无法打开视频源，请检查文件格式或摄像头权限。")
                return
            fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            skip = 1
            if self.mode == "视频":
                skip = max(1, int(round(fps_src / 20.0)))
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    break
                frames += 1
                if frames % skip != 0:
                    continue
                result = self.detector.infer(frame)
                processed += 1
                self.frame_ready.emit(bgr_to_qimage(result.annotated), result.detections, result.elapsed_ms, frames, total)
                if total > 0:
                    self.progress.emit(frames, total)
                if result.detections:
                    alarm_frames += 1
                    if len(result.detections) > len(max_dets):
                        max_dets = result.detections
                    if self._snapshot is None:
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        path = RECORD_DIR / f"{stamp}_{self.mode}.jpg"
                        if save_bgr(path, result.annotated):
                            self._snapshot = str(path)
        except Exception as exc:
            error = str(exc)
        finally:
            if cap is not None:
                cap.release()
        elapsed = time.perf_counter() - started
        summary = {
            "mode": self.mode,
            "source": "摄像头 0" if isinstance(self.source, int) else str(self.source),
            "model": self.model_name,
            "frames": frames,
            "processed": processed,
            "elapsed_s": elapsed,
            "fps": processed / elapsed if elapsed > 0 else 0,
            "alarm_frames": alarm_frames,
            "max_detections": [d.as_dict() for d in max_dets],
            "snapshot": self._snapshot or "",
            "error": error,
        }
        self.finished_summary.emit(summary)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_TITLE}  v{APP_VERSION}")
        icon_path = Path(__file__).resolve().parents[2] / "assets" / "logo.png"
        if icon_path.exists():
            from PyQt5.QtGui import QIcon
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(1440, 900)
        self.setMinimumSize(1180, 760)
        self.settings = QSettings("XrayGuard", "Desktop")
        self.store = RecordStore()
        self.detector = None
        self.worker = None
        self.current_model_key = None
        self.current_mode = "图片"
        self.current_source = ""
        self.last_dets = []
        self.last_result = None
        self.last_qimage = None
        self.last_snapshot = None
        self.last_elapsed = 0.0
        self.record_saved = True
        self._last_beep = 0.0
        self._last_sig = None
        self._frame_time = 0.0
        self._build_ui()
        QApplication.instance().setStyleSheet(QSS)
        self._init_models()
        self._refresh_records()
        self._refresh_model_page()
        geo = self.settings.value("geometry")
        if geo:
            self.restoreGeometry(geo)

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_sidebar())

        main = QWidget()
        main_lay = QVBoxLayout(main)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)
        main_lay.addWidget(self._build_topbar())
        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_workbench())
        self.stack.addWidget(self._build_records_page())
        self.stack.addWidget(self._build_models_page())
        self.stack.addWidget(self._build_help_page())
        main_lay.addWidget(self.stack, 1)
        outer.addWidget(main, 1)

        self.status_label = QLabel("就绪")
        self.runtime_label = QLabel("设备：—   |   模型：—")
        self.statusBar().addWidget(self.status_label, 1)
        self.statusBar().addPermanentWidget(self.runtime_label)
        self.statusBar().setSizeGripEnabled(False)

        for key, slot in (("Ctrl+O", self.open_image), ("Ctrl+Shift+O", self.open_video), ("Ctrl+L", self.open_camera)):
            shortcut = QShortcut(key, self)
            shortcut.activated.connect(slot)

    def _build_sidebar(self):
        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(238)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(16, 22, 16, 18)
        lay.setSpacing(6)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        mark = QLabel("XG")
        mark.setFixedSize(40, 40)
        mark.setAlignment(Qt.AlignCenter)
        mark.setStyleSheet("background:#0E7490;color:#FFFFFF;border-radius:10px;font-size:15px;font-weight:700;")
        brand_row.addWidget(mark)
        text_box = QVBoxLayout()
        text_box.setSpacing(0)
        title = QLabel("XrayGuard")
        title.setObjectName("Brand")
        sub = QLabel("X 光安检智能识别")
        sub.setObjectName("BrandSub")
        text_box.addWidget(title)
        text_box.addWidget(sub)
        brand_row.addLayout(text_box)
        brand_row.addStretch(1)
        lay.addLayout(brand_row)
        lay.addSpacing(26)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        items = [("检测工作台", 0), ("检测记录", 1), ("模型与指标", 2), ("使用说明", 3)]
        for text, idx in items:
            btn = QPushButton(text)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setMinimumHeight(42)
            self.nav_group.addButton(btn, idx)
            btn.clicked.connect(lambda checked, i=idx: self._switch_page(i))
            lay.addWidget(btn)
            if idx == 0:
                btn.setChecked(True)
        lay.addStretch(1)

        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet("background:#1E293B;")
        lay.addWidget(line)
        lay.addSpacing(10)
        tip = QLabel("6 类管制物品  ·  YOLO 检测")
        tip.setObjectName("SideVersion")
        ver = QLabel(f"版本 {APP_VERSION}  ·  本地推理")
        ver.setObjectName("SideVersion")
        lay.addWidget(tip)
        lay.addWidget(ver)
        return side

    def _build_topbar(self):
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(78)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(22, 10, 22, 10)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self.page_title = QLabel("检测工作台")
        self.page_title.setObjectName("PageTitle")
        self.page_hint = QLabel("导入 X 光图像、视频或摄像头画面，系统自动标注管制物品")
        self.page_hint.setObjectName("PageHint")
        title_box.addWidget(self.page_title)
        title_box.addWidget(self.page_hint)
        lay.addLayout(title_box)
        lay.addStretch(1)

        lay.addWidget(QLabel("模型"))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(178)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        lay.addWidget(self.model_combo)
        lay.addSpacing(8)
        lay.addWidget(QLabel("设备"))
        self.device_combo = QComboBox()
        self.device_combo.addItems(["自动", "CPU", "GPU"])
        self.device_combo.setMinimumWidth(82)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        lay.addWidget(self.device_combo)
        lay.addSpacing(6)
        self.reload_btn = make_button("重新加载", "ghost")
        self.reload_btn.setToolTip("重新加载当前模型")
        self.reload_btn.clicked.connect(self._load_current_model)
        lay.addWidget(self.reload_btn)
        return bar

    def _page(self):
        page = QWidget()
        page.setObjectName("Page")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)
        return page, lay

    def _build_workbench(self):
        page, lay = self._page()

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.btn_image = make_button("图片检测", "primary")
        self.btn_video = make_button("视频检测")
        self.btn_camera = make_button("摄像头检测")
        self.btn_stop = make_button("停止", "danger")
        self.btn_stop.setEnabled(False)
        self.btn_image.clicked.connect(self.open_image)
        self.btn_video.clicked.connect(self.open_video)
        self.btn_camera.clicked.connect(self.open_camera)
        self.btn_stop.clicked.connect(self.stop_detection)
        bar.addWidget(self.btn_image)
        bar.addWidget(self.btn_video)
        bar.addWidget(self.btn_camera)
        bar.addWidget(self.btn_stop)
        bar.addStretch(1)
        self.auto_save = QCheckBox("自动保存检测记录")
        self.auto_save.setChecked(True)
        bar.addWidget(self.auto_save)
        lay.addLayout(bar)

        content = QHBoxLayout()
        content.setSpacing(12)
        left = Card()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(12, 10, 12, 12)
        left_lay.setSpacing(8)
        head = QHBoxLayout()
        self.source_label = QLabel("未选择检测源")
        self.source_label.setObjectName("CardTitle")
        self.res_label = QLabel("—")
        self.res_label.setObjectName("Muted")
        head.addWidget(self.source_label)
        head.addStretch(1)
        head.addWidget(self.res_label)
        left_lay.addLayout(head)
        self.preview = PreviewLabel()
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left_lay.addWidget(self.preview, 1)
        self.progress = QProgressBar()
        self.progress.setMaximum(100)
        self.progress.setValue(0)
        self.progress.setFixedHeight(6)
        self.progress.setTextVisible(False)
        left_lay.addWidget(self.progress)
        self.mode_hint = QLabel("支持 PNG / JPG / BMP / TIFF；视频支持 MP4 / AVI / MOV")
        self.mode_hint.setObjectName("Muted")
        left_lay.addWidget(self.mode_hint)
        content.addWidget(left, 1)

        right = QWidget()
        right.setFixedWidth(392)
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(10)

        self.status_card = QFrame()
        self.status_card.setObjectName("StatusCard")
        self.status_card.setProperty("state", "idle")
        sc = QVBoxLayout(self.status_card)
        sc.setContentsMargins(16, 12, 16, 12)
        sc.setSpacing(3)
        self.status_title = QLabel("等待检测")
        self.status_title.setObjectName("StatusTitle")
        self.status_sub = QLabel("选择一种检测方式开始，检出管制物品时将自动告警")
        self.status_sub.setObjectName("StatusSub")
        self.status_sub.setWordWrap(True)
        sc.addWidget(self.status_title)
        sc.addWidget(self.status_sub)
        right_lay.addWidget(self.status_card)

        metrics = QHBoxLayout()
        metrics.setSpacing(8)
        self.metric_total = MetricCard("目标数量", "0", "件")
        self.metric_conf = MetricCard("最高置信度", "—", "")
        self.metric_ms = MetricCard("推理耗时", "—", "ms")
        metrics.addWidget(self.metric_total)
        metrics.addWidget(self.metric_conf)
        metrics.addWidget(self.metric_ms)
        right_lay.addLayout(metrics)

        self.chip_box = QWidget()
        self.chip_lay = QHBoxLayout(self.chip_box)
        self.chip_lay.setContentsMargins(0, 0, 0, 0)
        self.chip_lay.setSpacing(6)
        right_lay.addWidget(self.chip_box)

        detail = Card()
        dl = QVBoxLayout(detail)
        dl.setContentsMargins(12, 10, 12, 10)
        dl.setSpacing(6)
        dhead = QHBoxLayout()
        t = QLabel("检测明细")
        t.setObjectName("CardTitle")
        dhead.addWidget(t)
        dhead.addStretch(1)
        self.detail_count = QLabel("0 条")
        self.detail_count.setObjectName("Muted")
        dhead.addWidget(self.detail_count)
        dl.addLayout(dhead)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["类别", "置信度", "位置 (x1, y1, x2, y2)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setMinimumHeight(170)
        dl.addWidget(self.table)
        right_lay.addWidget(detail, 1)

        params = Card()
        pl = QGridLayout(params)
        pl.setContentsMargins(12, 10, 12, 10)
        pl.setHorizontalSpacing(10)
        pl.setVerticalSpacing(6)
        pl.addWidget(QLabel("置信度阈值"), 0, 0)
        self.conf_value = QLabel("0.25")
        self.conf_value.setObjectName("Muted")
        pl.addWidget(self.conf_value, 0, 1, Qt.AlignRight)
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(5, 95)
        self.conf_slider.setValue(25)
        self.conf_slider.valueChanged.connect(self._on_params_changed)
        pl.addWidget(self.conf_slider, 1, 0, 1, 2)
        pl.addWidget(QLabel("IoU 阈值"), 2, 0)
        self.iou_value = QLabel("0.45")
        self.iou_value.setObjectName("Muted")
        pl.addWidget(self.iou_value, 2, 1, Qt.AlignRight)
        self.iou_slider = QSlider(Qt.Horizontal)
        self.iou_slider.setRange(10, 90)
        self.iou_slider.setValue(45)
        self.iou_slider.valueChanged.connect(self._on_params_changed)
        pl.addWidget(self.iou_slider, 3, 0, 1, 2)
        right_lay.addWidget(params)

        actions = QHBoxLayout()
        self.btn_save = make_button("保存本次记录")
        self.btn_export = make_button("导出标注图", "ghost")
        self.btn_save.clicked.connect(self.save_current_record)
        self.btn_export.clicked.connect(self.export_annotated)
        actions.addWidget(self.btn_save)
        actions.addWidget(self.btn_export)
        right_lay.addLayout(actions)
        content.addWidget(right)
        lay.addLayout(content, 1)
        return page

    def _build_records_page(self):
        page, lay = self._page()
        stats = QHBoxLayout()
        self.stat_total = MetricCard("累计记录", "0", "条")
        self.stat_alarm = MetricCard("告警记录", "0", "条")
        self.stat_today = MetricCard("今日检测", "0", "次")
        for w in (self.stat_total, self.stat_alarm, self.stat_today):
            w.setMaximumHeight(76)
            stats.addWidget(w)
        stats.addStretch(1)
        lay.addLayout(stats)

        tools = QHBoxLayout()
        self.filter_mode = QComboBox()
        self.filter_mode.addItems(["全部", "图片", "视频", "摄像头"])
        self.filter_mode.currentIndexChanged.connect(self._refresh_records)
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("按来源、类别或模型检索")
        self.search_box.setMaximumWidth(260)
        self.search_box.returnPressed.connect(self._refresh_records)
        btn_refresh = make_button("刷新")
        btn_export = make_button("导出 CSV")
        btn_del = make_button("删除选中", "danger")
        btn_clear = make_button("清空记录", "ghost")
        btn_refresh.clicked.connect(self._refresh_records)
        btn_export.clicked.connect(self.export_records)
        btn_del.clicked.connect(self.delete_selected_record)
        btn_clear.clicked.connect(self.clear_records)
        tools.addWidget(self.filter_mode)
        tools.addWidget(self.search_box)
        tools.addWidget(btn_refresh)
        tools.addStretch(1)
        tools.addWidget(btn_export)
        tools.addWidget(btn_del)
        tools.addWidget(btn_clear)
        lay.addLayout(tools)

        card = Card()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 10, 12, 10)
        self.record_table = QTableWidget(0, 9)
        self.record_table.setHorizontalHeaderLabels(["ID", "时间", "模式", "来源", "模型", "目标数", "类别摘要", "最高置信度", "耗时(ms)"])
        self.record_table.verticalHeader().setVisible(False)
        self.record_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.record_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.record_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.record_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.record_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.record_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        self.record_table.doubleClicked.connect(self.open_record_snapshot)
        cl.addWidget(self.record_table)
        lay.addWidget(card, 1)
        return page

    def _build_models_page(self):
        page, lay = self._page()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(12)

        grid = QGridLayout()
        grid.setSpacing(12)
        self.model_cards = {}
        for i, spec in enumerate(MODEL_SPECS):
            card = Card()
            cl = QVBoxLayout(card)
            cl.setContentsMargins(16, 12, 16, 12)
            cl.setSpacing(4)
            top = QHBoxLayout()
            name = QLabel(spec["name"])
            name.setObjectName("CardTitle")
            state = QLabel("未部署")
            state.setObjectName("Muted")
            top.addWidget(name)
            top.addStretch(1)
            top.addWidget(state)
            cl.addLayout(top)
            note = QLabel(spec["note"])
            note.setObjectName("Muted")
            cl.addWidget(note)
            metric = QLabel("mAP@0.5  —")
            metric.setStyleSheet("font-size:16px;font-weight:700;color:#0F172A;")
            cl.addWidget(metric)
            btn = make_button("设为当前模型", "ghost")
            btn.clicked.connect(lambda checked, k=spec["key"]: self._select_model(k))
            cl.addWidget(btn)
            grid.addWidget(card, i // 2, i % 2)
            self.model_cards[spec["key"]] = {"card": card, "state": state, "metric": metric, "button": btn, "name": name}
        bl.addLayout(grid)

        table_card = Card()
        tl = QVBoxLayout(table_card)
        tl.setContentsMargins(14, 10, 14, 12)
        tl.addWidget(self._section_label("测试集性能对比"))
        self.metric_table = QTableWidget(0, 7)
        self.metric_table.setHorizontalHeaderLabels(["模型", "精确率", "召回率", "mAP@0.5", "mAP@0.5:0.95", "参数量(M)", "单张耗时(ms)"])
        self.metric_table.verticalHeader().setVisible(False)
        self.metric_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.metric_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.metric_table.setMinimumHeight(190)
        tl.addWidget(self.metric_table)
        bl.addWidget(table_card)

        class_card = Card()
        cl = QVBoxLayout(class_card)
        cl.setContentsMargins(14, 10, 14, 12)
        cl.addWidget(self._section_label("类别体系"))
        ct = QTableWidget(len(CLASS_NAMES), 3)
        ct.setHorizontalHeaderLabels(["类别", "中文名称", "说明"])
        ct.verticalHeader().setVisible(False)
        ct.setEditTriggers(QAbstractItemView.NoEditTriggers)
        ct.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        ct.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        for i, key in enumerate(CLASS_NAMES):
            ct.setItem(i, 0, QTableWidgetItem(key))
            ct.setItem(i, 1, QTableWidgetItem(CLASS_CN[key]))
            ct.setItem(i, 2, QTableWidgetItem(CLASS_DESC[key]))
        ct.setMinimumHeight(230)
        cl.addWidget(ct)
        bl.addWidget(class_card)
        bl.addStretch(1)
        scroll.setWidget(body)
        lay.addWidget(scroll, 1)
        return page

    def _build_help_page(self):
        page, lay = self._page()
        card = Card()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(18, 14, 18, 14)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setHtml(
            """
            <style>
              body { font-family: 'Microsoft YaHei UI'; font-size: 13px; line-height: 1.8; color: #1F2937; }
              h2 { font-size: 17px; margin: 4px 0 8px 0; }
              h3 { font-size: 14px; margin: 14px 0 4px 0; }
              td { padding: 3px 14px 3px 0; }
              code { font-family: Consolas; background: #F1F5F9; padding: 1px 4px; }
            </style>
            <h2>使用说明</h2>
            <p>系统面向地铁、机场等 X 光安检场景，对图像中的管制刀具、剪刀、枪支、打火机、喷雾罐和烟花爆竹进行自动定位与告警。所有推理均在本地完成，检测记录与截图保存在程序目录的 <code>data</code> 文件夹中。</p>
            <h3>三种检测方式</h3>
            <p>图片检测：支持 PNG、JPG、BMP、TIFF，选择文件后立即输出检测框、类别和置信度。</p>
            <p>视频检测：支持 MP4、AVI、MOV 等常见格式，按约 20 FPS 抽帧推理，播放结束后生成一条汇总记录。</p>
            <p>摄像头检测：调用本机默认摄像头，适合现场演示；再次点击“停止”结束本次检测。</p>
            <h3>参数建议</h3>
            <p>置信度阈值默认 0.25。漏检较多时可降至 0.15～0.20；误检较多时可提高到 0.35～0.50。IoU 阈值默认 0.45，重叠目标较多时可适当提高。</p>
            <h3>记录与导出</h3>
            <p>勾选“自动保存检测记录”后，每次检测都会写入本地 SQLite 数据库。检测记录页支持按模式筛选、关键词检索、CSV 导出和截图回看。</p>
            <h3>运行环境</h3>
            <p>Python 3.9 及以上，PyQt5 5.15，Ultralytics 8.x。推荐使用 NVIDIA GPU；无 GPU 时自动切换 CPU，但视频帧率会明显下降。</p>
            <h3>注意事项</h3>
            <p>本系统仅作为课程设计与辅助筛查工具，检测结果不能替代安检人员的人工判图。对报警目标应结合多角度图像复核，避免漏检和误判。</p>
            """
        )
        cl.addWidget(browser)
        lay.addWidget(card, 1)
        return page

    def _section_label(self, text):
        label = QLabel(text)
        label.setObjectName("CardTitle")
        return label

    def _switch_page(self, idx):
        self.stack.setCurrentIndex(idx)
        titles = [
            ("检测工作台", "导入 X 光图像、视频或摄像头画面，系统自动标注管制物品"),
            ("检测记录", "所有检测结果、告警截图与耗时数据保存在本地数据库中"),
            ("模型与指标", "三种基线、注意力实验与 TTA 模型的测试集表现"),
            ("使用说明", "运行方式、参数建议与注意事项"),
        ]
        self.page_title.setText(titles[idx][0])
        self.page_hint.setText(titles[idx][1])
        btn = self.nav_group.button(idx)
        if btn:
            btn.setChecked(True)
        if idx == 1:
            self._refresh_records()
        elif idx == 2:
            self._refresh_model_page()

    def _init_models(self):
        self.model_combo.blockSignals(True)
        rows = available_models()
        default_index = 0
        for i, row in enumerate(rows):
            suffix = "" if row["exists"] else "  (未部署)"
            self.model_combo.addItem(row["name"] + suffix, row["key"])
            if row["exists"] and row["key"] == "yolo11n_tta":
                default_index = i
        if not rows[default_index]["exists"]:
            for i, row in enumerate(rows):
                if row["exists"]:
                    default_index = i
                    break
        self.model_combo.setCurrentIndex(default_index)
        self.model_combo.blockSignals(False)
        self._load_current_model()

    def _device_value(self):
        text = self.device_combo.currentText()
        if text == "CPU":
            return "cpu"
        if text == "GPU":
            return "0"
        return "auto"

    def _on_device_changed(self):
        if self.detector is not None:
            self._load_current_model()

    def _on_model_changed(self):
        self._load_current_model()

    def _load_current_model(self):
        key = self.model_combo.currentData()
        if not key:
            return
        row = next((r for r in available_models() if r["key"] == key), None)
        if row is None or not row["exists"]:
            self._set_status("idle", "模型未部署", f"未找到 {row['file'] if row else key}，请将权重放入 models 目录。")
            return
        if self.worker is not None and self.worker.isRunning():
            self.stop_detection()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            det = Detector(row["path"], device=self._device_value(), conf=self.conf_slider.value() / 100.0, iou=self.iou_slider.value() / 100.0, augment=row.get("augment", False))
            det.load()
            self.detector = det
            self.current_model_key = key
            self.runtime_label.setText(f"设备：{'CUDA' if det.device != 'cpu' else 'CPU'}   |   模型：{row['name']}")
            self.status_label.setText(f"{row['name']} 加载完成")
            self._set_status("idle", "模型已就绪", f"当前模型 {row['name']}，可开始图片、视频或摄像头检测。")
            self._refresh_model_page()
        except Exception as exc:
            self.detector = None
            self._set_status("idle", "模型加载失败", str(exc))
            QMessageBox.critical(self, "模型加载失败", f"无法加载模型：\n{exc}")
        finally:
            QApplication.restoreOverrideCursor()

    def _set_status(self, state, title, sub):
        self.status_card.setProperty("state", state)
        self.status_card.style().unpolish(self.status_card)
        self.status_card.style().polish(self.status_card)
        self.status_title.setText(title)
        self.status_sub.setText(sub)
        color = {"alarm": "#B91C1C", "safe": "#0F766E", "idle": "#0F172A"}.get(state, "#0F172A")
        self.status_title.setStyleSheet(f"color:{color};")

    def _on_params_changed(self):
        self.conf_value.setText(f"{self.conf_slider.value()/100:.2f}")
        self.iou_value.setText(f"{self.iou_slider.value()/100:.2f}")
        if self.detector is not None:
            self.detector.set_params(self.conf_slider.value() / 100.0, self.iou_slider.value() / 100.0)

    def _set_source(self, text, frame=None):
        self.source_label.setText(text)
        if frame is not None:
            h, w = frame.shape[:2]
            self.res_label.setText(f"{w} × {h}")

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择 X 光安检图像", "", "图像文件 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not path:
            return
        self.detect_image_path(path)

    def detect_image_path(self, path):
        if self.detector is None:
            QMessageBox.warning(self, "模型未就绪", "请先选择并加载一个可用模型。")
            return
        self._stop_worker()
        frame = read_image(path)
        if frame is None:
            QMessageBox.warning(self, "读取失败", "无法读取该图像文件。")
            return
        self.current_mode = "图片"
        self.current_source = path
        self.last_snapshot = None
        self._set_source(Path(path).name, frame)
        self.preview.clear_image("正在检测…")
        QApplication.processEvents()
        try:
            result = self.detector.infer(frame)
        except Exception as exc:
            QMessageBox.critical(self, "检测失败", str(exc))
            return
        self.last_result = result
        self.last_dets = result.detections
        self.last_elapsed = result.elapsed_ms
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        snapshot = None
        if result.detections:
            path_snap = RECORD_DIR / f"{stamp}_图片.jpg"
            if save_bgr(path_snap, result.annotated):
                snapshot = str(path_snap)
        self.last_snapshot = snapshot
        self.last_qimage = bgr_to_qimage(result.annotated)
        self.preview.set_image(self.last_qimage)
        self._update_detection_ui(result.detections, result.elapsed_ms, result.image_size)
        self._save_record_for(result.detections, result.elapsed_ms, snapshot)
        self.progress.setValue(100)
        self.status_label.setText(f"图片检测完成，用时 {result.elapsed_ms:.1f} ms")

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择安检视频", "", "视频文件 (*.mp4 *.avi *.mov *.mkv *.wmv *.m4v)")
        if not path:
            return
        self.current_mode = "视频"
        self.current_source = path
        self._set_source(Path(path).name)
        self._start_worker(path, "视频")

    def open_camera(self):
        self.current_mode = "摄像头"
        self.current_source = "摄像头 0"
        self._set_source("摄像头 0")
        self._start_worker(0, "摄像头")

    def _start_worker(self, source, mode):
        if self.detector is None:
            QMessageBox.warning(self, "模型未就绪", "请先选择并加载一个可用模型。")
            return
        if self.worker is not None and self.worker.isRunning():
            return
        self.last_dets = []
        self.last_result = None
        self.last_snapshot = None
        self.last_qimage = None
        self.record_saved = False
        self._last_sig = None
        self.progress.setValue(0)
        self.preview.clear_image("正在连接视频源…")
        self.table.setRowCount(0)
        self._clear_chips()
        self._set_status("idle", "正在检测", f"{mode}检测已启动，检出管制物品时自动告警。")
        self.worker = CaptureWorker(self.detector, source, mode, self.model_combo.currentText())
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_summary.connect(self._on_worker_done)
        self.worker.failed.connect(self._on_worker_error)
        self.worker.start()
        self.btn_image.setEnabled(False)
        self.btn_video.setEnabled(False)
        self.btn_camera.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.status_label.setText(f"{mode}检测运行中…")

    def stop_detection(self):
        if self.worker is not None:
            self.worker.stop()
            self.status_label.setText("正在停止检测…")

    def _stop_worker(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(2500)

    def _on_progress(self, idx, total):
        if total > 0:
            self.progress.setValue(min(100, int(idx * 100 / total)))

    def _on_frame(self, qimg, dets, elapsed_ms, idx, total):
        self.last_qimage = qimg
        self.last_dets = dets
        self.last_elapsed = elapsed_ms
        self.preview.set_image(qimg)
        if self.res_label.text() == "—":
            self.res_label.setText(f"{qimg.width()} × {qimg.height()}")
        self._update_detection_ui(dets, elapsed_ms, (qimg.width(), qimg.height()), light=True)
        if total > 0:
            self.progress.setValue(min(100, int(idx * 100 / total)))
        self.runtime_label.setText(f"设备：{'CUDA' if self.detector and self.detector.device != 'cpu' else 'CPU'}   |   模型：{self.model_combo.currentText()}   |   帧：{idx}")

    def _update_detection_ui(self, dets, elapsed_ms, image_size, light=False):
        n = len(dets)
        max_conf = max((d.confidence for d in dets), default=0.0)
        self.metric_total.set_value(n, "件")
        self.metric_conf.set_value(f"{max_conf:.2f}" if n else "—")
        self.metric_ms.set_value(f"{elapsed_ms:.1f}" if elapsed_ms else "—")
        self.detail_count.setText(f"{n} 条")
        if n:
            self._set_status("alarm", f"发现 {n} 件管制物品", "系统已标记目标位置，请立即人工复核并按规定处置。")
            if time.time() - self._last_beep > 2.0:
                QApplication.beep()
                self._last_beep = time.time()
        else:
            self._set_status("safe", "未发现管制物品", "当前画面未检出目标，可继续检测或调整置信度阈值。")
        sig = tuple((d.class_name, round(d.confidence, 2), tuple(round(v) for v in d.bbox)) for d in dets)
        if sig == self._last_sig and light:
            return
        self._last_sig = sig
        self.table.setRowCount(n)
        for i, d in enumerate(dets):
            self.table.setItem(i, 0, QTableWidgetItem(d.class_cn))
            self.table.setItem(i, 1, QTableWidgetItem(f"{d.confidence:.3f}"))
            x1, y1, x2, y2 = [int(v) for v in d.bbox]
            self.table.setItem(i, 2, QTableWidgetItem(f"{x1}, {y1}, {x2}, {y2}"))
        self._update_chips(dets)

    def _clear_chips(self):
        while self.chip_lay.count():
            item = self.chip_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _update_chips(self, dets):
        self._clear_chips()
        counts = {}
        for d in dets:
            counts[d.class_cn] = counts.get(d.class_cn, 0) + 1
        if not counts:
            label = QLabel("暂无检出目标")
            label.setObjectName("Chip")
            self.chip_lay.addWidget(label)
        else:
            for name, count in sorted(counts.items(), key=lambda x: -x[1]):
                label = QLabel(f"{name} ×{count}")
                label.setObjectName("Chip")
                self.chip_lay.addWidget(label)
        self.chip_lay.addStretch(1)

    def _save_record_for(self, dets, elapsed_ms, snapshot):
        if not self.auto_save.isChecked():
            self.record_saved = False
            return
        self.store.add(self.current_mode, self.current_source, self.model_combo.currentText(), dets, elapsed_ms, snapshot)
        self.record_saved = True
        self._refresh_records()

    def save_current_record(self):
        if not self.last_dets and self.last_result is None:
            QMessageBox.information(self, "暂无结果", "当前没有可保存的检测结果。")
            return
        if self.record_saved:
            QMessageBox.information(self, "已保存", "本次检测记录已经保存。")
            return
        self.store.add(self.current_mode, self.current_source, self.model_combo.currentText(), self.last_dets, self.last_elapsed, self.last_snapshot)
        self.record_saved = True
        self._refresh_records()
        self.status_label.setText("检测记录已保存")

    def export_annotated(self):
        if self.last_qimage is None:
            QMessageBox.information(self, "暂无图像", "请先完成一次检测。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出标注图", f"detection_{datetime.now():%Y%m%d_%H%M%S}.jpg", "JPEG 图像 (*.jpg)")
        if not path:
            return
        if self.last_qimage.save(path, "JPG", 94):
            self.status_label.setText(f"标注图已保存：{path}")

    def _on_worker_done(self, summary):
        self.btn_image.setEnabled(True)
        self.btn_video.setEnabled(True)
        self.btn_camera.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress.setValue(100)
        if summary.get("error"):
            self.status_label.setText(f"检测异常结束：{summary['error']}")
        dets = [
            SimpleNamespace(class_name=d.get("class_name", ""), class_cn=d.get("class_cn", ""), confidence=float(d.get("confidence", 0)), bbox=d.get("bbox", []))
            for d in summary.get("max_detections", [])
        ]
        self.last_dets = dets
        self.last_elapsed = summary.get("elapsed_s", 0) * 1000
        self.last_snapshot = summary.get("snapshot") or None
        if self.auto_save.isChecked():
            self.store.add(summary.get("mode", self.current_mode), summary.get("source", self.current_source), summary.get("model", self.model_combo.currentText()), dets, self.last_elapsed, self.last_snapshot)
            self.record_saved = True
            self._refresh_records()
        else:
            self.record_saved = False
        n = len(dets)
        if n:
            self._set_status("alarm", f"检测完成，发现 {n} 件管制物品", f"共处理 {summary.get('frames',0)} 帧，用时 {summary.get('elapsed_s',0):.1f} s。")
        else:
            self._set_status("safe", "检测完成，未发现管制物品", f"共处理 {summary.get('frames',0)} 帧，用时 {summary.get('elapsed_s',0):.1f} s。")
        self.status_label.setText(f"{summary.get('mode')}检测结束：{summary.get('frames',0)} 帧，{summary.get('fps',0):.1f} FPS")
        self.runtime_label.setText(f"设备：{'CUDA' if self.detector and self.detector.device != 'cpu' else 'CPU'}   |   模型：{summary.get('model','')}")
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None

    def _on_worker_error(self, msg):
        self.btn_image.setEnabled(True)
        self.btn_video.setEnabled(True)
        self.btn_camera.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._set_status("idle", "视频源打开失败", msg)
        self.status_label.setText(msg)
        QMessageBox.warning(self, "检测失败", msg)
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None

    def _refresh_records(self):
        rows = self.store.list(
            mode=self.filter_mode.currentText() if hasattr(self, "filter_mode") else None,
            keyword=self.search_box.text().strip() if hasattr(self, "search_box") else None,
        )
        if not hasattr(self, "record_table"):
            return
        self.record_table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            vals = [
                row["id"], row["ts"], row["mode"], Path(row["source"]).name if row["source"] and not str(row["source"]).startswith("摄像头") else row["source"],
                row["model"], row["total"], row["classes"], f"{row['max_conf']:.2f}" if row["max_conf"] else "—", f"{row['elapsed_ms']:.0f}",
            ]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(str(v))
                if j in (0, 5, 7, 8):
                    item.setTextAlignment(Qt.AlignCenter)
                if j == 0:
                    item.setData(Qt.UserRole, row["id"])
                self.record_table.setItem(i, j, item)
        self.record_table.resizeRowsToContents()
        stats = self.store.stats()
        self.stat_total.set_value(stats["total"], "条")
        self.stat_alarm.set_value(stats["alarms"], "条")
        today = datetime.now().strftime("%Y-%m-%d")
        self.stat_today.set_value(sum(1 for r in rows if str(r["ts"]).startswith(today)), "次")

    def open_record_snapshot(self):
        row = self.record_table.currentRow()
        if row < 0:
            return
        rid = self.record_table.item(row, 0).data(Qt.UserRole)
        rows = [r for r in self.store.list(limit=10000) if r["id"] == rid]
        if not rows:
            return
        snap = rows[0].get("snapshot")
        if not snap or not Path(snap).exists():
            QMessageBox.information(self, "无截图", "该记录没有关联的告警截图。")
            return
        img = read_image(snap)
        if img is None:
            QMessageBox.warning(self, "读取失败", "截图文件无法读取。")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(f"检测截图 - 记录 {rid}")
        dlg.resize(980, 700)
        lay = QVBoxLayout(dlg)
        preview = PreviewLabel()
        preview.set_image(bgr_to_qimage(img))
        lay.addWidget(preview)
        close = make_button("关闭", "primary")
        close.clicked.connect(dlg.accept)
        lay.addWidget(close, 0, Qt.AlignRight)
        dlg.exec_()

    def delete_selected_record(self):
        row = self.record_table.currentRow()
        if row < 0:
            return
        rid = self.record_table.item(row, 0).data(Qt.UserRole)
        self.store.delete(rid)
        self._refresh_records()
        self.status_label.setText(f"已删除记录 {rid}")

    def clear_records(self):
        if QMessageBox.question(self, "确认清空", "确定清空全部检测记录吗？该操作不可撤销。") != QMessageBox.Yes:
            return
        self.store.clear()
        self._refresh_records()
        self.status_label.setText("检测记录已清空")

    def export_records(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出检测记录", f"检测记录_{datetime.now():%Y%m%d}.csv", "CSV 文件 (*.csv)")
        if not path:
            return
        n = self.store.export_csv(path)
        self.status_label.setText(f"已导出 {n} 条记录")

    def _refresh_model_page(self):
        if not hasattr(self, "metric_table"):
            return
        summary = {}
        path = RESULT_DIR / "summary.json"
        if path.exists():
            try:
                summary = json.load(open(path, encoding="utf-8"))
            except Exception:
                summary = {}
        models = {m.get("key"): m for m in summary.get("models", [])}
        rows = summary.get("models", [])
        self.metric_table.setRowCount(len(rows))
        for i, m in enumerate(rows):
            vals = [
                m.get("name", ""), f"{m.get('precision',0):.3f}", f"{m.get('recall',0):.3f}",
                f"{m.get('map50',0):.3f}", f"{m.get('map50_95',0):.3f}", f"{m.get('params_m',0):.2f}", f"{m.get('latency_ms',0):.2f}",
            ]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(str(v))
                item.setTextAlignment(Qt.AlignCenter)
                self.metric_table.setItem(i, j, item)
        for spec in MODEL_SPECS:
            card = self.model_cards[spec["key"]]
            m = models.get(spec["key"])
            exists = (MODEL_DIR / spec["file"]).exists()
            card["state"].setText("已部署" if exists else "未部署")
            if m:
                card["metric"].setText(f"mAP@0.5  {m.get('map50', 0):.3f}")
            else:
                card["metric"].setText("mAP@0.5  —")
            active = spec["key"] == self.current_model_key
            card["card"].setStyleSheet("QFrame#Card { border: 2px solid #0E7490; }" if active else "")
            card["button"].setText("当前模型" if active else "设为当前模型")
            card["button"].setEnabled(not active and exists)

    def _select_model(self, key):
        for i in range(self.model_combo.count()):
            if self.model_combo.itemData(i) == key:
                self.model_combo.setCurrentIndex(i)
                self._switch_page(0)
                return

    def closeEvent(self, event):
        self.settings.setValue("geometry", self.saveGeometry())
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(2000)
        event.accept()
