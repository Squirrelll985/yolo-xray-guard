from __future__ import annotations

from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen
from PyQt5.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout


def make_button(text, role=None, parent=None):
    btn = QPushButton(text, parent)
    btn.setCursor(Qt.PointingHandCursor)
    if role:
        btn.setProperty("role", role)
    btn.setMinimumHeight(34)
    return btn


class Card(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setProperty("card", True)


class MetricCard(Card):
    def __init__(self, title, value="—", unit="", parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(2)
        self.title = QLabel(title)
        self.title.setObjectName("MetricTitle")
        row = QHBoxLayout()
        row.setSpacing(4)
        self.value = QLabel(value)
        self.value.setObjectName("MetricValue")
        self.unit = QLabel(unit)
        self.unit.setObjectName("MetricUnit")
        self.unit.setAlignment(Qt.AlignBottom)
        row.addWidget(self.value)
        row.addWidget(self.unit)
        row.addStretch(1)
        lay.addWidget(self.title)
        lay.addLayout(row)

    def set_value(self, value, unit=None):
        self.value.setText(str(value))
        if unit is not None:
            self.unit.setText(unit)


class PreviewLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(QSize(480, 320))
        self.setAlignment(Qt.AlignCenter)
        self.setObjectName("Preview")
        self._image = None
        self._placeholder = "拖入图片，或点击下方“图片检测”"
        self.setStyleSheet("QLabel#Preview { background: #0B1220; border-radius: 8px; color: #94A3B8; font-size: 14px; }")

    def set_image(self, image: QImage):
        self._image = image
        self.update()

    def clear_image(self, text=None):
        self._image = None
        if text:
            self._placeholder = text
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        rect = self.rect()
        if self._image is None or self._image.isNull():
            painter.setPen(QPen(QColor("#64748B")))
            f = QFont("Microsoft YaHei UI", 11)
            painter.setFont(f)
            painter.drawText(rect, Qt.AlignCenter, self._placeholder)
            return
        scaled = self._image.scaled(rect.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        x = (rect.width() - scaled.width()) // 2
        y = (rect.height() - scaled.height()) // 2
        painter.drawImage(x, y, scaled)
