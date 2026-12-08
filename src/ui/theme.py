COLORS = {
    "bg": "#F1F5F9",
    "sidebar": "#0B1220",
    "sidebar_hover": "#16233A",
    "accent": "#0E7490",
    "accent_dark": "#155E75",
    "text": "#1F2937",
    "muted": "#64748B",
    "border": "#E2E8F0",
    "danger": "#DC2626",
    "warning": "#D97706",
    "success": "#0F766E",
}

QSS = """
* {
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI";
    font-size: 13px;
    color: #1F2937;
}
QMainWindow, QWidget#Root { background: #F1F5F9; }
QWidget#Page { background: #F1F5F9; }
QFrame#Sidebar { background: #0B1220; border: none; }
QLabel#Brand { color: #F8FAFC; font-size: 21px; font-weight: 700; }
QLabel#BrandSub { color: #94A3B8; font-size: 11px; }
QLabel#SideVersion { color: #64748B; font-size: 11px; }
QPushButton#NavButton {
    color: #CBD5E1; background: transparent; border: none; border-radius: 8px;
    text-align: left; padding: 11px 16px; font-size: 14px;
}
QPushButton#NavButton:hover { background: #16233A; color: #FFFFFF; }
QPushButton#NavButton:checked { background: #0E7490; color: #FFFFFF; font-weight: 600; }
QFrame#TopBar { background: #FFFFFF; border-bottom: 1px solid #E2E8F0; }
QLabel#PageTitle { font-size: 20px; font-weight: 700; color: #0F172A; }
QLabel#PageHint { color: #64748B; font-size: 12px; }
QFrame#Card { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; }
QLabel#CardTitle { font-size: 14px; font-weight: 700; color: #0F172A; }
QLabel#Muted { color: #64748B; font-size: 12px; }
QLabel#MetricValue { font-size: 22px; font-weight: 700; color: #0F172A; }
QLabel#MetricUnit { color: #64748B; font-size: 11px; }
QLabel#MetricTitle { color: #64748B; font-size: 11px; }
QFrame#StatusCard { background: #F8FAFC; border: 1px solid #E2E8F0; border-left: 6px solid #94A3B8; border-radius: 8px; }
QFrame#StatusCard[state="safe"] { background: #F0FDFA; border-left: 6px solid #0F766E; }
QFrame#StatusCard[state="alarm"] { background: #FEF2F2; border-left: 6px solid #DC2626; }
QLabel#StatusTitle { font-size: 17px; font-weight: 700; }
QLabel#StatusSub { color: #64748B; font-size: 12px; }
QLabel#Chip { background: #F1F5F9; border: 1px solid #E2E8F0; border-radius: 11px; padding: 3px 9px; font-size: 11px; }
QPushButton {
    background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 8px;
    padding: 8px 15px; color: #1F2937;
}
QPushButton:hover { border-color: #0E7490; color: #0E7490; }
QPushButton:pressed { background: #F1F5F9; }
QPushButton[role="primary"] { background: #0E7490; color: #FFFFFF; border: 1px solid #0E7490; font-weight: 600; }
QPushButton[role="primary"]:hover { background: #155E75; border-color: #155E75; color: #FFFFFF; }
QPushButton[role="danger"] { background: #FFFFFF; color: #B91C1C; border: 1px solid #FCA5A5; }
QPushButton[role="danger"]:hover { background: #FEF2F2; }
QPushButton[role="ghost"] { background: transparent; border: 1px solid transparent; color: #475569; }
QPushButton[role="ghost"]:hover { background: #F1F5F9; color: #0E7490; }
QPushButton:disabled { color: #94A3B8; background: #F8FAFC; border-color: #E2E8F0; }
QComboBox {
    background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 7px;
    padding: 6px 10px; min-height: 22px;
}
QComboBox:hover { border-color: #0E7490; }
QComboBox QAbstractItemView { background: #FFFFFF; border: 1px solid #CBD5E1; selection-background-color: #E0F2FE; selection-color: #0F172A; }
QLineEdit {
    background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 7px;
    padding: 7px 10px; min-height: 20px;
}
QLineEdit:focus { border-color: #0E7490; }
QSlider::groove:horizontal { height: 4px; background: #E2E8F0; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #0E7490; border-radius: 2px; }
QSlider::handle:horizontal { width: 15px; height: 15px; margin: -6px 0; background: #FFFFFF; border: 2px solid #0E7490; border-radius: 8px; }
QTableWidget { background: #FFFFFF; border: none; gridline-color: #F1F5F9; selection-background-color: #E0F2FE; selection-color: #0F172A; }
QTableWidget::item { padding: 5px; }
QHeaderView::section { background: #F8FAFC; color: #475569; border: none; border-bottom: 1px solid #E2E8F0; padding: 7px 5px; font-weight: 600; }
QTableCornerButton::section { background: #F8FAFC; border: none; }
QProgressBar { background: #E2E8F0; border: none; border-radius: 3px; height: 6px; text-align: center; color: transparent; }
QProgressBar::chunk { background: #0E7490; border-radius: 3px; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 0; }
QScrollBar::handle:vertical { background: #CBD5E1; min-height: 24px; border-radius: 4px; }
QScrollBar::handle:vertical:hover { background: #94A3B8; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QTabWidget::pane { border: none; }
QTextBrowser { background: #FFFFFF; border: none; }
QCheckBox { spacing: 7px; color: #475569; }
QCheckBox::indicator { width: 15px; height: 15px; }
QStatusBar { background: #FFFFFF; border-top: 1px solid #E2E8F0; color: #64748B; }
QToolTip { background: #0F172A; color: #F8FAFC; border: none; padding: 5px; }
"""
