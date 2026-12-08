from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT.parent / "03_数据集" / "xray6"
RESULTS = ROOT.parent / "04_实验结果"
FIGS = RESULTS / "figures"
RUNS = ROOT / "runs"
FIGS.mkdir(parents=True, exist_ok=True)

CN = ["管制刀具", "剪刀", "枪支", "打火机", "喷雾罐", "烟花爆竹"]
EN = ["knife", "scissors", "firearm", "lighter", "sprayer", "fireworks"]
COLORS = ["#E11D48", "#EA580C", "#B91C1C", "#D97706", "#7C3AED", "#BE123C"]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"


def imread_u(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_stats():
    p = DATASET / "stats.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


def fig_samples():
    rows = []
    for split in ("train", "val", "test"):
        img_dir = DATASET / "images" / split
        if not img_dir.exists():
            continue
        for img in sorted(img_dir.glob("*.jpg")):
            lbl = DATASET / "labels" / split / (img.stem + ".txt")
            if lbl.exists() and lbl.stat().st_size > 0:
                rows.append((img, lbl))
            if len(rows) >= 8:
                break
        if len(rows) >= 8:
            break
    if not rows:
        return
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.4))
    for ax, (img_path, lbl_path) in zip(axes.ravel(), rows):
        img = cv2.cvtColor(imread_u(img_path), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        ax.imshow(img)
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            xc, yc, bw, bh = [float(v) for v in parts[1:]]
            x1, y1 = (xc - bw / 2) * w, (yc - bh / 2) * h
            ax.add_patch(Rectangle((x1, y1), bw * w, bh * h, fill=False, edgecolor=COLORS[cid], linewidth=2))
            ax.text(x1, max(8, y1 - 5), CN[cid], color="white", fontsize=8, bbox=dict(facecolor=COLORS[cid], edgecolor="none", pad=2))
        ax.set_title(img_path.stem[:26], fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_dataset_samples.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig_class_distribution(stats):
    splits = ["train", "val", "test"]
    data = np.array([[stats.get("boxes", {}).get(s, {}).get(c, 0) for s in splits] for c in EN])
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    x = np.arange(len(EN))
    width = 0.26
    for i, s in enumerate(splits):
        bars = ax.bar(x + (i - 1) * width, data[:, i], width, label={"train": "训练集", "val": "验证集", "test": "测试集"}[s])
        for b in bars:
            if b.get_height() > 0:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 8, str(int(b.get_height())), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(CN)
    ax.set_ylabel("标注框数量")
    ax.set_title("各类别标注框数量分布")
    ax.legend(frameon=False, ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_class_distribution.png", dpi=220)
    plt.close(fig)


def fig_box_size(stats):
    sizes = np.array(stats.get("sizes", []))
    if len(sizes) == 0:
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.scatter(sizes[:, 0] * 100, sizes[:, 1] * 100, s=6, alpha=0.25, c="#0E7490")
    ax.set_xlabel("目标宽度 / 图像宽度 (%)")
    ax.set_ylabel("目标高度 / 图像高度 (%)")
    ax.set_title("标注框相对尺寸分布")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_box_size.png", dpi=220)
    plt.close(fig)


def fig_augmentation():
    candidates = list((DATASET / "images" / "train").glob("*.jpg"))
    if not candidates:
        return
    path = candidates[0]
    img = cv2.cvtColor(imread_u(path), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    flip = cv2.flip(img, 1)
    bright = np.clip(img.astype(np.float32) * 1.25 + 12, 0, 255).astype(np.uint8)
    crop = img[int(h * 0.1): int(h * 0.9), int(w * 0.1): int(w * 0.9)]
    crop = cv2.resize(crop, (w, h))
    noise = np.clip(img.astype(np.float32) + np.random.default_rng(0).normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    imgs = [img, flip, bright, crop, noise]
    titles = ["原图", "水平翻转", "亮度增强", "随机裁剪", "高斯噪声"]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    for ax, im, title in zip(axes, imgs, titles):
        ax.imshow(im)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_augmentation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def load_summary():
    p = RESULTS / "summary.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {"models": []}


def fig_model_comparison(summary):
    models = summary.get("models", [])
    if not models:
        return
    names = [m["name"] for m in models]
    keys = [("precision", "精确率"), ("recall", "召回率"), ("map50", "mAP@0.5"), ("map50_95", "mAP@0.5:0.95")]
    x = np.arange(len(names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for i, (k, label) in enumerate(keys):
        vals = [m.get(k, 0) for m in models]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("指标值")
    ax.set_title("五种模型在测试集上的检测性能")
    ax.legend(frameon=False, ncol=4, loc="upper center")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_model_comparison.png", dpi=220)
    plt.close(fig)


def fig_latency(summary):
    models = summary.get("models", [])
    if not models:
        return
    names = [m["name"] for m in models]
    latency = [m.get("latency_ms", 0) for m in models]
    fps = [m.get("fps", 1000 / v if v else 0) for m, v in zip(models, latency)]
    fig, ax1 = plt.subplots(figsize=(8.0, 4.2))
    bars = ax1.bar(names, latency, color="#0E7490", width=0.55)
    ax1.set_ylabel("单张推理耗时 (ms)")
    ax1.set_ylim(0, max(latency) * 1.35 if latency else 1)
    for b, v in zip(bars, latency):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", fontsize=9)
    ax2 = ax1.twinx()
    ax2.plot(names, fps, color="#B45309", marker="o", linewidth=1.8)
    ax2.set_ylabel("理论 FPS")
    ax2.set_ylim(0, max(fps) * 1.25 if fps else 1)
    ax1.set_title("模型推理耗时与吞吐率")
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_latency.png", dpi=220)
    plt.close(fig)


def fig_training_curves():
    files = {
        "YOLOv5n": RUNS / "yolov5n" / "results.csv",
        "YOLOv8n": RUNS / "yolov8n" / "results.csv",
        "YOLO11n": RUNS / "yolo11n" / "results.csv",
        "YOLO11n-CBAM": RUNS / "yolo11n_cbam" / "results.csv",
    }
    available = {k: v for k, v in files.items() if v.exists()}
    if not available:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for label, path in available.items():
        with open(path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        epochs = [int(float(r["epoch"])) for r in rows]
        axes[0].plot(epochs, [float(r.get("metrics/mAP50(B)", 0)) for r in rows], label=label, linewidth=1.8)
        axes[1].plot(epochs, [float(r.get("metrics/mAP50-95(B)", 0)) for r in rows], label=label, linewidth=1.8)
    for ax, title in zip(axes, ["mAP@0.5 随训练轮次变化", "mAP@0.5:0.95 随训练轮次变化"]):
        ax.set_xlabel("训练轮次")
        ax.set_ylabel("指标值")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_training_curves.png", dpi=220)
    plt.close(fig)


def fig_pr_curves():
    items = [
        ("YOLOv5n", RUNS / "yolov5n" / "BoxPR_curve.png"),
        ("YOLOv8n", RUNS / "yolov8n" / "BoxPR_curve.png"),
        ("YOLO11n", RUNS / "yolo11n" / "BoxPR_curve.png"),
        ("YOLO11n-CBAM", RUNS / "yolo11n_cbam" / "BoxPR_curve.png"),
        ("YOLO11n-TTA", RUNS / "eval_yolo11n_tta" / "BoxPR_curve.png"),
    ]
    items = [(n, p) for n, p in items if p.exists()]
    if not items:
        return
    from PIL import Image
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    for ax, (name, path) in zip(axes.ravel(), items):
        ax.imshow(Image.open(path))
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    for ax in axes.ravel()[len(items):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_pr_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5)
    ax.axis("off")
    boxes = [
        (0.2, 2.2, 1.6, 1.0, "X 光图像\n/ 视频帧", "#E0F2FE"),
        (2.2, 2.2, 1.7, 1.0, "预处理\nCLAHE + 去噪", "#E0F2FE"),
        (4.3, 2.2, 1.7, 1.0, "YOLO 主干\nC3k2 + SPPF", "#CCFBF1"),
        (6.4, 2.2, 1.7, 1.0, "颈部融合\nPAN-FPN", "#CCFBF1"),
        (8.5, 2.2, 1.6, 1.0, "检测头\n分类 + 回归", "#CCFBF1"),
        (10.5, 2.2, 1.7, 1.0, "NMS 后处理\n类别 / 置信度", "#FEF3C7"),
        (10.5, 0.6, 1.7, 0.9, "PyQt5 界面\n标注与告警", "#FCE7F3"),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor=color, edgecolor="#334155", linewidth=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)
    arrows = [(1.8, 2.7, 2.2, 2.7), (3.9, 2.7, 4.3, 2.7), (6.0, 2.7, 6.4, 2.7), (8.1, 2.7, 8.5, 2.7), (10.1, 2.7, 10.5, 2.7), (11.35, 2.2, 11.35, 1.5)]
    for x1, y1, x2, y2 in arrows:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color="#334155", linewidth=1.2))
    ax.text(6.5, 4.25, "XrayGuard 系统总体架构", ha="center", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_architecture.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def fig_cbam():
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    boxes = [
        (0.3, 1.5, 1.5, 0.9, "输入特征\nF", "#E0F2FE"),
        (2.4, 1.5, 2.0, 0.9, "通道注意力\nAvgPool / MaxPool + MLP", "#CCFBF1"),
        (5.0, 1.5, 2.0, 0.9, "空间注意力\n7×7 Conv", "#FEF3C7"),
        (7.6, 1.5, 1.5, 0.9, "输出特征\nF'", "#FCE7F3"),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10", facecolor=color, edgecolor="#334155", linewidth=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)
    for x1, x2 in [(1.8, 2.4), (4.4, 5.0), (7.0, 7.6)]:
        ax.add_patch(FancyArrowPatch((x1, 1.95), (x2, 1.95), arrowstyle="-|>", mutation_scale=14, color="#334155"))
    ax.text(5.0, 3.35, "CBAM 注意力模块结构", ha="center", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_cbam.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(12.2, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis("off")
    steps = [
        ("公开数据\nDvXray / SIXray", "#E0F2FE"),
        ("类别映射\n6 类统一", "#CCFBF1"),
        ("清洗与框校验\n去重 / 裁剪", "#FEF3C7"),
        ("预处理\nCLAHE / 中值滤波", "#FCE7F3"),
        ("分层划分\n7:1.5:1.5", "#EDE9FE"),
        ("YOLO 标注\nimages / labels", "#DCFCE7"),
    ]
    for i, (text, color) in enumerate(steps):
        x = 0.25 + i * 1.95
        ax.add_patch(FancyBboxPatch((x, 1.45), 1.55, 1.0, boxstyle="round,pad=0.04,rounding_size=0.10", facecolor=color, edgecolor="#334155", linewidth=1.0))
        ax.text(x + 0.775, 1.95, text, ha="center", va="center", fontsize=8.5)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + 1.55, 1.95), (x + 1.95, 1.95), arrowstyle="-|>", mutation_scale=12, color="#334155"))
    ax.text(6.0, 3.35, "数据集构建流程", ha="center", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_pipeline.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def fig_detection_cases():
    weights = ROOT / "models" / "yolo11n_best.pt"
    if not weights.exists():
        weights = ROOT / "models" / "yolov5n_best.pt"
    if not weights.exists():
        return
    from ultralytics import YOLO
    model = YOLO(str(weights))
    imgs = []
    for p in sorted((DATASET / "images" / "test").glob("*.jpg")):
        lbl = DATASET / "labels" / "test" / (p.stem + ".txt")
        if lbl.exists() and lbl.stat().st_size > 0:
            imgs.append(p)
    imgs = imgs[:6]
    if not imgs:
        return
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4))
    for ax, p in zip(axes.ravel(), imgs):
        res = model.predict(str(p), imgsz=640, conf=0.25, verbose=False, device="cpu", augment=True)[0]
        plotted = res.plot()
        ax.imshow(cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB) if plotted is not None else cv2.cvtColor(imread_u(p), cv2.COLOR_BGR2RGB))
        ax.set_title(p.stem[:22], fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_detection_cases.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    stats = load_stats()
    summary = load_summary()
    fig_samples()
    if stats:
        fig_class_distribution(stats)
        fig_box_size(stats)
    fig_augmentation()
    fig_model_comparison(summary)
    fig_latency(summary)
    fig_training_curves()
    fig_pr_curves()
    fig_architecture()
    fig_cbam()
    fig_pipeline()
    fig_detection_cases()
    print("figures written to", FIGS)


if __name__ == "__main__":
    main()
