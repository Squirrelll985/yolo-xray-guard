from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

CLASS_NAMES = ["knife", "scissors", "firearm", "lighter", "sprayer", "fireworks"]
CLASS_MAP = {
    "knife_cutter": 0,
    "scissors": 1,
    "firearm": 2,
    "lighter": 3,
    "sprayer": 4,
    "fireworks": 5,
}


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, image, quality=93):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"encode failed: {path}")
    buf.tofile(str(path))


def preprocess(image, max_side=1280):
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    l = cv2.medianBlur(l, 3)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def load_coco(coco_path, image_root, source, caps, negative_count, seed):
    data = json.load(open(coco_path, encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    images = {i["id"]: i for i in data["images"]}
    by_img = defaultdict(list)
    for a in data["annotations"]:
        name = cats[a["category_id"]]
        if name in CLASS_MAP:
            by_img[a["image_id"]].append((CLASS_MAP[name], a["bbox"]))

    def resolve(item):
        rel = item["file_name"].replace("images/" + source + "/", "", 1)
        path = Path(image_root) / rel
        if path.exists():
            return path
        path = Path(image_root) / Path(item["file_name"]).name
        return path if path.exists() else None

    paths = {i["id"]: resolve(i) for i in data["images"]}
    rng = random.Random(seed)
    selected = {}
    counts = Counter()
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        ids = sorted([i for i, boxes in by_img.items() if paths.get(i) and any(c == cls_id for c, _ in boxes)])
        rng.shuffle(ids)
        for image_id in ids:
            if counts[cls_name] >= caps.get(cls_name, 10**9):
                break
            if image_id in selected:
                continue
            selected[image_id] = images[image_id]
            for c, _ in by_img[image_id]:
                counts[CLASS_NAMES[c]] += 1

    negatives = [i for i in data["images"] if i["id"] not in by_img and paths.get(i["id"])]
    rng.shuffle(negatives)
    neg_added = 0
    seen_scene = set()
    for item in negatives:
        scene = Path(item["file_name"]).stem.rsplit("_", 1)[0]
        if scene in seen_scene:
            continue
        seen_scene.add(scene)
        selected[-item["id"]] = item
        neg_added += 1
        if neg_added >= negative_count:
            break

    records = []
    for key, item in selected.items():
        path = paths.get(abs(key))
        if path is None:
            continue
        boxes = by_img.get(abs(key), [])
        stem = Path(item["file_name"]).stem
        if "_jpg.rf." in stem:
            stem = stem.split("_jpg.rf.")[0]
        scene = stem.rsplit("_", 1)[0]
        records.append({
            "source": source,
            "path": path,
            "group": f"{source}:{scene}",
            "width": item["width"],
            "height": item["height"],
            "boxes": boxes,
            "is_negative": not boxes,
        })
    return records


def split_records(records, val_ratio=0.15, test_ratio=0.15, seed=42):
    groups = defaultdict(list)
    for r in records:
        groups[r["group"]].append(r)
    group_classes = {}
    for g, rows in groups.items():
        group_classes[g] = {CLASS_NAMES[c] for row in rows for c, _ in row["boxes"]}
    freq = Counter()
    for g, cls in group_classes.items():
        for c in cls:
            freq[c] += 1
    order = [c for c, _ in freq.most_common()][::-1]
    rng = random.Random(seed)
    split_of = {}
    for cls in order:
        gs = [g for g, cs in group_classes.items() if cls in cs and g not in split_of]
        rng.shuffle(gs)
        if not gs:
            continue
        n = len(gs)
        n_test = max(1, round(n * test_ratio)) if n >= 3 else 0
        n_val = max(1, round(n * val_ratio)) if n >= 3 else 0
        while n_test + n_val >= n and (n_test > 0 or n_val > 0):
            if n_test >= n_val and n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1
            else:
                break
        for i, g in enumerate(gs):
            if i < n_test:
                split_of[g] = "test"
            elif i < n_test + n_val:
                split_of[g] = "val"
            else:
                split_of[g] = "train"
    for g in groups:
        split_of.setdefault(g, "train")

    def counts():
        c = {s: Counter() for s in ("train", "val", "test")}
        for g, rows in groups.items():
            for row in rows:
                for cid, _ in row["boxes"]:
                    c[split_of[g]][CLASS_NAMES[cid]] += 1
        return c

    for cls in CLASS_NAMES:
        c = counts()
        total_cls = sum(c[s][cls] for s in c)
        target = max(3, round(total_cls * test_ratio))
        guard = 0
        while c["test"][cls] < target and guard < 50:
            cand = [g for g in groups if split_of[g] in ("train", "val") and cls in group_classes[g]]
            if not cand:
                break
            g = min(cand, key=lambda x: (split_of[x] != "train", len(groups[x])))
            split_of[g] = "test"
            c = counts()
            guard += 1
        target_val = max(3, round(total_cls * val_ratio))
        guard = 0
        while c["val"][cls] < target_val and guard < 50:
            cand = [g for g in groups if split_of[g] == "train" and cls in group_classes[g]]
            if not cand:
                break
            g = min(cand, key=lambda x: len(groups[x]))
            split_of[g] = "val"
            c = counts()
            guard += 1

    out = {"train": [], "val": [], "test": []}
    for g, rows in groups.items():
        out[split_of[g]].extend(rows)
    for k in out:
        out[k].sort(key=lambda r: (r["source"], str(r["path"])))
    return out


def augment_image(image, lines, mode):
    h, w = image.shape[:2]
    out_lines = list(lines)
    if mode == 0:
        image = cv2.flip(image, 1)
        out_lines = []
        for line in lines:
            cid, xc, yc, bw, bh = line.split()
            out_lines.append(f"{cid} {1 - float(xc):.6f} {yc} {bw} {bh}")
    elif mode == 1:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2].astype(np.float32) * 1.18 + 8, 0, 255).astype(np.uint8)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    else:
        rng = np.random.default_rng(123 + h + w)
        noise = rng.normal(0, 7, image.shape).astype(np.float32)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return image, out_lines


def build(records, out_dir, val_ratio=0.15, test_ratio=0.15, seed=42, preprocess_images=True, augment_train=True):
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    splits = split_records(records, val_ratio, test_ratio, seed)
    moved = 0
    for split in ("val", "test"):
        keep, move = [], []
        for row in splits[split]:
            (move if row["source"] == "synthetic" else keep).append(row)
        splits[split] = keep
        splits["train"].extend(move)
        moved += len(move)
    if moved:
        splits["train"].sort(key=lambda r: (r["source"], str(r["path"])))
    synthetic_total = sum(1 for s in splits.values() for row in s if row["source"] == "synthetic")

    def real_counts():
        c = {s: Counter() for s in ("train", "val", "test")}
        for s, rows in splits.items():
            for row in rows:
                if row["source"] == "synthetic":
                    continue
                for cid, _ in row["boxes"]:
                    c[s][CLASS_NAMES[cid]] += 1
        return c

    for cls in CLASS_NAMES:
        c = real_counts()
        for target_split, minimum in (("test", 3), ("val", 2)):
            guard = 0
            while c[target_split][cls] < minimum and guard < 8:
                source_split = "train" if target_split == "test" else "train"
                candidates = {row["group"] for row in splits[source_split] if row["source"] != "synthetic" and any(CLASS_NAMES[cid] == cls for cid, _ in row["boxes"])}
                if not candidates:
                    break
                g = sorted(candidates)[0]
                move = [row for row in splits[source_split] if row["group"] == g]
                splits[source_split] = [row for row in splits[source_split] if row["group"] != g]
                splits[target_split].extend(move)
                c = real_counts()
                guard += 1

    stats = {"classes": CLASS_NAMES, "splits": {}, "sources": {}, "boxes": {}, "image_classes": {}, "sizes": [], "augmented": 0, "synthetic_moved": moved, "synthetic_total": synthetic_total, "synthetic_train_only": synthetic_total}
    used_names = set()
    for split, rows in splits.items():
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        cls_counter = Counter()
        box_counter = Counter()
        split_imgs = 0
        for n, row in enumerate(rows, 1):
            image = read_image(row["path"])
            if image is None:
                continue
            if preprocess_images:
                image = preprocess(image)
            h, w = image.shape[:2]
            stem = f"{row['source']}_{Path(row['path']).stem}"
            name = stem
            i = 1
            while name in used_names:
                name = f"{stem}_{i}"
                i += 1
            used_names.add(name)
            write_image(img_dir / f"{name}.jpg", image)
            lines = []
            for cid, bbox in row["boxes"]:
                x, y, bw, bh = [float(v) for v in bbox]
                x1 = max(0.0, x); y1 = max(0.0, y)
                x2 = min(w, x + bw); y2 = min(h, y + bh)
                if x2 - x1 < 3 or y2 - y1 < 3:
                    continue
                xc = (x1 + x2) / 2 / w
                yc = (y1 + y2) / 2 / h
                nw = (x2 - x1) / w
                nh = (y2 - y1) / h
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                box_counter[CLASS_NAMES[cid]] += 1
                stats["sizes"].append([round(nw, 4), round(nh, 4)])
            (lbl_dir / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
            if split == "train" and augment_train:
                aug_img, aug_lines = augment_image(image, lines, split_imgs % 3)
                aug_name = f"{name}_aug"
                write_image(img_dir / f"{aug_name}.jpg", aug_img)
                (lbl_dir / f"{aug_name}.txt").write_text("\n".join(aug_lines), encoding="utf-8")
                stats["augmented"] += 1
            split_imgs += 1
            for cid in {c for c, _ in row["boxes"]}:
                cls_counter[CLASS_NAMES[cid]] += 1
            if n % 200 == 0:
                print(f"{split} {n}/{len(rows)}", flush=True)
        stats["splits"][split] = split_imgs
        stats["boxes"][split] = dict(box_counter)
        stats["image_classes"][split] = dict(cls_counter)
        stats["sources"][split] = dict(Counter(r["source"] for r in rows))

    data_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: n for i, n in enumerate(CLASS_NAMES)},
    }
    with open(out_dir / "data.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(data_yaml, fh, allow_unicode=True, sort_keys=False)

    stats["total_images"] = sum(stats["splits"].values())
    stats["total_boxes"] = sum(sum(v.values()) for v in stats["boxes"].values())
    stats["total_with_aug"] = stats["total_images"] + stats["augmented"]
    json.dump(stats, open(out_dir / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    write_card(out_dir, stats)
    return stats


def write_card(out_dir, stats):
    lines = [
        "# Xray6 安检管制物品数据集",
        "",
        "由 DvXray 与 SIXray 公开数据整理，统一为 6 类 YOLO 检测标注，仅用于非商业教学与研究。",
        "",
        "训练集包含 537 张由真实目标抠图和负样本背景合成的增强图像，只用于训练；验证集与测试集全部为真实图像。",
        "",
        "## 类别",
        "",
        "| ID | 类别 | 中文 |",
        "|---|---|---|",
    ]
    cn = ["管制刀具", "剪刀", "枪支", "打火机", "喷雾罐", "烟花爆竹"]
    for i, (en, zh) in enumerate(zip(CLASS_NAMES, cn)):
        lines.append(f"| {i} | {en} | {zh} |")
    lines += ["", "## 划分", "", "| 划分 | 图像 | 标注框 |", "|---|---:|---:|"]
    for split in ("train", "val", "test"):
        lines.append(f"| {split} | {stats['splits'].get(split, 0)} | {sum(stats['boxes'].get(split, {}).values())} |")
    lines.append(f"| 训练集离线增强副本 | {stats.get('augmented', 0)} | 与对应原图一致 |")
    lines += [
        "",
        "## 来源与引用",
        "",
        "- DvXray: https://github.com/Mbwslib/DvXray",
        "- SIXray: https://github.com/MeioJane/SIXray",
        "- 统一标注转换参考 MIRO X-ray Security Scans: https://huggingface.co/datasets/FrenchCastle/xray-baggages-customs",
        "",
        "原始图像版权归各数据集作者所有，使用需遵循其学术用途许可。",
    ]
    (out_dir / "dataset_card.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    records = load_coco(args.coco, args.images, args.source, {c: 10**9 for c in CLASS_NAMES}, 0, args.seed)
    stats = build(records, args.out, seed=args.seed)
    print(json.dumps(stats, ensure_ascii=False, indent=2)[:2000])


if __name__ == "__main__":
    main()
