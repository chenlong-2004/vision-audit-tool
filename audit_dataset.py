# -*- coding: utf-8 -*-
"""YOLO 数据集质检：图片/标签数量、类别分布、空标签、框大小、重复与泄漏。"""
import argparse
import hashlib
import statistics as st
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="YOLODataset 目录（含 images/ 与 labels/）")
    p.add_argument("--names", nargs="*", default=None, help="类别名，按 id 顺序，如 --names 缺陷 未融合")
    return p.parse_args()


def img_files(d):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted([p for p in d.iterdir() if p.suffix.lower() in exts])


def audit(root, split, names):
    imgs = img_files(root / "images" / split)
    labels_dir = root / "labels" / split
    n_empty = 0
    cls_count = {}
    areas = []
    boxes_per_img = []
    no_label_file = 0
    label_names = {p.stem for p in labels_dir.glob("*.txt")}
    for im in imgs:
        lp = labels_dir / (im.stem + ".txt")
        if not lp.exists():
            no_label_file += 1
            continue
        lines = [l.split() for l in lp.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        boxes_per_img.append(len(lines))
        if not lines:
            n_empty += 1
        for parts in lines:
            if len(parts) < 5:
                continue
            try:
                c = int(float(parts[0]))
                w, h = float(parts[3]), float(parts[4])
            except ValueError:
                continue
            cls_count[c] = cls_count.get(c, 0) + 1
            areas.append(w * h)
    print(f"\n===== {split} =====")
    print(f"图片数: {len(imgs)} | 标签文件数: {len(label_names)} | 缺标签文件的图片: {no_label_file}")
    print(f"空标签(背景图): {n_empty}")
    label = lambda k: names[k] if names and k < len(names) else str(k)
    print("类别框数: " + ", ".join(f"{label(k)}={v}" for k, v in sorted(cls_count.items())))
    if areas:
        areas_sorted = sorted(areas)
        small = sum(1 for a in areas if a < 0.01)
        tiny = sum(1 for a in areas if a < 0.0025)
        print(f"框数总计: {len(areas)} | 相对面积<1%: {small} ({small/len(areas)*100:.0f}%) | <0.25%: {tiny} ({tiny/len(areas)*100:.0f}%)")
        print(f"相对面积 中位数: {st.median(areas):.5f} | 均值: {sum(areas)/len(areas):.5f}")
    if boxes_per_img:
        print(f"每图框数: 平均 {sum(boxes_per_img)/len(boxes_per_img):.2f} | 最大 {max(boxes_per_img)}")
    return {im.stem: im for im in imgs}


def hashes(files):
    seen = {}
    for name, p in files.items():
        h = hashlib.md5(p.read_bytes()).hexdigest()
        seen.setdefault(h, []).append(name)
    return {h: v for h, v in seen.items() if len(v) > 1}


def main():
    a = parse_args()
    root = Path(a.root)
    train = audit(root, "train", a.names)
    val = audit(root, "val", a.names)
    print(f"\n重复图片: train {len(hashes(train))} 组, val {len(hashes(val))} 组")
    print(f"同名出现在 train 和 val 的: {len(set(train) & set(val))}")
    h_tr = {hashlib.md5(p.read_bytes()).hexdigest() for p in train.values()}
    h_va = {hashlib.md5(p.read_bytes()).hexdigest() for p in val.values()}
    print(f"同内容图片跨 train/val 的: {len(h_tr & h_va)}")


if __name__ == "__main__":
    main()
