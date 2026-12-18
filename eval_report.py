# -*- coding: utf-8 -*-
"""读取 ultralytics 的 results.csv，输出训练曲线结论。"""
import argparse
import csv
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, nargs="+", help="一个或多个 results.csv")
    return p.parse_args()


def load(path):
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({
                    "epoch": int(float(r["epoch"])),
                    "p": float(r["metrics/precision(B)"]),
                    "r": float(r["metrics/recall(B)"]),
                    "map50": float(r["metrics/mAP50(B)"]),
                    "map5095": float(r["metrics/mAP50-95(B)"]),
                    "tr_cls": float(r["train/cls_loss"]),
                    "val_cls": float(r["val/cls_loss"]),
                })
            except (KeyError, ValueError):
                continue
    return rows


def main():
    for path in parse_args().csv:
        p = Path(path)
        rows = load(p)
        if not rows:
            print(f"\n===== {p.parent.name} =====\n无有效行"); continue
        best50 = max(rows, key=lambda x: x["map50"])
        best95 = max(rows, key=lambda x: x["map5095"])
        last = rows[-1]
        print(f"\n===== {p.parent.name} =====")
        print(f"总轮数: {len(rows)}")
        print(f"best mAP50: {best50['map50']:.3f} @ep{best50['epoch']} (P {best50['p']:.3f} / R {best50['r']:.3f})")
        print(f"best mAP50-95: {best95['map5095']:.3f} @ep{best95['epoch']}")
        print(f"末轮 mAP50: {last['map50']:.3f} @ep{last['epoch']} (从 best 回落 {best50['map50']-last['map50']:.3f})")
        print(f"末轮 val/cls_loss: {last['val_cls']:.2f} vs train/cls_loss {last['tr_cls']:.2f}（{last['val_cls']/max(last['tr_cls'],1e-9):.1f}x）")
        print(f"val/cls_loss 首轮 {rows[0]['val_cls']:.2f} → 末轮 {last['val_cls']:.2f}")


if __name__ == "__main__":
    main()
