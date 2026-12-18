# vision-audit-tool

给工业视觉 / 目标检测项目做体检的两只小脚本，纯 Python 标准库，无第三方依赖。

## 1. `audit_dataset.py` — 数据集质检

统计 YOLO 格式数据集：

- 图片数、标签数、缺标签的图片、空标签（背景图）
- 每类框数（看类别不平衡）
- 框相对面积分布（看小目标占比）
- 每图平均框数
- 重复图片（按内容 MD5）、train/val 同名 / 同内容（看数据泄漏）

```bash
python audit_dataset.py --root data1/dataset/YOLODataset --names 缺陷 未融合
```

## 2. `eval_report.py` — 训练曲线总结

读取 ultralytics 的 `results.csv`，输出：

- best mAP50 / best mAP50-95 及其所在 epoch
- 末轮 mAP50 相对 best 回落多少（看后期是否震荡）
- 末轮 val / train 分类损失倍数
- val/cls_loss 首轮 → 末轮变化

```bash
python eval_report.py --csv runs/detect/xxx/results.csv
```

## 在 330 张焊缝缺陷数据上的实测

| 项目 | train | val |
|---|---|---|
| 图片 / 标签 | 267 / 267 | 63 / 63 |
| 框数 | 380 | 87 |
| 类别分布（缺陷 : 未融合） | 281 : 99（约 2.8:1） | 59 : 28 |
| 相对面积 < 1% 的框 | 40% | 44% |
| 空标签（背景图） | 19 | 3 |
| 重复图 / 与另一集合同名同内容 | 0 / 0 | 0 / 0 |

训练曲线：

| 运行 | best mAP50 | 末轮 mAP50 | 回落 |
|---|---|---|---|
| 基线（SGD / 640） | 0.609 @ep133 | 0.568 @ep178 | −0.040 |
| 改进（AdamW / 768） | 0.622 @ep146 | 0.504 @ep186 | −0.118 |

结论：改进版召回提升明显，但后期震荡更大；验证集仅 63 张，且训练/验证为随机划分，
下一步应按「管号」分组做无泄漏划分 + 单变量消融。
