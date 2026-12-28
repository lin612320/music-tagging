#!/usr/bin/env python3
"""在按流派存放的特征图目录上评估已发布或自行训练的检查点。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data_loader import CLASSES, ROOT, MusicDataset
from src.metrics import multilabel_metrics
from src.model import load_checkpoint

DEFAULT_MODEL = ROOT / "models" / "optimized_multilabel_model.pth"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data",
                        help="包含 <split>/<genre>/*.png 的数据目录")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=None,
                        help="覆盖检查点内的逐类阈值（统一阈值）")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=None,
                        help="可选：将指标写入 JSON 文件")
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(f"缺少模型 {args.model}，可先运行 python download_weights.py")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        raise ValueError("threshold 应位于 [0, 1]")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    split_dir = args.data / args.split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"数据目录不存在: {split_dir}")
    dataset = MusicDataset(split_dir)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model, thresholds = load_checkpoint(args.model, CLASSES)
    model.to(device)
    if args.threshold is not None:
        thresholds.fill(args.threshold)

    probs, targets = [], []
    for images, batch_targets in loader:
        probs.append(torch.sigmoid(model(images.to(device))).cpu().numpy())
        targets.append(batch_targets.numpy())
    metrics = multilabel_metrics(
        np.concatenate(targets), np.concatenate(probs), thresholds=thresholds
    )

    labels = ["f1_macro", "f1_micro", "precision_macro", "recall_macro",
              "jaccard_samples", "hamming_loss", "exact_match"]
    print(f"模型: {args.model.name}；划分: {args.split}；样本数: {len(dataset)}")
    print("指标: " + json.dumps({k: round(metrics[k], 4) for k in labels}, ensure_ascii=False))
    print("逐类 F1:")
    for name, score, support in zip(CLASSES, metrics["per_class_f1"], metrics["per_class_support"]):
        print(f"  {name:12} F1={score:.4f}  支持={support}")
    if args.output is not None:
        result = {
            "model": args.model.name,
            "split": args.split,
            "thresholds": dict(zip(CLASSES, thresholds.tolist())),
            "metrics": metrics,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已写入 {args.output}")


if __name__ == "__main__":
    main()
