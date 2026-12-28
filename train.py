#!/usr/bin/env python3
"""在预生成的三通道特征图上训练 11 类音乐标签模型。"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data_loader import CLASSES, NORMALIZE, ROOT, MusicDataset
from src.metrics import multilabel_metrics
from src.model import AudioFeatureCNN

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(degrees=5),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
    transforms.ToTensor(),
    NORMALIZE,
])


class BinaryFocalLoss(nn.Module):
    """多标签 Focal Loss；gamma=0 时退化为普通 BCEWithLogitsLoss。"""

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        if self.gamma == 0:
            return bce.mean()
        pt = torch.exp(-bce)
        return ((1 - pt) ** self.gamma * bce).mean()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def collect_predictions(model, loader, device):
    model.eval()
    all_probs, all_targets = [], []
    for images, targets in loader:
        logits = model(images.to(device))
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(targets.numpy())
    return np.concatenate(all_probs), np.concatenate(all_targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data",
                        help="包含 train/<genre>/ 与 val/<genre>/ 的特征图目录")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "baseline",
                        help="检查点与指标输出目录")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--gamma", type=float, default=2.0,
                        help="Focal Loss 的 gamma；0 表示使用普通 BCE")
    parser.add_argument("--patience", type=int, default=8,
                        help="验证集 Macro-F1 连续多少轮未提升后停止；0 表示关闭早停")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="不加载 ImageNet 预训练权重")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 2:
        raise ValueError("epochs 必须为正数，batch-size 至少为 2")
    seed_everything(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    train_dir, val_dir = args.data / "train", args.data / "val"
    train_set = MusicDataset(train_dir, transform=TRAIN_TRANSFORM)
    val_set = MusicDataset(val_dir)
    if len(train_set) < 2:
        raise ValueError("训练集至少需要两个样本")

    # 避免 BatchNorm 在只有 1 个样本的尾批次上训练。
    drop_last = len(train_set) % args.batch_size == 1
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=drop_last,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )

    model = AudioFeatureCNN(num_classes=len(CLASSES), pretrained=not args.no_pretrained)
    model.to(device)
    criterion = BinaryFocalLoss(gamma=args.gamma)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output / "best_model.pth"
    best_f1, stale_epochs = -1.0, 0
    print(f"设备: {device}；训练样本: {len(train_set)}；验证样本: {len(val_set)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)

        val_probs, val_targets = collect_predictions(model, val_loader, device)
        val_metrics = multilabel_metrics(val_targets, val_probs, thresholds=0.5)
        print(f"epoch {epoch:02d} train_loss={train_loss:.4f} "
              f"val_f1_macro={val_metrics['f1_macro']:.4f} "
              f"val_exact={val_metrics['exact_match']:.4f}")

        if val_metrics["f1_macro"] > best_f1:
            best_f1, stale_epochs = val_metrics["f1_macro"], 0
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "class_names": CLASSES,
                "thresholds": [0.5] * len(CLASSES),
                "metrics": val_metrics,
            }
            torch.save(checkpoint, checkpoint_path)
            (args.output / "val_metrics.json").write_text(
                json.dumps(val_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            stale_epochs += 1
        if args.patience > 0 and stale_epochs >= args.patience:
            print(f"验证集指标连续 {args.patience} 轮未提升，提前停止。")
            break

    print(f"最佳验证 Macro-F1: {best_f1:.4f}；模型已保存至 {checkpoint_path}")


if __name__ == "__main__":
    main()
