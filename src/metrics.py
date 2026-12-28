"""多标签分类评估指标。"""
import numpy as np
from sklearn.metrics import f1_score, hamming_loss, jaccard_score, precision_score, recall_score


def multilabel_metrics(targets, probs, thresholds=0.5):
    """返回常用多标签指标；thresholds 可以是标量或逐类阈值数组。"""
    targets = np.asarray(targets, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    if targets.ndim != 2 or probs.shape != targets.shape:
        raise ValueError("targets 和 probs 必须是同形状的二维数组")
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if thresholds.ndim == 0:
        thresholds = np.full(probs.shape[1], float(thresholds))
    if thresholds.shape != (probs.shape[1],):
        raise ValueError("阈值数量必须等于类别数量")
    if np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("阈值应位于 [0, 1]")

    preds = (probs >= thresholds).astype(np.int64)
    num_classes = probs.shape[1]
    labels = list(range(num_classes))
    per_class_f1 = f1_score(
        targets, preds, average=None, labels=labels, zero_division=0
    )
    per_class_support = targets.sum(axis=0).astype(int).tolist()
    return {
        "f1_macro": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(targets, preds, average="micro", zero_division=0)),
        "precision_macro": float(precision_score(targets, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(targets, preds, average="macro", zero_division=0)),
        "jaccard_samples": float(jaccard_score(targets, preds, average="samples", zero_division=0)),
        "hamming_loss": float(hamming_loss(targets, preds)),
        "exact_match": float(np.all(preds == targets, axis=1).mean()),
        "per_class_f1": [float(x) for x in per_class_f1],
        "per_class_support": per_class_support,
    }
