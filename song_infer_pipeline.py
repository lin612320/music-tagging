"""单曲分段、三通道特征提取、逐段识别与整曲标签聚合。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.audio import segments
from src.data_loader import CLASSES, EVAL_TRANSFORM, ROOT
from src.model import load_checkpoint

DEFAULT_MODEL = ROOT / "models" / "optimized_multilabel_model.pth"


def aggregate_probabilities(probs, durations, mode="mean", weight_scheme="uniform"):
    if weight_scheme != "uniform":
        weights = {
            "duration": durations,
            "conf_sum": probs.sum(axis=1),
            "conf_max": probs.max(axis=1),
        }[weight_scheme]
        return np.average(probs, axis=0, weights=weights) if np.sum(weights) else probs.mean(axis=0)
    return {"mean": np.mean, "max": np.max, "median": np.median}[mode](probs, axis=0)


@torch.inference_mode()
def run_pipeline(input_audio, work_dir="results/pipeline", model_path=DEFAULT_MODEL,
                 aggregator="mean", weight_scheme="uniform", device_str=None, threshold=None):
    source = Path(input_audio)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"缺少 {model_path}，请先运行 python download_weights.py")
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, thresholds = load_checkpoint(model_path, CLASSES)
    model.to(device)
    if threshold is not None:
        if not 0 <= threshold <= 1:
            raise ValueError("统一阈值应位于 [0, 1]")
        thresholds.fill(threshold)

    out = Path(work_dir) / source.stem
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows, durations, predictions = [], [], []
    for i, (start, end, image) in enumerate(segments(source), 1):
        image.save(out / "images" / f"part{i:02d}.png")
        x = EVAL_TRANSFORM(image).unsqueeze(0).to(device)
        scores = model(x).sigmoid().cpu().numpy()[0]
        predictions.append(scores)
        durations.append(end - start)
        rows.append({"start": start, "end": end, "scores": dict(zip(CLASSES, scores.tolist()))})

    scores = aggregate_probabilities(np.stack(predictions), durations, aggregator, weight_scheme)
    result = {
        "model": Path(model_path).name,
        "aggregation": aggregator if weight_scheme == "uniform" else f"weighted-{weight_scheme}",
        "labels": [name for name, yes in zip(CLASSES, scores >= thresholds) if yes],
        "scores": dict(zip(CLASSES, scores.tolist())),
        "thresholds": dict(zip(CLASSES, thresholds.tolist())),
        "segments": rows,
    }
    output = out / "predictions.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("标签:", ", ".join(result["labels"]) or "没有标签达到阈值")
    for idx in np.argsort(-scores)[:5]:
        print(f"{CLASSES[idx]:12} {scores[idx]:.4f}  阈值 {thresholds[idx]:.2f}")
    print(f"{len(rows)} 个片段，详情见 {output}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="WAV / FLAC / MP3 文件")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--work_dir", default="results/pipeline")
    parser.add_argument("--threshold", type=float, help="覆盖内置阈值")
    parser.add_argument("--device", help="默认自动选择 cuda 或 cpu")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--aggregator", choices=["mean", "max", "median"], default="mean")
    group.add_argument("--weight_scheme", choices=["uniform", "duration", "conf_sum", "conf_max"],
                       default="uniform")
    args = parser.parse_args()
    run_pipeline(args.input, args.work_dir, args.model, args.aggregator,
                 args.weight_scheme, args.device, args.threshold)
