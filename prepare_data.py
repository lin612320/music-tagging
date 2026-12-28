"""将按集合和流派划分的原始音频转换为训练或评估用特征图。"""
import argparse
from pathlib import Path

from src.audio import segments
from src.data_loader import CLASSES


def prepare(source, output):
    total = 0
    for split in ("train", "val", "test"):
        for genre in CLASSES:
            folder = source / split / genre
            for track in sorted(folder.rglob("*")):
                if not track.is_file() or track.suffix.lower() not in {".wav", ".mp3", ".flac"}:
                    continue
                dest = output / split / genre / track.relative_to(folder)
                dest.mkdir(parents=True, exist_ok=True)
                for i, (_, _, image) in enumerate(segments(track), 1):
                    image.save(dest / f"part{i:02d}.png")
                    total += 1
    if not total:
        raise ValueError(f"未找到音频，请检查 {source}/train/<genre>/ 等目录")
    print(f"已生成 {total} 张特征图，输出目录：{output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("audio"))
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    prepare(args.input, args.output)
