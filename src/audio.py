"""音频分段及模型输入特征。训练数据准备和单曲推理共用此实现。"""
from pathlib import Path

import librosa
import numpy as np
from PIL import Image


def build_segments(duration: float, segment_len: float = 60.0):
    """以秒为单位；末尾不足一个窗口时，把余量并入前一段。"""
    if duration <= 0 or segment_len <= 0:
        raise ValueError("音频时长和窗口长度必须大于零")
    count = max(1, int(duration // segment_len))
    return [(i * segment_len, duration if i == count - 1 else (i + 1) * segment_len)
            for i in range(count)]


def _to_uint8_image(matrix, size=(224, 224)):
    matrix = np.nan_to_num(np.asarray(matrix, dtype=np.float32))
    low, high = matrix.min(), matrix.max()
    scaled = (matrix - low) / (high - low) if high - low > 1e-6 else np.zeros_like(matrix)
    pixels = (scaled * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(pixels).resize(size, Image.Resampling.BICUBIC)


def spectrogram(y, sr):
    """将三个特征分别按片段归一化，按训练时的通道顺序组织图像。"""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512, fmax=sr / 2)
    db = librosa.power_to_db(mel, ref=np.max)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40, hop_length=512)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=512)
    return Image.merge("RGB", tuple(_to_uint8_image(x) for x in (db, mfcc, chroma)))


def segments(path: Path):
    y, sr = librosa.load(path, sr=None, mono=True)
    for start, end in build_segments(len(y) / sr):
        chunk = y[round(start * sr):round(end * sr)]
        yield start, end, spectrogram(chunk, sr)
