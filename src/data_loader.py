"""标签顺序由 YAML 决定，不按文件夹的字母顺序重新编码。"""
from pathlib import Path

import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "newdata_config.yaml").read_text(encoding="utf-8"))
CLASSES = CONFIG["classes"]["names"]
NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
EVAL_TRANSFORM = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORMALIZE])


class MusicDataset(Dataset):
    """将每个流派目录编码为一位主标签；未知目录不会打乱样本对应关系。"""
    def __init__(self, data_dir, transform=EVAL_TRANSFORM, class_names=CLASSES):
        self.transform = transform
        self.class_names = class_names
        self.samples = []
        for idx, name in enumerate(class_names):
            for path in sorted((Path(data_dir) / name).rglob("*")):
                if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    self.samples.append((path, idx))
        if not self.samples:
            raise ValueError(f"未找到有效特征图，请检查 {data_dir}/<genre>/*.png")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, idx = self.samples[index]
        with Image.open(path) as source:
            image = self.transform(source.convert("RGB"))
        targets = torch.zeros(len(self.class_names))
        targets[idx] = 1
        return image, targets
