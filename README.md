# 音乐标签识别（Music Tagging）

把 MP3、WAV 或 FLAC 音频分段转换为三通道特征图，使用带通道注意力的 EfficientNet-B0 输出 **11 个音乐风格标签**的概率，并把各段结果聚合为整曲标签。

- 输入：Mel 频谱（R）、MFCC（G）、Chroma（B），统一缩放到 224×224。
- 输出（固定顺序）：`blues`、`classical`、`country`、`disco`、`hiphop`、`jazz`、`metal`、`pop`、`reggae`、`rock`、`electronic`。
- 单曲推理：默认每 60 秒切一段，末段不足 60 秒并回前一段；逐段预测后按“均值 + 各类阈值”得到整曲标签。
- 模型权重通过 GitHub Release 单独发布，源码仓库不存放权重和原始音频。

> 研究 / 课程项目代码，**不是**可直接上线的生产模型。历史指标与已知局限见[历史实验说明](docs/experiments.md)。

## 仓库结构

```text
.
├── song_infer_pipeline.py   # 单曲分段、特征提取、推理、聚合与 JSON 输出
├── prepare_data.py          # 把原始音频批量转换为特征图
├── train.py                 # 在特征图上训练
├── evaluate.py              # 在特征图测试集上评估
├── download_weights.py      # 下载并校验 Release 权重
├── newdata_config.yaml      # 类别顺序与训练默认配置
├── src/
│   ├── audio.py             # 分段和三通道特征图生成
│   ├── data_loader.py       # 数据集（类别顺序固定为 YAML 中的顺序）
│   ├── metrics.py           # 多标签指标
│   └── model.py             # AudioFeatureCNN 与检查点加载
├── docs/experiments.md      # 历史实验记录、指标与局限
├── requirements.txt
└── .gitignore               # 排除音频、图像数据、权重和运行结果
```

## 安装

需要 Python 3.10 或更高版本（本项目使用 Python 3.12 整理）。在项目根目录执行：

```bash
pip install -r requirements.txt
```

推理只需要 PyTorch、torchvision、NumPy、librosa、SoundFile、Pillow、PyYAML 和 scikit-learn。`prepare_data.py` 直接读取音频，不调用 `ffmpeg` 命令行；若本机播放/解码 MP3 失败，请先尝试 WAV 或 FLAC，或为 SoundFile 安装支持 MP3 的底层库。

## 下载模型权重

权重发布在 [v1.0.0 Release](https://github.com/lin612320/music-tagging/releases/tag/v1.0.0)：

| 文件 | 大小 | 说明 |
| --- | ---: | --- |
| `optimized_multilabel_model.pth` | 20,397,464 字节 | 默认推理权重，包含逐类阈值和历史评估指标 |
| `best_newdata_model.pth` | 60,303,463 字节 | 训练检查点（第 8 轮），保存了模型、优化器和调度器状态 |

下载默认推理权重并校验 SHA-256：

```bash
python download_weights.py
```

同时下载两份权重：

```bash
python download_weights.py --all
```

脚本会把文件放到 `models/`，并核对以下 SHA-256：

```text
optimized_multilabel_model.pth  127bdec63becadb7e552b85e8865116603a867daf0cd424b2093c7a0c0ab34f0
best_newdata_model.pth          ee4c6d79e168dd4d587ffb7c3db428f2e548e8958cae1fbfa66e9c11861287d2
```

## 单曲推理

```bash
python song_infer_pipeline.py --input /path/to/song.wav
```

常用参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input` | 必填 | 音频路径（WAV / FLAC / 支持解码的 MP3） |
| `--model` | `models/optimized_multilabel_model.pth` | 检查点路径，也可指定 `runs/baseline/best_model.pth` |
| `--threshold 0.3` | 不覆盖 | 统一阈值；不传时使用检查点内的逐类阈值 |
| `--aggregator mean\|max\|median` | `mean` | 片段分数聚合方式 |
| `--weight_scheme duration\|conf_sum\|conf_max` | 同权 | 按片段时长或置信度加权，与 `--aggregator` 互斥 |
| `--device cpu` | 自动 | 自动优先 CUDA，否则 CPU |
| `--work_dir results/pipeline` | 默认目录 | 输出特征图和 `predictions.json` 的根目录 |

终端会输出达到阈值的标签和概率最高的 5 个类别。每个输入在 `results/pipeline/<文件名>/` 下保存：

- `images/part01.png` 等分段特征图；
- `predictions.json`：整曲分数、逐类阈值、命中标签和每个片段的起止时间与分数。

`best_newdata_model.pth` 同样可以直接作为 `--model` 使用；它没有保存逐类阈值，未传 `--threshold` 时统一使用 0.5。

## 用自己的数据训练 / 评估

### 1. 准备特征图

原始音频按如下目录放置，每个流派目录下可以有任意层子目录，支持 `.wav`、`.mp3`、`.flac`：

```text
audio/
├── train/<genre>/*.wav
├── val/<genre>/*.wav
└── test/<genre>/*.wav
```

生成特征图：

```bash
python prepare_data.py --input audio --output data
```

输出为 `data/<split>/<genre>/<原相对路径>/part01.png` 等。`prepare_data.py` 不做数据增强，可以直接重复运行；目录中未知流派文件夹会被忽略。

### 2. 训练

```bash
python train.py --data data --output runs/baseline --epochs 30 --batch-size 24
```

默认加载 ImageNet 预训练 backbone，使用 Focal Loss（`--gamma 2`，设为 `0` 即普通 BCE）和 AdamW，以验证集 Macro-F1 选择最佳轮次并保存 `runs/baseline/best_model.pth`。`newdata_config.yaml` 仅记录类别顺序和参考超参数；脚本参数优先。

- 目录按单标签（每个样本仅一个主流派）构造目标，模型输出仍是 11 个独立 sigmoid 分数。
- 为避免 BatchNorm 在单样本批次上出错，当训练集样本数除以批大小余 1 时会丢弃最后一个批次。
- 保存格式与发布权重一致，训练得到的检查点也可直接用于 `--model` 推理。

### 3. 评估

```bash
python evaluate.py --data data --split test --model models/optimized_multilabel_model.pth
```

可添加 `--threshold 0.5` 使用统一阈值，或 `--output results/eval.json` 保存完整 JSON。输出包括 Macro / Micro F1、Macro Precision / Recall、样本平均 Jaccard、Hamming Loss、完全匹配率以及逐类 F1 和真实正例数。

## 历史实验与局限

原始实验的评估报告记录在 [docs/experiments.md](docs/experiments.md)。核心结论：

- 原始报告对 `optimized_multilabel_model.pth` 的记录：默认 0.5 阈值下 Macro-F1 15.89%、Micro-F1 63.35%、Jaccard 60.56%、完全匹配率 47.52%；使用检查点内独立阈值时 Macro-F1 17.66%、Micro-F1 60.02%、Jaccard 56.75%、完全匹配率 37.37%。
- 这些数字来自原始实验环境，**未随本次整理重新复现**。原始训练 / 测试音频未公开，历史数据中存在大量 `unknown` 及缺失类别，标签由单标签文件夹结合相似度矩阵生成（伪多标签），报告之间口径不一致。
- 因此本仓库不将上述数字视为可靠基准，也不支持“可直接用于生产部署”的结论。更适合作为音频多标签分类的实验代码和可复现推理示例；如需真实多标签能力，需要重新标注多标签数据并重新训练、评估。
