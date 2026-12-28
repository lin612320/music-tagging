from torch import nn
import torchvision.models as models
import numpy as np
import torch

class ChannelAttention(nn.Module):
    """通道注意力模块，用于强调重要的音频特征通道"""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        out = avg_out + max_out
        return self.sigmoid(out).view(b, c, 1, 1)

class AudioFeatureCNN(nn.Module):
    """以 Mel、MFCC 和 Chroma 特征图为输入的多标签分类器。"""
    def __init__(self, num_classes=11, pretrained=False):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)
        
        # 部分解冻预训练层以适应音频特征
        # 冻结早期层，解冻后期层
        if pretrained:
            for param in list(self.backbone.parameters())[:50]:
                param.requires_grad = False
        
        # 添加通道注意力机制
        self.channel_attention = ChannelAttention(1280)  # EfficientNet-B0的特征维度
        
        # 自定义分类头
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1280, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        # 提取特征
        features = self.backbone.features(x)
        
        # 应用通道注意力
        attention_weights = self.channel_attention(features)
        features = features * attention_weights
        
        # 全局平均池化
        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1)
        
        # 分类
        output = self.backbone.classifier(features)
        return output

# 保持向后兼容性
GenreCNN = AudioFeatureCNN


def load_checkpoint(path, class_names):
    """旧版检查点中的验证指标和阈值包含 NumPy 浮点标量。"""
    from numpy._core.multiarray import scalar

    with torch.serialization.safe_globals([scalar, np.dtype, np.dtypes.Float64DType]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("class_names") != list(class_names):
        raise ValueError("权重中的标签顺序与配置不一致")
    state = checkpoint["model_state_dict"]
    # 原始训练代码额外注册了未参与 forward 的线性层。实际分类头在 backbone 内。
    state.pop("classifier.1.weight", None)
    state.pop("classifier.1.bias", None)
    model = AudioFeatureCNN(num_classes=len(class_names))
    model.load_state_dict(state, strict=True)
    thresholds = np.asarray(checkpoint.get("thresholds", [0.5] * len(class_names)), dtype=float)
    if thresholds.shape != (len(class_names),) or not np.all((thresholds >= 0) & (thresholds <= 1)):
        raise ValueError("检查点阈值不合法")
    return model.eval(), thresholds
