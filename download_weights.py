
import torch
from torchvision.models import (
    convnext_tiny,
    ConvNeXt_Tiny_Weights,
    resnet50,
    ResNet50_Weights
)

print("=" * 55)
print("开始下载 torchvision 官方预训练权重")
print("=" * 55)

# 第一个模型：ConvNeXt-Tiny
print("\n[1/2] 下载 ConvNeXt-Tiny 权重...")

model1 = convnext_tiny(
    weights=ConvNeXt_Tiny_Weights.DEFAULT
)

print("ConvNeXt-Tiny 权重下载并加载成功！")

del model1

# 第二个模型：ResNet-50
print("\n[2/2] 下载 ResNet-50 权重...")

model2 = resnet50(
    weights=ResNet50_Weights.DEFAULT
)

print("ResNet-50 权重下载并加载成功！")

del model2

if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("\n" + "=" * 55)
print("两个模型的预训练权重均已准备完成！")
print("权重保存在 PyTorch 默认缓存目录中。")
print("=" * 55)
