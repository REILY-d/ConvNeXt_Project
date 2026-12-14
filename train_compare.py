import os
import time
import json
import random
import gc

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import (
    convnext_tiny,
    ConvNeXt_Tiny_Weights,
    resnet50,
    ResNet50_Weights,
)


# ============================================================
# 1. 实验参数
# ============================================================

SEED = 42
IMAGE_SIZE = 224

# RTX 3050 Laptop GPU（4GB显存）先使用 batch_size=1。
# 每累计8个小批次再更新一次参数，有效批量大小约为8。
BATCH_SIZE = 1
ACCUMULATION_STEPS = 8

EPOCHS = 10
LEARNING_RATE = 0.00005
WEIGHT_DECAY = 0.05

# 本脚本所在目录就是项目根目录
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(PROJECT_DIR, "datasets", "tiny-imagenet-200")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")

OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
WEIGHT_DIR = os.path.join(PROJECT_DIR, "weights")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(WEIGHT_DIR, exist_ok=True)


# ============================================================
# 2. 固定随机种子
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ============================================================
# 3. 检查运行设备
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("Tiny ImageNet-200：ConvNeXt-Tiny 与 ResNet-50 对比实验")
print("=" * 65)
print("运行设备：", device)

if device.type == "cuda":
    print("GPU型号：", torch.cuda.get_device_name(0))
    print(
        "GPU显存：",
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "GB",
    )
    print("训练精度：CUDA 自动混合精度（FP16）")
else:
    print("未检测到 CUDA，将使用 CPU 训练，速度可能较慢。")


# ============================================================
# 4. 检查数据集目录
# ============================================================

if not os.path.isdir(TRAIN_DIR):
    raise FileNotFoundError(f"训练集目录不存在：{TRAIN_DIR}")

if not os.path.isdir(VAL_DIR):
    raise FileNotFoundError(f"验证集目录不存在：{VAL_DIR}")


# ============================================================
# 5. 数据预处理
# ============================================================

# torchvision ImageNet 预训练权重对应的均值和标准差
mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])


# ============================================================
# 6. 加载数据集
# ============================================================

print("\n正在加载 Tiny ImageNet-200 数据集……")

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform,
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform,
)

if train_dataset.class_to_idx != val_dataset.class_to_idx:
    raise ValueError("训练集和验证集的类别映射不一致，请检查数据集目录。")

num_classes = len(train_dataset.classes)

if num_classes != 200:
    raise ValueError(
        f"当前读取到 {num_classes} 个类别，而 Tiny ImageNet-200 应有200个类别。"
    )

print("类别数量：", num_classes)
print("训练图片数量：", len(train_dataset))
print("验证图片数量：", len(val_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda"),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda"),
)


# ============================================================
# 7. 使用 torchvision 官方预训练权重创建模型
# ============================================================

def build_model(model_name):
    """
    从 torchvision 官方预训练权重创建模型，
    并把原来的1000类分类层替换为 Tiny ImageNet 的200类分类层。
    """

    if model_name == "convnext_tiny":
        print("加载 torchvision ConvNeXt-Tiny ImageNet-1K 权重……")

        model = convnext_tiny(
            weights=ConvNeXt_Tiny_Weights.DEFAULT
        )

        # torchvision ConvNeXt-Tiny 的最后一个分类层位于 classifier[2]
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)

    elif model_name == "resnet50":
        print("加载 torchvision ResNet-50 ImageNet-1K 权重……")

        model = resnet50(
            weights=ResNet50_Weights.DEFAULT
        )

        # ResNet-50 的全连接分类层为 fc
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(f"不支持的模型名称：{model_name}")

    return model


# ============================================================
# 8. 训练一个 epoch
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, scaler):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad(set_to_none=True)

    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # 最后一个不足8批次的累积组，按实际批次数进行缩放
        group_start = (step // ACCUMULATION_STEPS) * ACCUMULATION_STEPS
        current_group_size = min(
            ACCUMULATION_STEPS,
            len(loader) - group_start,
        )

        with torch.amp.autocast(
            device_type=device.type,
            enabled=(device.type == "cuda"),
        ):
            outputs = model(images)
            raw_loss = criterion(outputs, labels)
            loss = raw_loss / current_group_size

        scaler.scale(loss).backward()

        # 达到梯度累积次数，或已经到达本轮最后一个 batch 时更新参数
        if (
            (step + 1) % ACCUMULATION_STEPS == 0
            or (step + 1) == len(loader)
        ):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        batch_size = labels.size(0)
        total_loss += raw_loss.item() * batch_size

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

        if (step + 1) % 5000 == 0:
            print(
                f"  已处理 {step + 1}/{len(loader)} 个训练批次",
                flush=True,
            )

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy


# ============================================================
# 9. 验证模型
# ============================================================

@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=(device.type == "cuda"),
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy


# ============================================================
# 10. 单个模型的完整训练流程
# ============================================================

def run_experiment(model_name):
    print("\n" + "=" * 65)
    print("开始训练模型：", model_name)
    print("=" * 65)

    print("正在加载本地缓存中的 torchvision 预训练权重……")
    model = build_model(model_name).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda"),
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_accuracy = 0.0
    start_time = time.time()

    for epoch in range(EPOCHS):
        epoch_start = time.time()

        print(f"\n第 {epoch + 1}/{EPOCHS} 轮训练开始……")

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
        )

        val_loss, val_acc = validate(
            model,
            val_loader,
            criterion,
        )

        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        epoch_time = time.time() - epoch_start

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}% | "
            f"耗时: {epoch_time / 60:.2f}分钟"
        )

        # 保存验证集准确率最高的模型
        if val_acc > best_accuracy:
            best_accuracy = val_acc

            save_path = os.path.join(
                WEIGHT_DIR,
                model_name + "_best.pth",
            )

            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": train_dataset.class_to_idx,
                    "best_accuracy": best_accuracy,
                    "epoch": epoch + 1,
                },
                save_path,
            )

            print(f"已保存当前最佳模型：{save_path}")

    total_time = time.time() - start_time

    history_path = os.path.join(
        OUTPUT_DIR,
        model_name + "_history.json",
    )

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4, ensure_ascii=False)

    print("\n模型训练结束：", model_name)
    print("最佳验证准确率：", round(best_accuracy, 2), "%")
    print("总训练时间：", round(total_time / 60, 2), "分钟")

    # 释放显存和内存
    del model
    del optimizer
    del scaler
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "best_val_accuracy": best_accuracy,
        "training_time_min": total_time / 60,
    }


# ============================================================
# 11. 依次训练 ConvNeXt-Tiny 和 ResNet-50
# ============================================================

def main():
    results = []

    models = [
        "convnext_tiny",
        "resnet50",
    ]

    for model_name in models:
        result = run_experiment(model_name)
        results.append(result)

    # ========================================================
    # 12. 保存模型对比结果
    # ========================================================

    result_df = pd.DataFrame(results)

    result_path = os.path.join(
        OUTPUT_DIR,
        "model_comparison.csv",
    )

    result_df.to_csv(
        result_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 65)
    print("模型对比实验结果")
    print("=" * 65)
    print(result_df.to_string(index=False))

    # ========================================================
    # 13. 绘制训练损失曲线和准确率曲线
    # ========================================================

    for metric, title, ylabel in [
        ("loss", "Training and Validation Loss", "Loss"),
        ("acc", "Training and Validation Accuracy", "Accuracy (%)"),
    ]:
        plt.figure(figsize=(10, 6))

        for model_name in models:
            history_path = os.path.join(
                OUTPUT_DIR,
                model_name + "_history.json",
            )

            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)

            epochs = range(1, len(history["train_" + metric]) + 1)

            plt.plot(
                epochs,
                history["train_" + metric],
                marker="o",
                label=model_name + " Train",
            )

            plt.plot(
                epochs,
                history["val_" + metric],
                marker="s",
                linestyle="--",
                label=model_name + " Validation",
            )

        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.xticks(range(1, EPOCHS + 1))
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        figure_path = os.path.join(
            OUTPUT_DIR,
            metric + "_comparison.png",
        )

        plt.savefig(figure_path, dpi=300)
        plt.close()

        print("已保存曲线：", figure_path)

    print("\n全部实验完成！")
    print("模型权重目录：", WEIGHT_DIR)
    print("实验结果目录：", OUTPUT_DIR)


if __name__ == "__main__":
    main()
