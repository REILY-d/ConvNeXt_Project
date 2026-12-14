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
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights, resnet50, ResNet50_Weights


# ============================================================
# 1. 快速实验参数
# ============================================================

SEED = 42
IMAGE_SIZE = 128
BATCH_SIZE = 8
ACCUMULATION_STEPS = 1
EPOCHS = 3
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
SAMPLES_PER_CLASS = 100

# True：从之前完成第一轮训练的ConvNeXt权重继续训练
# False：从torchvision官方ImageNet-1K预训练权重重新开始
RESUME_CONVNEXT_CHECKPOINT = True

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "datasets", "tiny-imagenet-200")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
WEIGHT_DIR = os.path.join(PROJECT_DIR, "weights")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(WEIGHT_DIR, exist_ok=True)

# 旧权重只读取，不覆盖
OLD_CONVNEXT_CHECKPOINT = os.path.join(WEIGHT_DIR, "convnext_tiny_best.pth")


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
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("Tiny ImageNet-200 快速对比实验")
print("=" * 65)
print("运行设备：", device)
if device.type == "cuda":
    print("GPU型号：", torch.cuda.get_device_name(0))
    print("GPU显存：", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")
print("图片尺寸：", IMAGE_SIZE, "x", IMAGE_SIZE)
print("训练图片：每类100张，共20000张")
print("训练轮数：", EPOCHS)
print("Batch Size：", BATCH_SIZE)
print("策略：冻结骨干网络，只训练分类层")


# ============================================================
# 3. 检查数据集目录
# ============================================================

if not os.path.isdir(TRAIN_DIR):
    raise FileNotFoundError(f"训练集目录不存在：{TRAIN_DIR}")
if not os.path.isdir(VAL_DIR):
    raise FileNotFoundError(f"验证集目录不存在：{VAL_DIR}")


# ============================================================
# 4. 数据预处理
# ============================================================

mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

val_transform = transforms.Compose([
    transforms.Resize(144),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])


# ============================================================
# 5. 加载数据集，按类别均衡抽取20000张训练图片
# ============================================================

print("\n正在读取数据集……")
full_train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transform)

if full_train_dataset.class_to_idx != val_dataset.class_to_idx:
    raise ValueError("训练集和验证集类别映射不一致！")

num_classes = len(full_train_dataset.classes)
if num_classes != 200:
    raise ValueError(f"应有200个类别，实际读取到{num_classes}个类别。")

rng = random.Random(SEED)
selected_indices = []

for class_index in range(num_classes):
    class_indices = [
        i for i, target in enumerate(full_train_dataset.targets)
        if target == class_index
    ]
    if len(class_indices) < SAMPLES_PER_CLASS:
        raise ValueError(f"类别{class_index}图片不足{SAMPLES_PER_CLASS}张。")
    selected_indices.extend(rng.sample(class_indices, SAMPLES_PER_CLASS))

rng.shuffle(selected_indices)
train_dataset = Subset(full_train_dataset, selected_indices)

print("原始训练图片数量：", len(full_train_dataset))
print("快速实验训练图片数量：", len(train_dataset))
print("验证图片数量：", len(val_dataset))
print("类别数量：", num_classes)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=0, pin_memory=(device.type == "cuda")
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0, pin_memory=(device.type == "cuda")
)


# ============================================================
# 6. 创建模型，并冻结骨干网络
# ============================================================

def build_model(model_name):
    if model_name == "convnext_tiny":
        if RESUME_CONVNEXT_CHECKPOINT and os.path.isfile(OLD_CONVNEXT_CHECKPOINT):
            print("发现之前保存的ConvNeXt-Tiny第一轮权重，正在读取……")
            model = convnext_tiny(weights=None)
            checkpoint = torch.load(OLD_CONVNEXT_CHECKPOINT, map_location="cpu")

            if checkpoint.get("class_to_idx") != full_train_dataset.class_to_idx:
                raise ValueError("旧权重类别映射与当前数据集不一致，不能继续训练。")

            model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
            model.load_state_dict(checkpoint["model_state_dict"])
            print("已载入旧权重；此前最佳验证准确率：",
                  checkpoint.get("best_accuracy", "未知"))
        else:
            print("加载torchvision官方ConvNeXt-Tiny ImageNet-1K权重……")
            model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)

        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.classifier[2].parameters():
            parameter.requires_grad = True

    elif model_name == "resnet50":
        print("加载torchvision官方ResNet-50 ImageNet-1K权重……")
        model = resnet50(weights=ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
    else:
        raise ValueError(f"不支持的模型：{model_name}")

    return model


# ============================================================
# 7. 训练一个epoch
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, scaler):
    model.train()

    # ResNet的BatchNorm运行统计量保持冻结
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    optimizer.zero_grad(set_to_none=True)

    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=(device.type == "cuda")
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        if (step + 1) % ACCUMULATION_STEPS == 0 or (step + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        batch_n = labels.size(0)
        total_loss += loss.item() * batch_n
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += batch_n

        if (step + 1) % 500 == 0:
            print(f"  已处理 {step + 1}/{len(loader)} 个训练批次", flush=True)

    return total_loss / total, 100.0 * correct / total


# ============================================================
# 8. 验证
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
            enabled=(device.type == "cuda")
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        batch_n = labels.size(0)
        total_loss += loss.item() * batch_n
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += batch_n

    return total_loss / total, 100.0 * correct / total


# ============================================================
# 9. 单个模型训练流程
# ============================================================

def run_experiment(model_name):
    print("\n" + "=" * 65)
    print("开始快速训练：", model_name)
    print("=" * 65)

    model = build_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss()

    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(
        trainable_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_accuracy = 0.0
    start_time = time.time()

    for epoch in range(EPOCHS):
        epoch_start = time.time()
        print(f"\n第 {epoch + 1}/{EPOCHS} 轮训练开始……")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler
        )
        val_loss, val_acc = validate(model, val_loader, criterion)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"耗时: {(time.time() - epoch_start) / 60:.2f}分钟"
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            save_path = os.path.join(WEIGHT_DIR, model_name + "_fast_best.pth")
            torch.save({
                "model_name": model_name,
                "model_state_dict": model.state_dict(),
                "class_to_idx": full_train_dataset.class_to_idx,
                "best_accuracy": best_accuracy,
                "epoch": epoch + 1,
                "image_size": IMAGE_SIZE,
                "training_samples": len(train_dataset),
                "frozen_backbone": True,
            }, save_path)
            print("已保存快速实验最佳权重：", save_path)

    total_time = time.time() - start_time
    history_path = os.path.join(OUTPUT_DIR, model_name + "_fast_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4, ensure_ascii=False)

    print("\n模型训练结束：", model_name)
    print("最佳验证准确率：", round(best_accuracy, 2), "%")
    print("总训练时间：", round(total_time / 60, 2), "分钟")

    del model, optimizer, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "best_val_accuracy": best_accuracy,
        "training_time_min": total_time / 60,
        "training_samples": len(train_dataset),
        "image_size": IMAGE_SIZE,
        "epochs": EPOCHS,
        "frozen_backbone": True,
    }


# ============================================================
# 10. 训练两个模型并保存结果
# ============================================================

def main():
    models = ["convnext_tiny", "resnet50"]
    results = []

    for model_name in models:
        results.append(run_experiment(model_name))

    result_df = pd.DataFrame(results)
    result_path = os.path.join(OUTPUT_DIR, "model_comparison_fast.csv")
    result_df.to_csv(result_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 65)
    print("快速实验结果")
    print("=" * 65)
    print(result_df.to_string(index=False))

    for metric, title, ylabel in [
        ("loss", "Fast Experiment: Training and Validation Loss", "Loss"),
        ("acc", "Fast Experiment: Training and Validation Accuracy", "Accuracy (%)"),
    ]:
        plt.figure(figsize=(10, 6))

        for model_name in models:
            history_path = os.path.join(
                OUTPUT_DIR, model_name + "_fast_history.json"
            )
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)

            epochs = range(1, len(history["train_" + metric]) + 1)
            plt.plot(
                epochs, history["train_" + metric],
                marker="o", label=model_name + " Train"
            )
            plt.plot(
                epochs, history["val_" + metric],
                marker="s", linestyle="--",
                label=model_name + " Validation"
            )

        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.xticks(range(1, EPOCHS + 1))
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        figure_path = os.path.join(
            OUTPUT_DIR, metric + "_comparison_fast.png"
        )
        plt.savefig(figure_path, dpi=300)
        plt.close()
        print("已保存曲线：", figure_path)

    print("\n快速实验全部完成！")
    print("权重目录：", WEIGHT_DIR)
    print("结果目录：", OUTPUT_DIR)


if __name__ == "__main__":
    main()
