
import shutil
from pathlib import Path
from collections import Counter

# 获取当前脚本所在目录
PROJECT_DIR = Path(__file__).resolve().parent

# 数据集根目录
DATA_DIR = PROJECT_DIR / "datasets" / "tiny-imagenet-200"

# 训练集和验证集路径
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
VAL_IMAGE_DIR = VAL_DIR / "images"
ANNOTATION_FILE = VAL_DIR / "val_annotations.txt"

print("=" * 60)
print("Tiny ImageNet-200 验证集整理程序")
print("=" * 60)

# 第一步：检查必要文件是否存在
if not TRAIN_DIR.exists():
    raise FileNotFoundError(f"训练集不存在：{TRAIN_DIR}")

if not VAL_IMAGE_DIR.exists():
    raise FileNotFoundError(f"验证集图片目录不存在：{VAL_IMAGE_DIR}")

if not ANNOTATION_FILE.exists():
    raise FileNotFoundError(f"验证集标注文件不存在：{ANNOTATION_FILE}")

# 第二步：读取训练集类别
classes = sorted([
    folder.name
    for folder in TRAIN_DIR.iterdir()
    if folder.is_dir()
])

print("训练集类别数量：", len(classes))

# 第三步：读取验证集标注文件
annotations = []

with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()

        if len(parts) < 2:
            continue

        filename = parts[0]
        class_name = parts[1]

        annotations.append((filename, class_name))

print("验证集标注数量：", len(annotations))

# 第四步：检查类别是否一致
val_classes = set(class_name for _, class_name in annotations)

if set(classes) != val_classes:
    raise ValueError("训练集与验证集的类别不一致！")

# 第五步：按照类别创建验证集文件夹
for class_name in classes:
    (VAL_DIR / class_name).mkdir(exist_ok=True)

# 第六步：将图片复制到对应类别文件夹
copied_count = 0
missing_count = 0

for filename, class_name in annotations:

    source = VAL_IMAGE_DIR / filename
    destination = VAL_DIR / class_name / filename

    if not source.exists():
        print("缺少图片：", filename)
        missing_count += 1
        continue

    # 已复制的图片不重复复制
    if not destination.exists():
        shutil.copy2(source, destination)
        copied_count += 1

# 第七步：统计整理后的验证集
class_counts = Counter()

for class_name in classes:
    folder = VAL_DIR / class_name

    image_count = sum(
        1 for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in [".jpeg", ".jpg", ".png"]
    )

    class_counts[class_name] = image_count

total_images = sum(class_counts.values())

print("\n" + "=" * 60)
print("验证集整理完成")
print("=" * 60)

print("本次复制图片数量：", copied_count)
print("缺失图片数量：", missing_count)
print("验证集类别数量：", len(classes))
print("整理后验证集图片总数：", total_images)

print("每类图片数量是否均为50：",
      all(count == 50 for count in class_counts.values()))

# 第八步：检查最终结果
if missing_count != 0:
    raise RuntimeError("存在缺失图片，请检查数据集！")

if len(classes) != 200 or total_images != 10000:
    raise RuntimeError("数据集整理结果不符合预期！")

if not all(count == 50 for count in class_counts.values()):
    raise RuntimeError("部分类别图片数量不是50张！")

print("\n数据集整理及检查全部通过！")
