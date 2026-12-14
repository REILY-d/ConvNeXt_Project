
from pathlib import Path
import shutil

# 获取项目目录
PROJECT_DIR = Path(__file__).resolve().parent

# 数据集目录
DATA_DIR = PROJECT_DIR / "datasets" / "tiny-imagenet-200"

# 原始验证集图片目录
SOURCE_DIR = DATA_DIR / "val" / "images"

# 将原始图片移动到val目录之外
TARGET_DIR = DATA_DIR / "val_images_original"

print("=" * 60)
print("修复验证集目录")
print("=" * 60)

# 检查原始目录
if SOURCE_DIR.exists():

    # 检查目标目录是否已经存在
    if TARGET_DIR.exists():
        print("备份目录已经存在，不重复移动。")

    else:
        shutil.move(str(SOURCE_DIR), str(TARGET_DIR))
        print("原始图片文件夹移动成功！")

elif TARGET_DIR.exists():

    print("原始图片已经移动，无需重复操作。")

else:

    raise FileNotFoundError("没有找到原始验证集图片目录！")

print("\n原始图片保存在：")
print(TARGET_DIR)

print("\n验证集目录修复完成！")
