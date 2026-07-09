"""
合并新图片到训练集
=================
将 test-images/raw-data 中的新图片重命名后加入现有训练集，
避免与现有图片的文件名冲突。
"""

import os
import shutil
from pathlib import Path

# 路径配置
NEW_RAW_DIR = Path(r"D:\vmvare\final-test (3)\test-images\test-images\raw-data")
EXISTING_DATASET = Path(r"D:\vmvare\final-test (3)\final-test\dataset")

TRAIN_IMG = EXISTING_DATASET / "images" / "train"
TRAIN_LBL = EXISTING_DATASET / "labels" / "train"


def merge_images():
    existing_files = set(os.listdir(TRAIN_IMG))

    added_flat = 0
    added_good = 0

    for cls_name in ["flat", "good"]:
        src_img_dir = NEW_RAW_DIR / "images" / cls_name
        src_lbl_dir = NEW_RAW_DIR / "labels" / cls_name

        if not src_img_dir.exists():
            continue

        for fname in sorted(os.listdir(src_img_dir)):
            # 生成新文件名: "flat_new_(1).jpg"
            stem = os.path.splitext(fname)[0]  # "flat (1)"
            ext = os.path.splitext(fname)[1]   # ".jpg"
            name_part = stem[len(cls_name):]    # " (1)"
            new_name = f"{cls_name}_new{name_part}{ext}"
            new_label_name = f"{cls_name}_new{name_part}.txt"

            if ext.lower() not in ('.jpg', '.jpeg', '.png', '.bmp'):
                continue

            # 检查是否已存在
            if new_name in existing_files:
                print(f"  [跳过] {new_name} 已存在")
                continue

            # 复制图片
            src_img = src_img_dir / fname
            dst_img = TRAIN_IMG / new_name
            shutil.copy2(src_img, dst_img)

            # 复制标注
            src_lbl = src_lbl_dir / f"{stem}.txt"
            dst_lbl = TRAIN_LBL / new_label_name
            if src_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl)
            else:
                print(f"  [警告] {fname} 无对应标注")

            if cls_name == "flat":
                added_flat += 1
            else:
                added_good += 1

    return added_flat, added_good


if __name__ == "__main__":
    print("=" * 60)
    print("合并新图片到训练集")
    print("=" * 60)
    print(f"来源: {NEW_RAW_DIR}")
    print(f"目标: {TRAIN_IMG}")
    print()

    # 合并前计数
    before = len(os.listdir(TRAIN_IMG))

    added_flat, added_good = merge_images()

    after = len(os.listdir(TRAIN_IMG))

    print()
    print(f"新增 flat: {added_flat}")
    print(f"新增 good: {added_good}")
    print(f"总计新增: {added_flat + added_good}")
    print(f"训练集原有: {before} → 现在: {after}")
    print("=" * 60)
