"""
数据集居中裁剪脚本 v2 (Letterbox版)
===============================
功能：根据YOLO标注的bbox中心，将每张图片裁剪为以夹片为中心的方形图片，
      使用Letterbox填充（黑边）确保夹片始终绝对居中，不受原图尺寸限制。

用法：
  python center_crop_dataset_v2.py
"""

import os
import sys
from pathlib import Path
from PIL import Image
import shutil

# ====== 配置 ======
DATASET_DIR = Path(r"D:\vmvare\final-test (3)\final-test\dataset")
OUTPUT_DIR = Path(r"D:\vmvare\final-test (3)\final-test\dataset_centered")

TARGET_SIZE = 640      # 输出图片尺寸（正方形）
PADDING_FACTOR = 2.0   # bbox最大边长乘以此系数 = 裁剪区域（在TARGET_SIZE内）
MIN_BBOX_SIZE = 400    # 最小裁剪区域（像素），防止bbox太小时丢失分辨率

SPLITS = ["train", "val", "test"]


def read_yolo_label(label_path):
    """读取YOLO格式标注"""
    boxes = []
    if not label_path.exists():
        return boxes
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])
                boxes.append((cls_id, cx, cy, w, h))
    return boxes


def write_yolo_label(label_path, boxes):
    """写入YOLO格式标注"""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_path, 'w') as f:
        for cls_id, cx, cy, w, h in boxes:
            f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def center_crop_letterbox(img, bboxes, target_size=TARGET_SIZE, padding_factor=PADDING_FACTOR):
    """
    以bbox中心为基准进行居中裁剪，使用Letterbox填充确保夹片绝对居中。

    返回: (new_img, new_bboxes)
        new_img: PIL Image, target_size x target_size
        new_bboxes: [(cls_id, cx, cy, w, h), ...] 归一化坐标
    """
    img_w, img_h = img.size

    # 1. 计算所有bbox的中心和最大边长
    centers_x, centers_y = [], []
    max_dim = 0
    for cls_id, cx_n, cy_n, w_n, h_n in bboxes:
        bbox_w = w_n * img_w
        bbox_h = h_n * img_h
        centers_x.append(cx_n * img_w)
        centers_y.append(cy_n * img_h)
        max_dim = max(max_dim, bbox_w, bbox_h)

    center_x = sum(centers_x) / len(centers_x)
    center_y = sum(centers_y) / len(centers_y)

    # 2. 计算需要的裁剪区域大小（在原图坐标系中）
    crop_size_raw = max(MIN_BBOX_SIZE, int(max_dim * padding_factor))
    # 限制不超过目标尺寸（保证能放进target_size）
    crop_size_raw = min(crop_size_raw, target_size)

    half = crop_size_raw / 2.0

    # 3. 计算在原图上的裁剪坐标（以bbox中心为基准）
    x1 = int(center_x - half)
    y1 = int(center_y - half)
    x2 = x1 + crop_size_raw
    y2 = y1 + crop_size_raw

    # 4. 计算需要的填充（超出图片边界时用黑边）
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - img_w)
    pad_bottom = max(0, y2 - img_h)

    # 调整裁剪坐标到图片范围内
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_w, x2)
    y2 = min(img_h, y2)

    # 5. 实际裁剪区域（在图片内的部分）
    crop_w = x2 - x1
    crop_h = y2 - y1

    # 6. 先裁剪图片，然后加黑边填充到 target_size x target_size
    cropped = img.crop((x1, y1, x2, y2))

    # 创建黑底图，把裁剪区域放在中心
    new_img = Image.new('RGB', (target_size, target_size), (0, 0, 0))
    # 计算裁剪区域在目标图中的位置（居中）
    paste_x = (target_size - crop_w) // 2
    paste_y = (target_size - crop_h) // 2
    new_img.paste(cropped, (paste_x, paste_y))

    # 7. 调整标注坐标
    # 原图上的像素坐标 → 新图上的像素坐标 → 归一化
    new_bboxes = []
    for cls_id, cx_n, cy_n, w_n, h_n in bboxes:
        px = cx_n * img_w
        py = cy_n * img_h
        pw = w_n * img_w
        ph = h_n * img_h

        # 转换到裁剪坐标系（相对裁剪区域左上角）
        new_px = px - x1 + paste_x
        new_py = py - y1 + paste_y

        # 归一化到 target_size
        new_cx = new_px / target_size
        new_cy = new_py / target_size
        new_w = pw / target_size
        new_h = ph / target_size

        # 裁剪到有效范围
        new_cx = max(0.0, min(1.0, new_cx))
        new_cy = max(0.0, min(1.0, new_cy))
        new_w = max(0.0, min(1.0, new_w))
        new_h = max(0.0, min(1.0, new_h))

        new_bboxes.append((cls_id, new_cx, new_cy, new_w, new_h))

    return new_img, new_bboxes


def process_image(img_path, label_path, out_img_dir, out_label_dir):
    """处理单张图片"""
    try:
        img = Image.open(img_path)
        bboxes = read_yolo_label(label_path)
        if not bboxes:
            print(f"  [警告] {img_path.name}: 无标注，跳过")
            return False, {}

        new_img, new_bboxes = center_crop_letterbox(img, bboxes)

        # 保存
        out_img_path = out_img_dir / img_path.name
        new_img.save(out_img_path)

        out_lbl_path = out_label_dir / label_path.name
        write_yolo_label(out_lbl_path, new_bboxes)

        return True, {"bboxes": len(new_bboxes)}

    except Exception as e:
        print(f"  [错误] {img_path.name}: {e}")
        return False, {}


def process_split(dataset_dir, output_dir, split_name):
    """处理一个数据集划分"""
    img_dir = dataset_dir / "images" / split_name
    label_dir = dataset_dir / "labels" / split_name

    out_img_dir = output_dir / "images" / split_name
    out_label_dir = output_dir / "labels" / split_name

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)

    img_files = sorted([f for f in img_dir.iterdir()
                       if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')])

    if not img_files:
        print(f"  [{split_name}] 目录为空，跳过")
        return

    print(f"\n处理 [{split_name}] 集: {len(img_files)} 张图片")

    success = 0
    failed = 0
    for idx, img_path in enumerate(img_files):
        label_path = label_dir / (img_path.stem + ".txt")
        if idx % 50 == 0 or idx == len(img_files) - 1:
            print(f"  进度: {idx+1}/{len(img_files)}...")
        ok, _ = process_image(img_path, label_path, out_img_dir, out_label_dir)
        if ok:
            success += 1
        else:
            failed += 1

    print(f"  [{split_name}] 完成: 成功={success}, 失败={failed}")


def main():
    print("=" * 60)
    print("数据集居中裁剪工具 v2 (Letterbox版)")
    print("=" * 60)
    print(f"输入目录: {DATASET_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"目标尺寸: {TARGET_SIZE}x{TARGET_SIZE}")
    print(f"Padding系数: {PADDING_FACTOR}")
    print(f"保证夹片绝对居中，超出边界用黑边填充")

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    for split in SPLITS:
        process_split(DATASET_DIR, OUTPUT_DIR, split)

    data_yaml_content = f"""# 居中裁剪后的数据集配置 (Letterbox版)
# 由 center_crop_dataset_v2.py 生成

path: {OUTPUT_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 2
names:
  0: flat    # 缺陷
  1: good    # 线
"""
    yaml_path = OUTPUT_DIR / "data.yaml"
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(data_yaml_content)

    print(f"\n{'=' * 60}")
    print(f"全部完成！")
    print(f"新数据集: {OUTPUT_DIR}")
    print(f"所有夹片已绝对居中，输出尺寸统一为 {TARGET_SIZE}x{TARGET_SIZE}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
