#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv5n 训练脚本 — 居中裁剪数据集版 v2
    夹片已通过 center_crop_dataset_v2.py 居中裁剪（Letterbox版，绝对居中）
    恢复 Mosaic 增强以提高泛化能力
    RTX 3060 6GB
"""

import sys
import os

# 修复 git 路径问题（PyCharm venv 中 git-python 找不到 git.exe）
os.environ["GIT_PYTHON_GIT_EXECUTABLE"] = r"C:\Users\q6264\.workbuddy\vendor\PortableGit\mingw64\bin\git.exe"

# YOLOv5 项目路径（就是当前目录）
yolov5_path = r"D:\vmvare\final-test (3)\yolov5"
if yolov5_path not in sys.path:
    sys.path.insert(0, yolov5_path)

os.chdir(yolov5_path)

# ============================================================
# 检查 GPU
# ============================================================
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print()

# ============================================================
# 训练参数
# ============================================================
train_args = {
    # 数据和模型
    "data":   r"data/data_centered.yaml",   # 居中数据集配置
    "weights": "yolov5n.pt",               # 预训练权重
    "cfg":     "models/yolov5n.yaml",       # 模型定义

    # 训练轮数
    "epochs":  200,

    # Batch大小（RTX 3060 6GB）
    "batch_size": 16,

    # 图像尺寸
    "imgsz":   640,

    # 优化器
    "optimizer": "AdamW",

    # 学习率
    "lr0":      0.001,
    "lrf":      0.01,

    # ⚠️ 使用恢复Mosaic的v2超参数文件 ⚠️
    "hyp":      "data/hyps/hyp_centered_v2.yaml",

    # 其他
    "device":   "0",
    "workers":  4,
    "project":  r"D:\vmvare\final-test (3)\yolov5\runs",
    "name":     "train_centered",
    "exist_ok": True,
    "patience": 50,
    "save_period": 10,
    "cos_lr":   True,

    # 验证
    "noval":    False,

    # 不自动resume
    "resume":   False,
}

# ============================================================
# 开始训练
# ============================================================
if __name__ == "__main__":
    from train import main as train_main, parse_opt

    opt = parse_opt()
    for k, v in train_args.items():
        setattr(opt, k, v)

    print("=" * 60)
    print("Training: YOLOv5n 缺陷检测 (居中裁剪 v2 + 恢复Mosaic)")
    print(f"  Data:     {opt.data}")
    print(f"  Weights:  {opt.weights}")
    print(f"  Epochs:   {opt.epochs}")
    print(f"  Batch:    {opt.batch_size}")
    print(f"  Image:    {opt.imgsz}")
    print(f"  Hyp:      {opt.hyp}")
    print(f"  GPU:      {opt.device}")
    print("=" * 60)
    print()

    train_main(opt)
