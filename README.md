# YOLOv5n 缺陷检测训练项目

## 环境

- GPU: NVIDIA GeForce RTX 3060 Laptop GPU (6GB)
- CUDA: 12.4
- PyTorch: 2.6.0+cu124
- Python: 3.10 (venv)

## PyCharm 配置

1. 设置Python解释器:
   文件 -> 设置 -> 项目: yolov5 -> Python解释器
   选择: .venv\Scripts\python.exe

2. 运行训练:
   双击 train_defect.py -> 点击绿色三角形运行

## 数据集

- 训练集: 389张
- 验证集: 142张
- 测试集: 56张
- 类别: flat(缺陷), good(线)

## 训练后导出ONNX用于板端

python export.py --weights runs/train/exp/weights/best.pt --include onnx --imgsz 640
