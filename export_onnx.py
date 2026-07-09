"""
YOLOv5n 导出ONNX脚本
====================
训练完成后运行此脚本，导出ONNX模型用于龙芯2K0300板端部署。

导出的 best.onnx 可以直接替换之前的权重，
用C++推理引擎在板端运行。
"""

import os
import sys

# 确保YOLOv5根目录在路径中
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import export


def main():
    # 权重路径（默认使用最新训练结果）
    weights = 'runs/train/exp10/weights/best.pt'

    # 如果 best.pt 不存在，尝试找其他权重
    if not os.path.exists(weights):
        # 尝试 last.pt
        alt = weights.replace('best.pt', 'last.pt')
        if os.path.exists(alt):
            weights = alt
            print(f"! best.pt 不存在，使用 last.pt")
        else:
            print(f"! 错误: 找不到权重文件 {weights}")
            print("  请先运行 train_defect.py 完成训练")
            return

    print("=" * 60)
    print("导出ONNX模型")
    print("=" * 60)
    print(f"输入权重: {weights}")
    print(f"输出格式: ONNX")
    print(f"输入尺寸: 640x640")
    print(f"简化模型: True")
    print()

    # 导出参数
    opt = {
        'weights': weights,
        'imgsz': [640, 640],
        'batch_size': 1,
        'device': 'cpu',  # 导出用CPU更稳定
        'include': ['onnx'],
        'half': False,
        'inplace': False,
        'keras': False,
        'optimize': False,
        'int8': False,
        'dynamic': False,
        'simplify': True,
        'opset': 12,
        'workspace': 4,
        'nms': False,
        'agnostic_nms': False,
        'topk_per_class': 100,
        'topk_all': 100,
        'iou_thres': 0.45,
        'conf_thres': 0.25,
        'data': 'data/defect.yaml',
    }

    # 运行导出
    export.run(**opt)

    # 检查输出
    out_path = weights.replace('.pt', '.onnx')
    if os.path.exists(out_path):
        size_mb = os.path.getsize(out_path) / 1024 / 1024
        print()
        print("=" * 60)
        print("导出成功!")
        print("=" * 60)
        print(f"ONNX模型: {out_path}")
        print(f"文件大小: {size_mb:.1f} MB")
        print()
        print("下一步:")
        print(f"  1. 用Netron检查模型结构: {out_path}")
        print(f"  2. 将模型复制到板端部署目录")
        print(f"  3. 更新C++引擎的权重文件")
    else:
        print()
        print("! 导出可能失败，请检查上面的错误信息")


if __name__ == '__main__':
    main()
