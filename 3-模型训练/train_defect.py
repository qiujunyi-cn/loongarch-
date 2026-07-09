"""
YOLOv5n 缺陷检测训练脚本
================================
在 PyCharm 中直接运行此文件即可开始训练。
使用 RTX 3060 GPU 加速。

训练完成后：
  - 最佳权重: runs/train/exp/weights/best.pt
  - 导出ONNX: python export.py --weights runs/train/exp/weights/best.pt --include onnx

然后用于龙芯2K0300板端部署。
"""

import sys
import os

# 修复 git 路径问题
os.environ["GIT_PYTHON_GIT_EXECUTABLE"] = r"C:\Users\q6264\.workbuddy\vendor\PortableGit\mingw64\bin\git.exe"
import torch
import subprocess

# 设置 git 路径（YOLOv5 的 train.py 需要）
os.environ['GIT_PYTHON_REFRESH'] = 'quiet'
os.environ['GIT_PYTHON_GIT_EXECUTABLE'] = r'C:\Users\q6264\.workbuddy\vendor\PortableGit\mingw64\bin\git.exe'

# 确保YOLOv5根目录在路径中
FILE = os.path.abspath(__file__)
ROOT = os.path.dirname(FILE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import train


def check_gpu():
    """检查GPU是否可用"""
    print("=" * 60)
    print("YOLOv5n 缺陷检测训练")
    print("=" * 60)
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name}")
        print(f"GPU 显存: {mem:.1f} GB")
        # 清理显存
        torch.cuda.empty_cache()
        print(f"显存已清理")
    else:
        print("! 警告: 未检测到GPU，将使用CPU训练（非常慢）")
    print("=" * 60)
    print()


def main():
    check_gpu()

    # 训练参数（与命令行等价）
    # python train.py --weights yolov5n.pt --cfg yolov5n.yaml --data data/defect.yaml
    #                 --epochs 200 --batch-size 16 --imgsz 640 --device 0
    #                 --hyp data/hyps/hyp.scratch-low.yaml --cache ram
    opt = {
        'weights': 'yolov5n.pt',               # 预训练权重
        'cfg': 'yolov5n.yaml',                  # 模型结构
        'data': 'data/defect.yaml',             # 数据集配置
        'hyp': 'data/hyps/hyp.scratch-low.yaml', # 低强度增强（防过拟合）
        'epochs': 200,                          # 训练轮数
        'batch_size': 16,                       # 批次大小（RTX 3060 6GB显存推荐16）
        'imgsz': 640,                           # 输入尺寸
        'rect': False,
        'resume': False,
        'nosave': False,
        'noval': False,
        'noautoanchor': False,
        'evolve': None,
        'bucket': '',
        'cache': 'ram',                         # 缓存图片到内存
        'image_weights': False,
        'device': '0',                          # 使用GPU 0
        'multi_scale': False,
        'single_cls': False,
        'adam': False,
        'sync_bn': False,
        'workers': 4,                           # 数据加载线程
        'project': 'runs/train',                # 输出目录
        'name': 'exp',                          # 实验名称
        'exist_ok': False,
        'quad': False,
        'linear_lr': False,
        'label_smoothing': 0.0,
        'patience': 50,                         # 早停耐心
        'freeze': [0],
        'save_period': -1,
        'local_rank': -1,
        'entity': None,
        'upload_dataset': False,
        'bbox_interval': -1,
        'artifact_alias': 'latest',
    }

    print("训练参数:")
    for k, v in opt.items():
        if v not in (False, None, '', -1):
            print(f"  {k}: {v}")
    print()

    # 检查数据集配置
    if not os.path.exists(opt['data']):
        print(f"! 错误: 找不到数据集配置文件 {opt['data']}")
        print(f"  请确认文件路径正确")
        return

    # 检查预训练权重，如果不存在则自动下载
    if not os.path.exists(opt['weights']) and opt['weights']:
        print(f"预训练权重 {opt['weights']} 不存在，将自动下载...")

    print("开始训练...")
    print()

    # 运行训练
    train.run(**opt)

    print()
    print("=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"结果目录: runs/train/exp/")
    print(f"最佳权重:  runs/train/exp/weights/best.pt")
    print(f"最新权重:  runs/train/exp/weights/last.pt")
    print()
    print("导出ONNX用于板端部署:")
    print(f"  python export.py --weights runs/train/exp/weights/best.pt --include onnx")
    print()
    print("验证模型:")
    print(f"  python val.py --weights runs/train/exp/weights/best.pt --data data/defect.yaml")
    print()
    print("检测图片:")
    print(f"  python detect.py --weights runs/train/exp/weights/best.pt --source datasets/defect/images/test")


if __name__ == '__main__':
    main()
