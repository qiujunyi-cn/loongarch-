#!/usr/bin/env python3
"""
ONNX权重提取脚本 —— YOLOv5n版
===============================
从best.onnx中提取所有权重参数，打包为.bin格式供C++ WeightLoader读取。

二进制格式:
  [4 bytes: num_weights]
  [4 bytes: offset_0] ... [4 bytes: offset_N]  (N+1个偏移量)
  [entry_0]: [2 bytes: name_len] [name bytes] [float32 weights...]
  [entry_1]: ...
"""

import onnx
import numpy as np
import sys
import os
import struct

ONNX_PATH = r"D:\vmvare\final-test (3)\yolov5\runs\train\exp10\weights\best.onnx"
OUT_PATH = "yolov5n_weights.bin"

# 需要导出的权重名称模式（排除ONNX内部常量节点）
EXCLUDE_PREFIXES = ['/model.', 'onnx::']  # 排除所有ONNX内部常量节点

def export_weights(onnx_path, out_path):
    model = onnx.load(onnx_path)
    
    # 收集所有权重
    weights = []
    total_names = 0
    for init in model.graph.initializer:
        name = init.name
        total_names += 1
        
        # 跳过ONNX内部常量
        skip = False
        for prefix in EXCLUDE_PREFIXES:
            if name.startswith(prefix):
                skip = True
                break
        if skip:
            continue
        
        # 将数据转为float32 numpy array
        data = np.array(onnx.numpy_helper.to_array(init), dtype=np.float32)
        name_bytes = name.encode('utf-8')
        
        weights.append((name_bytes, data))
    
    # 计算二进制文件大小和偏移量
    offsets = []
    current_offset = 4 + 4 * (len(weights) + 1)  # header: count + offset array
    
    for name_bytes, data in weights:
        offsets.append(current_offset)
        entry_size = 2 + len(name_bytes) + data.nbytes
        current_offset += entry_size
    
    offsets.append(current_offset)  # 最后一个偏移量指向文件末尾
    
    # 写入文件
    with open(out_path, 'wb') as f:
        # Header: num_weights
        f.write(struct.pack('<I', len(weights)))
        
        # Offset array
        for off in offsets:
            f.write(struct.pack('<I', off))
        
        # Weight entries
        for name_bytes, data in weights:
            f.write(struct.pack('<H', len(name_bytes)))
            f.write(name_bytes)
            f.write(data.tobytes())
    
    file_size = os.path.getsize(out_path)
    print(f"导出完成!")
    print(f"  输入: {onnx_path}")
    print(f"  输出: {out_path}")
    print(f"  参数量: {len(weights)} 组 (共 {total_names} 个初始化器, 跳过 {total_names - len(weights)} 个常量)")
    print(f"  文件大小: {file_size:,} 字节 ({file_size/1024/1024:.1f} MB)")
    
    # 列出所有权重名称供验证
    print(f"\n权重列表:")
    for i, (name_bytes, data) in enumerate(weights):
        name = name_bytes.decode('utf-8')
        print(f"  [{i:3d}] {name}  shape={list(data.shape)}")


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else '.')
    export_weights(ONNX_PATH, OUT_PATH)
