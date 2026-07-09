#!/usr/bin/env python3
"""
INT8 Weight Quantizer for YOLOv5n
=================================
Reads float32 weights binary, quantizes conv weights to per-channel int8,
keeps biases as float32. Outputs a new binary with dtype tags.

New binary format:
  [4] num_weights (uint32)
  [4*(num_weights+1)] offsets (uint32)
  Per weight:
    [2] name_len (uint16)
    [N] name (char[])
    [1] dtype (0=float32, 1=int8)
    If float32: [remaining] data
    If int8:    [2] n_scales (uint16); [4*n_scales] scales; [remaining] int8 data

Quantization: symmetric per-channel
  scale[i] = max(|weight[i]|) / 127.0
  weight_i8[i] = round(weight[i] / scale[i]), clamped to [-127, 127]
"""

import struct
import numpy as np
import os
import sys

INPUT_FILE = sys.argv[1] if len(sys.argv) > 1 else "yolov5n_weights.bin"
OUTPUT_FILE = sys.argv[2] if len(sys.argv) > 2 else "yolov5n_weights_i8.bin"


def read_weights_bin(path):
    """Read the float32 weights binary, return list of (name, data_array)."""
    with open(path, "rb") as f:
        data = f.read()

    num_weights = struct.unpack_from("<I", data, 0)[0]
    offsets = []
    for i in range(num_weights + 1):
        off = struct.unpack_from("<I", data, 4 + i * 4)[0]
        offsets.append(off)

    weights = []
    for i in range(num_weights):
        off = offsets[i]
        end_off = offsets[i + 1]
        name_len = struct.unpack_from("<H", data, off)[0]
        name = data[off + 2 : off + 2 + name_len].decode("ascii")
        float_start = off + 2 + name_len
        float_count = (end_off - float_start) // 4
        arr = np.frombuffer(data, dtype=np.float32, count=float_count, offset=float_start)
        weights.append((name, arr))

    print(f"Read {num_weights} tensors from {path} ({len(data)/1024/1024:.1f} MB)")
    return weights


def quantize_weight(arr, name, out_channels):
    """Per-channel symmetric int8 quantization.
    
    For bias tensors: keep as float32.
    For weight tensors with out_channels=1 (like cv1/cv2 conv weight for C3):
      quantize per-tensor.
    For regular conv weights [oc, ic, k, k]:
      quantize per-channel.
    """
    is_bias = name.endswith(".bias")
    
    if is_bias:
        return arr.astype(np.float32), None  # keep as float32
    
    if out_channels <= 1:
        # Per-tensor quantization
        w_max = np.max(np.abs(arr))
        if w_max < 1e-8:
            w_max = 1e-8
        scale = np.array([w_max / 127.0], dtype=np.float32)
        i8 = np.clip(np.round(arr / scale[0]), -127, 127).astype(np.int8)
        return i8, scale
    else:
        # Per-channel quantization
        # Reshape to [oc, -1]
        oc = out_channels
        reshaped = arr.reshape(oc, -1)
        scales = np.zeros(oc, dtype=np.float32)
        i8 = np.zeros_like(reshaped, dtype=np.int8)
        
        for c in range(oc):
            ch_data = reshaped[c]
            ch_max = np.max(np.abs(ch_data))
            if ch_max < 1e-8:
                ch_max = 1e-8
            scales[c] = ch_max / 127.0
            i8[c] = np.clip(np.round(ch_data / scales[c]), -127, 127)
        
        return i8.flatten(), scales


def estimate_out_channels(name, arr):
    """Estimate out_channels from weight name and size.
    
    For "...weight": guess from known YOLOv5n architecture.
    For "...bias": use the same as corresponding weight.
    """
    parts = name.split(".")
    # model.X.conv.weight  or  model.X.cv1.conv.weight  or  model.X.m.Y.cv1.conv.weight
    # model.24.m.0.weight  (detection head)
    
    # Known YOLOv5n channel config
    known = {
        "model.0.conv": 16,
        "model.1.conv": 32,
        "model.2.cv1.conv": 16,
        "model.2.cv2.conv": 16,
        "model.2.cv3.conv": 32,
        "model.2.m.0.cv1.conv": 16,
        "model.2.m.0.cv2.conv": 16,
        "model.3.conv": 64,
        "model.4.cv1.conv": 32,
        "model.4.cv2.conv": 32,
        "model.4.cv3.conv": 64,
        "model.4.m.0.cv1.conv": 32,
        "model.4.m.0.cv2.conv": 32,
        "model.4.m.1.cv1.conv": 32,
        "model.4.m.1.cv2.conv": 32,
        "model.5.conv": 128,
        "model.6.cv1.conv": 64,
        "model.6.cv2.conv": 64,
        "model.6.cv3.conv": 128,
        "model.6.m.0.cv1.conv": 64,
        "model.6.m.0.cv2.conv": 64,
        "model.6.m.1.cv1.conv": 64,
        "model.6.m.1.cv2.conv": 64,
        "model.6.m.2.cv1.conv": 64,
        "model.6.m.2.cv2.conv": 64,
        "model.7.conv": 256,
        "model.8.cv1.conv": 128,
        "model.8.cv2.conv": 128,
        "model.8.cv3.conv": 256,
        "model.8.m.0.cv1.conv": 128,
        "model.8.m.0.cv2.conv": 128,
        "model.9.cv1.conv": 128,
        "model.9.cv2.conv": 256,
        "model.10.conv": 128,
        "model.13.cv1.conv": 64,
        "model.13.cv2.conv": 64,
        "model.13.cv3.conv": 128,
        "model.13.m.0.cv1.conv": 64,
        "model.13.m.0.cv2.conv": 64,
        "model.14.conv": 64,
        "model.17.cv1.conv": 32,
        "model.17.cv2.conv": 32,
        "model.17.cv3.conv": 64,
        "model.17.m.0.cv1.conv": 32,
        "model.17.m.0.cv2.conv": 32,
        "model.18.conv": 64,
        "model.20.cv1.conv": 64,
        "model.20.cv2.conv": 64,
        "model.20.cv3.conv": 128,
        "model.20.m.0.cv1.conv": 64,
        "model.20.m.0.cv2.conv": 64,
        "model.21.conv": 128,
        "model.23.cv1.conv": 128,
        "model.23.cv2.conv": 128,
        "model.23.cv3.conv": 256,
        "model.23.m.0.cv1.conv": 128,
        "model.23.m.0.cv2.conv": 128,
        "model.24.m.0": 21,
        "model.24.m.1": 21,
        "model.24.m.2": 21,
    }
    
    # Strip .weight or .bias suffix
    base = name
    if base.endswith(".weight") or base.endswith(".bias"):
        base = base[:base.rfind(".")]
    
    if base in known:
        return known[base]
    
    # Fallback: guess from shape
    # For weights, if tensor size is oc*ic*k*k, try to guess
    total = len(arr)
    # Try common kernel sizes
    for k in [1, 3, 6]:
        for oc_candidate in range(1, 512):
            total_per_ch = total // oc_candidate
            if total_per_ch * oc_candidate != total:
                continue
            for ic_candidate in range(1, 512):
                if total_per_ch == ic_candidate * k * k:
                    return oc_candidate
    
    print(f"  WARNING: Cannot estimate out_channels for {name} (size={len(arr)}), defaulting to 1")
    return 1


def main():
    weights = read_weights_bin(INPUT_FILE)
    
    # First pass: estimate out_channels for all weights
    ch_map = {}
    for name, arr in weights:
        ch_map[name] = estimate_out_channels(name, arr)
    
    # For bias tensors, look up from corresponding weight
    for name, arr in weights:
        if name.endswith(".bias"):
            wname = name.replace(".bias", ".weight")
            if wname in ch_map:
                ch_map[name] = ch_map[wname]
    
    # Second pass: quantize
    quantized = []
    total_original = 0
    total_quantized = 0
    n_quant = 0
    
    for name, arr in weights:
        oc = ch_map.get(name, 1)
        q_result, scales = quantize_weight(arr, name, oc)
        quantized.append((name, q_result, scales))
        total_original += arr.nbytes
        if scales is not None:
            n_quant += 1
            total_quantized += q_result.nbytes + scales.nbytes
        else:
            total_quantized += q_result.nbytes
    
    print(f"\nQuantization summary:")
    print(f"  {n_quant} tensors quantized to int8")
    print(f"  Original size: {total_original/1024/1024:.2f} MB")
    print(f"  Quantized size: {total_quantized/1024/1024:.2f} MB")
    print(f"  Compression: {total_original/total_quantized:.1f}x")
    
    # Write output
    # Build data first to compute offsets
    num_weights = len(quantized)
    
    # Header: num_weights + offset table placeholder
    header_size = 4 + 4 * (num_weights + 1)
    
    chunks = []  # list of (name, data_bytes)
    for name, arr, scales in quantized:
        name_bytes = name.encode("ascii")
        name_len = len(name_bytes)
        
        if scales is not None:
            # int8
            dtype = 1
            dtype_byte = struct.pack("<B", dtype)
            n_scales_bytes = struct.pack("<H", len(scales))
            scales_bytes = scales.tobytes()
            data_bytes = arr.tobytes()
            chunk = (
                struct.pack("<H", name_len) +
                name_bytes +
                dtype_byte +
                n_scales_bytes +
                scales_bytes +
                data_bytes
            )
        else:
            # float32 (bias)
            dtype = 0
            dtype_byte = struct.pack("<B", dtype)
            data_bytes = arr.tobytes()
            chunk = (
                struct.pack("<H", name_len) +
                name_bytes +
                dtype_byte +
                data_bytes
            )
        chunks.append((name, chunk))
    
    # Compute offsets
    offsets = []
    current = header_size
    offsets.append(current)
    for name, chunk in chunks:
        current += len(chunk)
        offsets.append(current)
    
    # Write
    with open(OUTPUT_FILE, "wb") as f:
        f.write(struct.pack("<I", num_weights))
        for off in offsets:
            f.write(struct.pack("<I", off))
        for name, chunk in chunks:
            f.write(chunk)
    
    file_size = os.path.getsize(OUTPUT_FILE)
    print(f"\nWritten: {OUTPUT_FILE} ({file_size/1024/1024:.2f} MB)")
    
    # Verify: show some stats
    print("\nSample scales:")
    count = 0
    for name, arr, scales in quantized:
        if scales is not None and count < 8:
            s = scales.flatten()
            print(f"  {name}: oc={len(s)} range=[{s.min():.4f}, {s.max():.4f}]")
            count += 1


if __name__ == "__main__":
    main()
