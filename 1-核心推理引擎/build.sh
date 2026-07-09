#!/bin/bash
# YOLOv5n 龙芯2K0300 交叉编译脚本
# Uses stb_image (no OpenCV dependency)
# YOLOv5n: ~1.86M params, ~7MB weights, fits in 378MB RAM easily

# 设置交叉编译器路径
if [ -z "$CROSS_COMPILE" ]; then
    export PATH=/opt/cross/loongson-gnu-toolchain-8.3-x86_64-loongarch64-linux-gnu-rc1.3-1/bin:$PATH
    CROSS_COMPILE=loongarch64-linux-gnu-
fi

CXX=${CROSS_COMPILE}g++

echo "=== YOLOv5n Board Build (Optimized 320x320, -O3 -ffast-math) ==="
echo "Compiler: $CXX"
$CXX --version 2>/dev/null || echo "  (version info not available)"
echo ""
echo "Source files:"
ls -lh detect.cpp stb_image.h stb_image_write.h yolov5n_weights.bin 2>/dev/null

# 编译选项 (aggressive optimization for slow LA264 single-core)
CXXFLAGS="-O3 -ffast-math -funroll-loops -march=loongarch64 -Wall -static -I."
LDFLAGS="-lm -lpthread"

echo ""
echo "Compiling detect.cpp..."
$CXX $CXXFLAGS detect.cpp -o detect_board $LDFLAGS 2>&1

if [ $? -eq 0 ]; then
    echo ""
    echo "=== Build SUCCESS ==="
    ls -lh detect_board
    echo ""
    file detect_board 2>/dev/null || echo "  (file type not available)"
    echo ""
    echo "Usage on board:"
    echo "  ./detect_board input.jpg result.png 0.25"
else
    echo ""
    echo "=== Build FAILED ==="
    exit 1
fi
