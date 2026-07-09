#!/bin/bash
# Build INT8 YOLOv5n for LoongArch64 2K0300 board
# Requires: loongarch64-linux-gnu-g++ in PATH

set -e

CC=loongarch64-linux-gnu-g++
CXXFLAGS="-O3 -ffast-math -funroll-loops -march=loongarch64 -Wall -static -I."

echo "=== YOLOv5n INT8 Board Build ==="
echo "Compiler: $CC"
$CC --version 2>&1 | head -1

echo ""
echo "Compiling detect_i8.cpp (INT8 quantized inference)..."
$CC $CXXFLAGS detect_i8.cpp -o detect_i8 -lm -lpthread

echo ""
echo "=== BUILD SUCCESS ==="
ls -lh detect_i8
file detect_i8
