#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <algorithm>

// Simple int8 tensor with per-tensor scale (for intermediate activations)
struct TensorI8 {
    int8_t* data;
    int n, c, h, w;
    float scale;  // data = round(float_val / scale), clamped to [-128,127]
    bool owns_data;

    TensorI8() : data(nullptr), n(0), c(0), h(0), w(0), scale(1.0f), owns_data(false) {}

    TensorI8(int n_, int c_, int h_, int w_, float sc = 1.0f)
        : data(nullptr), n(n_), c(c_), h(h_), w(w_), scale(sc), owns_data(true)
    {
        size_t sz = (size_t)n * c * h * w;
        data = (int8_t*)malloc(sz * sizeof(int8_t));
        if (!data) { fprintf(stderr, "OOM: TensorI8(%d,%d,%d,%d)\n", n,c,h,w); exit(1); }
    }

    ~TensorI8() { if (owns_data && data) free(data); }

    TensorI8(const TensorI8&) = delete;
    TensorI8& operator=(const TensorI8&) = delete;

    TensorI8(TensorI8&& other) noexcept
        : data(other.data), scale(other.scale),
          n(other.n), c(other.c), h(other.h), w(other.w), owns_data(other.owns_data)
    {
        other.data = nullptr;
        other.owns_data = false;
    }

    TensorI8& operator=(TensorI8&& other) noexcept {
        if (this != &other) {
            if (owns_data && data) free(data);
            data = other.data; scale = other.scale;
            n = other.n; c = other.c; h = other.h; w = other.w;
            owns_data = other.owns_data;
            other.data = nullptr; other.owns_data = false;
        }
        return *this;
    }

    size_t size() const { return (size_t)n * c * h * w; }

    int8_t& at(int ni, int ci, int hi, int wi) {
        return data[ni * c * h * w + ci * h * w + hi * w + wi];
    }
    const int8_t& at(int ni, int ci, int hi, int wi) const {
        return data[ni * c * h * w + ci * h * w + hi * w + wi];
    }

    int8_t* ch(int ci) { return data + ci * h * w; }
    const int8_t* ch(int ci) const { return data + ci * h * w; }

    void zero() { memset(data, 0, size() * sizeof(int8_t)); }
};
