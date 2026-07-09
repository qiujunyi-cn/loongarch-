#pragma once
#include "tensor.h"
#include "ops.h"
#include "weights.h"
#include <cstdio>

// ============================================================
// Hardcoded YOLOv5n forward pass for 2K0300 embedded board
// YOLOv5n channels: [16, 32, 64, 128, 256]  (half of YOLOv5s)
// Parameters: ~1.86M (7.1MB float32)
// ============================================================

// --- Forward declarations ---
static Tensor c3_block(const Tensor& x, const ConvWeight& cv1, const ConvWeight& cv2,
                       const ConvWeight& cv3, int n_bottlenecks,
                       const ConvWeight* m_cv1, const ConvWeight* m_cv2,
                       bool shortcut = true);

// --- YOLOv5n Detector ---
class YOLOv5nDetector {
public:
    WeightLoader* w;

    YOLOv5nDetector(const char* weight_path) {
        w = new WeightLoader(weight_path);
    }

    ~YOLOv5nDetector() { delete w; }

    // Pre-load a conv weight pair
    ConvWeight load(int layer, const char* sub, int oc, int ic, int k) {
        char wname[256], bname[256];
        snprintf(wname, sizeof(wname), "model.%d.%s.weight", layer, sub);
        snprintf(bname, sizeof(bname), "model.%d.%s.bias", layer, sub);
        return w->load_conv(wname, bname, oc, ic, k);
    }

    // Load bottleneck conv pair
    ConvWeight load_bn(int layer, int idx, const char* sub, int oc, int ic, int k) {
        char wname[256], bname[256];
        snprintf(wname, sizeof(wname), "model.%d.m.%d.%s.weight", layer, idx, sub);
        snprintf(bname, sizeof(bname), "model.%d.m.%d.%s.bias", layer, idx, sub);
        return w->load_conv(wname, bname, oc, ic, k);
    }

    // Load detect head conv (1x1, no bias name prefix change)
    ConvWeight load_det(int idx, int oc, int ic) {
        char wname[256], bname[256];
        snprintf(wname, sizeof(wname), "model.24.m.%d.weight", idx);
        snprintf(bname, sizeof(bname), "model.24.m.%d.bias", idx);
        return w->load_conv(wname, bname, oc, ic, 1);
    }

    // Forward pass: input [1,3,640,640] -> returns three detection tensors
    void forward(const Tensor& input, Tensor& det0, Tensor& det1, Tensor& det2) {
        printf("YOLOv5n forward...\n");

        // === Backbone ===
        // 0: Conv(3->16, k=6, s=2, p=2), 640x640 -> 320x320
        auto w0 = load(0, "conv", 16, 3, 6);
        auto x = conv_silu(input, w0, 2, 2);
        printf("  model.0: %dx%dx%d\n", x.c, x.h, x.w);

        // 1: Conv(16->32, k=3, s=2, p=1), 320x320 -> 160x160
        auto w1 = load(1, "conv", 32, 16, 3);
        x = conv_silu(x, w1, 2, 1);
        printf("  model.1: %dx%dx%d\n", x.c, x.h, x.w);

        // 2: C3(32->32, n=1), 160x160
        auto w2_cv1 = load(2, "cv1.conv", 16, 32, 1);
        auto w2_cv2 = load(2, "cv2.conv", 16, 32, 1);
        auto w2_cv3 = load(2, "cv3.conv", 32, 32, 1);
        auto w2_m0_cv1 = load_bn(2, 0, "cv1.conv", 16, 16, 1);
        auto w2_m0_cv2 = load_bn(2, 0, "cv2.conv", 16, 16, 3);
        ConvWeight w2_m_cv1[] = {w2_m0_cv1};
        ConvWeight w2_m_cv2[] = {w2_m0_cv2};
        x = c3_block(x, w2_cv1, w2_cv2, w2_cv3, 1, w2_m_cv1, w2_m_cv2);
        printf("  model.2: %dx%dx%d\n", x.c, x.h, x.w);

        // 3: Conv(32->64, k=3, s=2, p=1), 160x160 -> 80x80
        auto w3 = load(3, "conv", 64, 32, 3);
        x = conv_silu(x, w3, 2, 1);
        printf("  model.3: %dx%dx%d\n", x.c, x.h, x.w);

        // 4: C3(64->64, n=2), 80x80
        auto w4_cv1 = load(4, "cv1.conv", 32, 64, 1);
        auto w4_cv2 = load(4, "cv2.conv", 32, 64, 1);
        auto w4_cv3 = load(4, "cv3.conv", 64, 64, 1);
        auto w4_m0_cv1 = load_bn(4, 0, "cv1.conv", 32, 32, 1);
        auto w4_m0_cv2 = load_bn(4, 0, "cv2.conv", 32, 32, 3);
        auto w4_m1_cv1 = load_bn(4, 1, "cv1.conv", 32, 32, 1);
        auto w4_m1_cv2 = load_bn(4, 1, "cv2.conv", 32, 32, 3);
        ConvWeight w4_m_cv1[] = {w4_m0_cv1, w4_m1_cv1};
        ConvWeight w4_m_cv2[] = {w4_m0_cv2, w4_m1_cv2};
        x = c3_block(x, w4_cv1, w4_cv2, w4_cv3, 2, w4_m_cv1, w4_m_cv2);
        printf("  model.4: %dx%dx%d\n", x.c, x.h, x.w);
        auto p4 = Tensor(); // Save for later concat (model.4 output = 80x80x64)
        {
            p4 = Tensor(1, x.c, x.h, x.w);
            memcpy(p4.data, x.data, x.bytes());
        }

        // 5: Conv(64->128, k=3, s=2, p=1), 80x80 -> 40x40
        auto w5 = load(5, "conv", 128, 64, 3);
        x = conv_silu(x, w5, 2, 1);
        printf("  model.5: %dx%dx%d\n", x.c, x.h, x.w);

        // 6: C3(128->128, n=3), 40x40
        auto w6_cv1 = load(6, "cv1.conv", 64, 128, 1);
        auto w6_cv2 = load(6, "cv2.conv", 64, 128, 1);
        auto w6_cv3 = load(6, "cv3.conv", 128, 128, 1);
        auto w6_m0_cv1 = load_bn(6, 0, "cv1.conv", 64, 64, 1);
        auto w6_m0_cv2 = load_bn(6, 0, "cv2.conv", 64, 64, 3);
        auto w6_m1_cv1 = load_bn(6, 1, "cv1.conv", 64, 64, 1);
        auto w6_m1_cv2 = load_bn(6, 1, "cv2.conv", 64, 64, 3);
        auto w6_m2_cv1 = load_bn(6, 2, "cv1.conv", 64, 64, 1);
        auto w6_m2_cv2 = load_bn(6, 2, "cv2.conv", 64, 64, 3);
        ConvWeight w6_m_cv1[] = {w6_m0_cv1, w6_m1_cv1, w6_m2_cv1};
        ConvWeight w6_m_cv2[] = {w6_m0_cv2, w6_m1_cv2, w6_m2_cv2};
        x = c3_block(x, w6_cv1, w6_cv2, w6_cv3, 3, w6_m_cv1, w6_m_cv2);
        printf("  model.6: %dx%dx%d\n", x.c, x.h, x.w);

        auto p6 = Tensor(1, x.c, x.h, x.w);
        memcpy(p6.data, x.data, x.bytes()); // 40x40x128

        // 7: Conv(128->256, k=3, s=2, p=1), 40x40 -> 20x20
        auto w7 = load(7, "conv", 256, 128, 3);
        x = conv_silu(x, w7, 2, 1);
        printf("  model.7: %dx%dx%d\n", x.c, x.h, x.w);

        // 8: C3(256->256, n=1), 20x20
        auto w8_cv1 = load(8, "cv1.conv", 128, 256, 1);
        auto w8_cv2 = load(8, "cv2.conv", 128, 256, 1);
        auto w8_cv3 = load(8, "cv3.conv", 256, 256, 1);
        auto w8_m0_cv1 = load_bn(8, 0, "cv1.conv", 128, 128, 1);
        auto w8_m0_cv2 = load_bn(8, 0, "cv2.conv", 128, 128, 3);
        ConvWeight w8_m_cv1[] = {w8_m0_cv1};
        ConvWeight w8_m_cv2[] = {w8_m0_cv2};
        x = c3_block(x, w8_cv1, w8_cv2, w8_cv3, 1, w8_m_cv1, w8_m_cv2);
        printf("  model.8: %dx%dx%d\n", x.c, x.h, x.w);

        // 9: SPPF(256->256), 20x20
        x = sppf_block(x);
        printf("  model.9: %dx%dx%d\n", x.c, x.h, x.w);

        // === Neck ===
        // 10: Conv(256->128, k=1), 20x20
        auto w10 = load(10, "conv", 128, 256, 1);
        auto p10 = conv_silu(x, w10, 1, 0); // 20x20x128 (save for later concat)
        printf("  model.10: %dx%dx%d\n", p10.c, p10.h, p10.w);

        // 11: Upsample(2x), 20x20 -> 40x40
        auto u11 = upsample2x(p10); // 40x40x128
        printf("  model.11: %dx%dx%d\n", u11.c, u11.h, u11.w);

        // 12: Concat([u11, p6]) -> 40x40x256
        x = concat(u11, p6); // channels: 128 + 128 = 256
        printf("  model.12: %dx%dx%d\n", x.c, x.h, x.w);

        // 13: C3(256->128, n=1)
        auto w13_cv1 = load(13, "cv1.conv", 64, 256, 1);
        auto w13_cv2 = load(13, "cv2.conv", 64, 256, 1);
        auto w13_cv3 = load(13, "cv3.conv", 128, 128, 1);
        auto w13_m0_cv1 = load_bn(13, 0, "cv1.conv", 64, 64, 1);
        auto w13_m0_cv2 = load_bn(13, 0, "cv2.conv", 64, 64, 3);
        ConvWeight w13_m_cv1[] = {w13_m0_cv1};
        ConvWeight w13_m_cv2[] = {w13_m0_cv2};
        x = c3_block(x, w13_cv1, w13_cv2, w13_cv3, 1, w13_m_cv1, w13_m_cv2, false);
        printf("  model.13: %dx%dx%d\n", x.c, x.h, x.w);

        // 14: Conv(128->64, k=1), 40x40 -> save for concat
        auto w14 = load(14, "conv", 64, 128, 1);
        auto p14 = conv_silu(x, w14, 1, 0); // 40x40x64
        printf("  model.14: %dx%dx%d\n", p14.c, p14.h, p14.w);

        // 15: Upsample(2x), 40x40 -> 80x80
        auto u15 = upsample2x(p14); // 80x80x64
        printf("  model.15: %dx%dx%d\n", u15.c, u15.h, u15.w);

        // 16: Concat([u15, p4]) -> 80x80x128
        x = concat(u15, p4); // 64 + 64 = 128
        printf("  model.16: %dx%dx%d\n", x.c, x.h, x.w);

        // 17: C3(128->64, n=1)
        auto w17_cv1 = load(17, "cv1.conv", 32, 128, 1);
        auto w17_cv2 = load(17, "cv2.conv", 32, 128, 1);
        auto w17_cv3 = load(17, "cv3.conv", 64, 64, 1);
        auto w17_m0_cv1 = load_bn(17, 0, "cv1.conv", 32, 32, 1);
        auto w17_m0_cv2 = load_bn(17, 0, "cv2.conv", 32, 32, 3);
        ConvWeight w17_m_cv1[] = {w17_m0_cv1};
        ConvWeight w17_m_cv2[] = {w17_m0_cv2};
        x = c3_block(x, w17_cv1, w17_cv2, w17_cv3, 1, w17_m_cv1, w17_m_cv2, false);
        printf("  model.17: %dx%dx%d\n", x.c, x.h, x.w);

        auto p17 = Tensor(1, x.c, x.h, x.w);
        memcpy(p17.data, x.data, x.bytes()); // 80x80x64 -> for detection head 0

        // === Head (PANet) ===
        // 18: Conv(64->64, k=3, s=2, p=1), 80x80 -> 40x40
        auto w18 = load(18, "conv", 64, 64, 3);
        x = conv_silu(x, w18, 2, 1);
        printf("  model.18: %dx%dx%d\n", x.c, x.h, x.w);

        // 19: Concat([x, p14]) -> 40x40x128
        x = concat(x, p14); // 64 + 64 = 128
        printf("  model.19: %dx%dx%d\n", x.c, x.h, x.w);

        // 20: C3(128->128, n=1)
        auto w20_cv1 = load(20, "cv1.conv", 64, 128, 1);
        auto w20_cv2 = load(20, "cv2.conv", 64, 128, 1);
        auto w20_cv3 = load(20, "cv3.conv", 128, 128, 1);
        auto w20_m0_cv1 = load_bn(20, 0, "cv1.conv", 64, 64, 1);
        auto w20_m0_cv2 = load_bn(20, 0, "cv2.conv", 64, 64, 3);
        ConvWeight w20_m_cv1[] = {w20_m0_cv1};
        ConvWeight w20_m_cv2[] = {w20_m0_cv2};
        x = c3_block(x, w20_cv1, w20_cv2, w20_cv3, 1, w20_m_cv1, w20_m_cv2, false);
        printf("  model.20: %dx%dx%d\n", x.c, x.h, x.w);

        auto p20 = Tensor(1, x.c, x.h, x.w);
        memcpy(p20.data, x.data, x.bytes()); // 40x40x128 -> for detection head 1

        // 21: Conv(128->128, k=3, s=2, p=1), 40x40 -> 20x20
        auto w21 = load(21, "conv", 128, 128, 3);
        x = conv_silu(x, w21, 2, 1);
        printf("  model.21: %dx%dx%d\n", x.c, x.h, x.w);

        // 22: Concat([x, p10]) -> 20x20x256
        x = concat(x, p10); // 128 + 128 = 256
        printf("  model.22: %dx%dx%d\n", x.c, x.h, x.w);

        // 23: C3(256->256, n=1)
        auto w23_cv1 = load(23, "cv1.conv", 128, 256, 1);
        auto w23_cv2 = load(23, "cv2.conv", 128, 256, 1);
        auto w23_cv3 = load(23, "cv3.conv", 256, 256, 1);
        auto w23_m0_cv1 = load_bn(23, 0, "cv1.conv", 128, 128, 1);
        auto w23_m0_cv2 = load_bn(23, 0, "cv2.conv", 128, 128, 3);
        ConvWeight w23_m_cv1[] = {w23_m0_cv1};
        ConvWeight w23_m_cv2[] = {w23_m0_cv2};
        x = c3_block(x, w23_cv1, w23_cv2, w23_cv3, 1, w23_m_cv1, w23_m_cv2, false);
        printf("  model.23: %dx%dx%d\n", x.c, x.h, x.w);

        Tensor p23(x.n, x.c, x.h, x.w);
        memcpy(p23.data, x.data, x.bytes()); // 20x20x256 -> for detection head 2

        // === Detection Heads (1x1 conv, no activation) ===
        auto w_det0 = load_det(0, 21, 64);
        auto w_det1 = load_det(1, 21, 128);
        auto w_det2 = load_det(2, 21, 256);

        det0 = conv_noact(p17, w_det0, 1, 0);  // 80x80x21
        det1 = conv_noact(p20, w_det1, 1, 0);  // 40x40x21
        det2 = conv_noact(p23, w_det2, 1, 0);  // 20x20x21

        printf("  Detection outputs: det0=%dx%dx%d, det1=%dx%dx%d, det2=%dx%dx%d\n",
               det0.c, det0.h, det0.w, det1.c, det1.h, det1.w, det2.c, det2.h, det2.w);
    }

private:
    // SPPF block: cv1 -> 3x MaxPool(k=5,s=1,p=2) -> concat -> cv2
    // YOLOv5n: 256->128 (cv1), 512->256 (cv2)
    Tensor sppf_block(const Tensor& x) {
        auto w9_cv1 = load(9, "cv1.conv", 128, 256, 1);
        auto y = conv_silu(x, w9_cv1, 1, 0);  // 20x20x128

        auto mp1 = maxpool2d(y, 5, 1, 2);     // 20x20x128
        auto mp2 = maxpool2d(mp1, 5, 1, 2);   // 20x20x128
        auto mp3 = maxpool2d(mp2, 5, 1, 2);   // 20x20x128

        // Concat [y, mp1, mp2, mp3] -> 20x20x512
        auto cat1 = concat(y, mp1);           // 256
        auto cat2 = concat(cat1, mp2);        // 384
        auto cat3 = concat(cat2, mp3);        // 512

        auto w9_cv2 = load(9, "cv2.conv", 256, 512, 1);
        return conv_silu(cat3, w9_cv2, 1, 0); // 20x20x256
    }
};

// C3 block: splits input into two paths via 1x1 convs, runs bottlenecks on one,
// concats results, and passes through final 1x1 conv
static Tensor c3_block(const Tensor& x, const ConvWeight& cv1, const ConvWeight& cv2,
                       const ConvWeight& cv3, int n_bottlenecks,
                       const ConvWeight* m_cv1, const ConvWeight* m_cv2,
                       bool shortcut) {
    auto a = conv_silu(x, cv1, 1, 0);  // reduction path
    auto b = conv_silu(x, cv2, 1, 0);  // shortcut path

    // Apply bottlenecks on path a
    for (int i = 0; i < n_bottlenecks; i++) {
        auto t = conv_silu(a, m_cv1[i], 1, 0);   // 1x1 reduction
        t = conv_silu(t, m_cv2[i], 1, 1);         // 3x3 conv (same padding)
        if (shortcut)
            a = add(a, t);                        // residual (backbone)
        else
            a = std::move(t);                     // no residual (neck/head)
    }

    auto c = concat(a, b);
    return conv_silu(c, cv3, 1, 0);
}
