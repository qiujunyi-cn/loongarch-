#pragma once
#include "tensor.h"
#include "ops_i8.h"
#include "weights_i8.h"
#include <cstdio>
#include <cstring>

// ============================================================
// YOLOv5n INT8 Forward Pass (for 2K0300 embedded board)
// ============================================================
// Weights: pre-quantized int8 (per-channel scales, float32 biases)
// Activations: dynamically quantized per-tensor at each conv input
// Computing: int8×int8 → int32 → dequantize(float) + bias + SiLU → float32
// Speedup: 2-3x over float32 (smaller weights = fewer cache misses,
//           int8 MAD faster on LA264 than float FMA)
// ============================================================

// C3 block (int8 convs, float32 for concat/add)
static Tensor c3_block_i8(
    const Tensor& x,
    const ConvWeightI8& cv1, const ConvWeightI8& cv2,
    const ConvWeightI8& cv3, int n_bottlenecks,
    const ConvWeightI8* m_cv1, const ConvWeightI8* m_cv2,
    bool shortcut = true)
{
    auto a = conv_silu_i8(x, cv1, 1, 0);
    auto b = conv_silu_i8(x, cv2, 1, 0);

    for (int i = 0; i < n_bottlenecks; i++) {
        auto t = conv_silu_i8(a, m_cv1[i], 1, 0);
        t = conv_silu_i8(t, m_cv2[i], 1, 1);
        if (shortcut)
            a = add_f(a, t);
        else
            a = std::move(t);
    }

    auto c = concat_f(a, b);
    return conv_silu_i8(c, cv3, 1, 0);
}

// Detection head: dequantize int8 weights and do float32 1x1 conv (no activation)
// Detection heads are tiny (21×64×1×1) so float32 is fine
static Tensor detect_head_i8(const Tensor& input, const ConvWeightI8& w_i8) {
    int in_h = input.h, in_w = input.w, in_c = input.c;
    int out_c = w_i8.out_c;

    Tensor output(1, out_c, in_h, in_w);
    size_t hw_stride = (size_t)in_h * in_w;

    for (int oc = 0; oc < out_c; oc++) {
        float scale_w = w_i8.scale_w[oc];
        float bias = w_i8.bias[oc];
        float* out_ch = output.ch(oc);

        for (int oh = 0; oh < in_h; oh++) {
            for (int ow = 0; ow < in_w; ow++) {
                float sum = bias;
                const float* in_ptr = input.ch(0) + oh * in_w + ow;
                for (int ic = 0; ic < in_c; ic++) {
                    // Dequantize weight on the fly: w_f32 = w_i8 * scale_w
                    int wi = oc * in_c + ic;
                    sum += in_ptr[ic * hw_stride] * (float)w_i8.weight[wi] * scale_w;
                }
                out_ch[oh * in_w + ow] = sum;
            }
        }
    }
    return output;
}

// ============================================================
class YOLOv5nI8Detector {
public:
    WeightLoaderI8* w;

    YOLOv5nI8Detector(const char* weight_path) {
        w = new WeightLoaderI8(weight_path);
    }

    ~YOLOv5nI8Detector() { delete w; }

    ConvWeightI8 load_i8(int layer, const char* sub, int oc, int ic, int k) {
        char wname[256], bname[256];
        snprintf(wname, sizeof(wname), "model.%d.%s.weight", layer, sub);
        snprintf(bname, sizeof(bname), "model.%d.%s.bias", layer, sub);
        return w->load_conv_i8(wname, bname, oc, ic, k);
    }

    ConvWeightI8 load_bn_i8(int layer, int idx, const char* sub, int oc, int ic, int k) {
        char wname[256], bname[256];
        snprintf(wname, sizeof(wname), "model.%d.m.%d.%s.weight", layer, idx, sub);
        snprintf(bname, sizeof(bname), "model.%d.m.%d.%s.bias", layer, idx, sub);
        return w->load_conv_i8(wname, bname, oc, ic, k);
    }

    ConvWeightI8 load_det_i8(int idx, int oc, int ic) {
        char wname[256], bname[256];
        snprintf(wname, sizeof(wname), "model.24.m.%d.weight", idx);
        snprintf(bname, sizeof(bname), "model.24.m.%d.bias", idx);
        return w->load_conv_i8(wname, bname, oc, ic, 1);
    }

    void forward(const Tensor& input, Tensor& det0, Tensor& det1, Tensor& det2) {
        printf("YOLOv5n INT8 forward...\n");

        // === Backbone ===
        // 0: Conv(3->16, k=6, s=2, p=2) — INT8
        auto w0 = load_i8(0, "conv", 16, 3, 6);
        auto x = conv_silu_i8(input, w0, 2, 2);
        printf("  model.0: %dx%dx%d\n", x.c, x.h, x.w);

        // 1: Conv(16->32, k=3, s=2, p=1) — INT8
        auto w1 = load_i8(1, "conv", 32, 16, 3);
        x = conv_silu_i8(x, w1, 2, 1);
        printf("  model.1: %dx%dx%d\n", x.c, x.h, x.w);

        // 2: C3(32->32, n=1) — INT8
        auto w2_cv1 = load_i8(2, "cv1.conv", 16, 32, 1);
        auto w2_cv2 = load_i8(2, "cv2.conv", 16, 32, 1);
        auto w2_cv3 = load_i8(2, "cv3.conv", 32, 32, 1);
        auto w2_m0_cv1 = load_bn_i8(2, 0, "cv1.conv", 16, 16, 1);
        auto w2_m0_cv2 = load_bn_i8(2, 0, "cv2.conv", 16, 16, 3);
        ConvWeightI8 w2_m_cv1[] = {w2_m0_cv1};
        ConvWeightI8 w2_m_cv2[] = {w2_m0_cv2};
        x = c3_block_i8(x, w2_cv1, w2_cv2, w2_cv3, 1, w2_m_cv1, w2_m_cv2);
        printf("  model.2: %dx%dx%d\n", x.c, x.h, x.w);

        // 3: Conv(32->64, k=3, s=2, p=1) — INT8
        auto w3 = load_i8(3, "conv", 64, 32, 3);
        x = conv_silu_i8(x, w3, 2, 1);
        printf("  model.3: %dx%dx%d\n", x.c, x.h, x.w);

        // 4: C3(64->64, n=2) — INT8
        auto w4_cv1 = load_i8(4, "cv1.conv", 32, 64, 1);
        auto w4_cv2 = load_i8(4, "cv2.conv", 32, 64, 1);
        auto w4_cv3 = load_i8(4, "cv3.conv", 64, 64, 1);
        auto w4_m0_cv1 = load_bn_i8(4, 0, "cv1.conv", 32, 32, 1);
        auto w4_m0_cv2 = load_bn_i8(4, 0, "cv2.conv", 32, 32, 3);
        auto w4_m1_cv1 = load_bn_i8(4, 1, "cv1.conv", 32, 32, 1);
        auto w4_m1_cv2 = load_bn_i8(4, 1, "cv2.conv", 32, 32, 3);
        ConvWeightI8 w4_m_cv1[] = {w4_m0_cv1, w4_m1_cv1};
        ConvWeightI8 w4_m_cv2[] = {w4_m0_cv2, w4_m1_cv2};
        x = c3_block_i8(x, w4_cv1, w4_cv2, w4_cv3, 2, w4_m_cv1, w4_m_cv2);
        printf("  model.4: %dx%dx%d\n", x.c, x.h, x.w);

        auto p4 = Tensor(1, x.c, x.h, x.w);
        memcpy(p4.data, x.data, x.bytes());

        // 5: Conv(64->128, k=3, s=2, p=1) — INT8
        auto w5 = load_i8(5, "conv", 128, 64, 3);
        x = conv_silu_i8(x, w5, 2, 1);
        printf("  model.5: %dx%dx%d\n", x.c, x.h, x.w);

        // 6: C3(128->128, n=3) — INT8
        auto w6_cv1 = load_i8(6, "cv1.conv", 64, 128, 1);
        auto w6_cv2 = load_i8(6, "cv2.conv", 64, 128, 1);
        auto w6_cv3 = load_i8(6, "cv3.conv", 128, 128, 1);
        auto w6_m0_cv1 = load_bn_i8(6, 0, "cv1.conv", 64, 64, 1);
        auto w6_m0_cv2 = load_bn_i8(6, 0, "cv2.conv", 64, 64, 3);
        auto w6_m1_cv1 = load_bn_i8(6, 1, "cv1.conv", 64, 64, 1);
        auto w6_m1_cv2 = load_bn_i8(6, 1, "cv2.conv", 64, 64, 3);
        auto w6_m2_cv1 = load_bn_i8(6, 2, "cv1.conv", 64, 64, 1);
        auto w6_m2_cv2 = load_bn_i8(6, 2, "cv2.conv", 64, 64, 3);
        ConvWeightI8 w6_m_cv1[] = {w6_m0_cv1, w6_m1_cv1, w6_m2_cv1};
        ConvWeightI8 w6_m_cv2[] = {w6_m0_cv2, w6_m1_cv2, w6_m2_cv2};
        x = c3_block_i8(x, w6_cv1, w6_cv2, w6_cv3, 3, w6_m_cv1, w6_m_cv2);
        printf("  model.6: %dx%dx%d\n", x.c, x.h, x.w);

        auto p6 = Tensor(1, x.c, x.h, x.w);
        memcpy(p6.data, x.data, x.bytes());

        // 7: Conv(128->256, k=3, s=2, p=1) — INT8
        auto w7 = load_i8(7, "conv", 256, 128, 3);
        x = conv_silu_i8(x, w7, 2, 1);
        printf("  model.7: %dx%dx%d\n", x.c, x.h, x.w);

        // 8: C3(256->256, n=1) — INT8
        auto w8_cv1 = load_i8(8, "cv1.conv", 128, 256, 1);
        auto w8_cv2 = load_i8(8, "cv2.conv", 128, 256, 1);
        auto w8_cv3 = load_i8(8, "cv3.conv", 256, 256, 1);
        auto w8_m0_cv1 = load_bn_i8(8, 0, "cv1.conv", 128, 128, 1);
        auto w8_m0_cv2 = load_bn_i8(8, 0, "cv2.conv", 128, 128, 3);
        ConvWeightI8 w8_m_cv1[] = {w8_m0_cv1};
        ConvWeightI8 w8_m_cv2[] = {w8_m0_cv2};
        x = c3_block_i8(x, w8_cv1, w8_cv2, w8_cv3, 1, w8_m_cv1, w8_m_cv2);
        printf("  model.8: %dx%dx%d\n", x.c, x.h, x.w);

        // 9: SPPF(256->256) — INT8 convs, float32 for pool/concat
        {
            auto w9_cv1 = load_i8(9, "cv1.conv", 128, 256, 1);
            auto y = conv_silu_i8(x, w9_cv1, 1, 0);
            auto mp1 = maxpool2d_f(y, 5, 1, 2);
            auto mp2 = maxpool2d_f(mp1, 5, 1, 2);
            auto mp3 = maxpool2d_f(mp2, 5, 1, 2);
            auto cat1 = concat_f(y, mp1);
            auto cat2 = concat_f(cat1, mp2);
            auto cat3 = concat_f(cat2, mp3);
            auto w9_cv2 = load_i8(9, "cv2.conv", 256, 512, 1);
            x = conv_silu_i8(cat3, w9_cv2, 1, 0);
        }
        printf("  model.9: %dx%dx%d\n", x.c, x.h, x.w);

        // === Neck ===
        // 10: Conv(256->128, k=1) — INT8
        auto w10 = load_i8(10, "conv", 128, 256, 1);
        auto p10 = conv_silu_i8(x, w10, 1, 0);
        printf("  model.10: %dx%dx%d\n", p10.c, p10.h, p10.w);

        // 11: Upsample(2x)
        auto u11 = upsample2x_f(p10);
        printf("  model.11: %dx%dx%d\n", u11.c, u11.h, u11.w);

        // 12: Concat
        x = concat_f(u11, p6);
        printf("  model.12: %dx%dx%d\n", x.c, x.h, x.w);

        // 13: C3(256->128, n=1) — INT8
        auto w13_cv1 = load_i8(13, "cv1.conv", 64, 256, 1);
        auto w13_cv2 = load_i8(13, "cv2.conv", 64, 256, 1);
        auto w13_cv3 = load_i8(13, "cv3.conv", 128, 128, 1);
        auto w13_m0_cv1 = load_bn_i8(13, 0, "cv1.conv", 64, 64, 1);
        auto w13_m0_cv2 = load_bn_i8(13, 0, "cv2.conv", 64, 64, 3);
        ConvWeightI8 w13_m_cv1[] = {w13_m0_cv1};
        ConvWeightI8 w13_m_cv2[] = {w13_m0_cv2};
        x = c3_block_i8(x, w13_cv1, w13_cv2, w13_cv3, 1, w13_m_cv1, w13_m_cv2, false);
        printf("  model.13: %dx%dx%d\n", x.c, x.h, x.w);

        // 14: Conv(128->64, k=1) — INT8
        auto w14 = load_i8(14, "conv", 64, 128, 1);
        auto p14 = conv_silu_i8(x, w14, 1, 0);
        printf("  model.14: %dx%dx%d\n", p14.c, p14.h, p14.w);

        // 15: Upsample(2x)
        auto u15 = upsample2x_f(p14);
        printf("  model.15: %dx%dx%d\n", u15.c, u15.h, u15.w);

        // 16: Concat
        x = concat_f(u15, p4);
        printf("  model.16: %dx%dx%d\n", x.c, x.h, x.w);

        // 17: C3(128->64, n=1) — INT8
        auto w17_cv1 = load_i8(17, "cv1.conv", 32, 128, 1);
        auto w17_cv2 = load_i8(17, "cv2.conv", 32, 128, 1);
        auto w17_cv3 = load_i8(17, "cv3.conv", 64, 64, 1);
        auto w17_m0_cv1 = load_bn_i8(17, 0, "cv1.conv", 32, 32, 1);
        auto w17_m0_cv2 = load_bn_i8(17, 0, "cv2.conv", 32, 32, 3);
        ConvWeightI8 w17_m_cv1[] = {w17_m0_cv1};
        ConvWeightI8 w17_m_cv2[] = {w17_m0_cv2};
        x = c3_block_i8(x, w17_cv1, w17_cv2, w17_cv3, 1, w17_m_cv1, w17_m_cv2, false);
        printf("  model.17: %dx%dx%d\n", x.c, x.h, x.w);

        auto p17 = Tensor(1, x.c, x.h, x.w);
        memcpy(p17.data, x.data, x.bytes());

        // === PANet ===
        // 18: Conv(64->64, k=3, s=2, p=1) — INT8
        auto w18 = load_i8(18, "conv", 64, 64, 3);
        x = conv_silu_i8(x, w18, 2, 1);
        printf("  model.18: %dx%dx%d\n", x.c, x.h, x.w);

        // 19: Concat
        x = concat_f(x, p14);
        printf("  model.19: %dx%dx%d\n", x.c, x.h, x.w);

        // 20: C3(128->128, n=1) — INT8
        auto w20_cv1 = load_i8(20, "cv1.conv", 64, 128, 1);
        auto w20_cv2 = load_i8(20, "cv2.conv", 64, 128, 1);
        auto w20_cv3 = load_i8(20, "cv3.conv", 128, 128, 1);
        auto w20_m0_cv1 = load_bn_i8(20, 0, "cv1.conv", 64, 64, 1);
        auto w20_m0_cv2 = load_bn_i8(20, 0, "cv2.conv", 64, 64, 3);
        ConvWeightI8 w20_m_cv1[] = {w20_m0_cv1};
        ConvWeightI8 w20_m_cv2[] = {w20_m0_cv2};
        x = c3_block_i8(x, w20_cv1, w20_cv2, w20_cv3, 1, w20_m_cv1, w20_m_cv2, false);
        printf("  model.20: %dx%dx%d\n", x.c, x.h, x.w);

        auto p20 = Tensor(1, x.c, x.h, x.w);
        memcpy(p20.data, x.data, x.bytes());

        // 21: Conv(128->128, k=3, s=2, p=1) — INT8
        auto w21 = load_i8(21, "conv", 128, 128, 3);
        x = conv_silu_i8(x, w21, 2, 1);
        printf("  model.21: %dx%dx%d\n", x.c, x.h, x.w);

        // 22: Concat
        x = concat_f(x, p10);
        printf("  model.22: %dx%dx%d\n", x.c, x.h, x.w);

        // 23: C3(256->256, n=1) — INT8
        auto w23_cv1 = load_i8(23, "cv1.conv", 128, 256, 1);
        auto w23_cv2 = load_i8(23, "cv2.conv", 128, 256, 1);
        auto w23_cv3 = load_i8(23, "cv3.conv", 256, 256, 1);
        auto w23_m0_cv1 = load_bn_i8(23, 0, "cv1.conv", 128, 128, 1);
        auto w23_m0_cv2 = load_bn_i8(23, 0, "cv2.conv", 128, 128, 3);
        ConvWeightI8 w23_m_cv1[] = {w23_m0_cv1};
        ConvWeightI8 w23_m_cv2[] = {w23_m0_cv2};
        x = c3_block_i8(x, w23_cv1, w23_cv2, w23_cv3, 1, w23_m_cv1, w23_m_cv2, false);
        printf("  model.23: %dx%dx%d\n", x.c, x.h, x.w);

        auto p23 = Tensor(1, x.c, x.h, x.w);
        memcpy(p23.data, x.data, x.bytes());

        // === Detection Heads (1x1 conv, no activation) ===
        // Use dequantized float32 computation (tiny — only 21×64×1×1 each)
        auto w_det0 = load_det_i8(0, 21, 64);
        auto w_det1 = load_det_i8(1, 21, 128);
        auto w_det2 = load_det_i8(2, 21, 256);

        det0 = detect_head_i8(p17, w_det0);
        det1 = detect_head_i8(p20, w_det1);
        det2 = detect_head_i8(p23, w_det2);

        printf("  Detection outputs: det0=%dx%dx%d, det1=%dx%dx%d, det2=%dx%dx%d\n",
               det0.c, det0.h, det0.w, det1.c, det1.h, det1.w, det2.c, det2.h, det2.w);
    }
};
