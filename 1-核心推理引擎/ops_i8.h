#pragma once
#include "tensor.h"
#include "tensor_i8.h"
#include "weights.h"
#include "weights_i8.h"
#include <cmath>
#include <cstring>
#include <cstdint>

// ============================================================
// Int8 Inference Ops — Core Building Blocks
// ============================================================
// Strategy: float32 in → quantize → int8×int8 → int32 accumulate
//           → dequantize(float) + bias + SiLU → float32 out
// ============================================================

// Quantize float32 tensor to int8 (per-tensor, symmetric)
static void quantize_i8(const Tensor& src, TensorI8& dst) {
    // Find max absolute value
    float max_abs = 0.0f;
    size_t total = src.size();
    for (size_t i = 0; i < total; i++) {
        float v = fabsf(src.data[i]);
        if (v > max_abs) max_abs = v;
    }
    if (max_abs < 1e-8f) max_abs = 1e-8f;

    dst.scale = max_abs / 127.0f;
    float inv_scale = 1.0f / dst.scale;

    for (size_t i = 0; i < total; i++) {
        int v = (int)roundf(src.data[i] * inv_scale);
        if (v < -128) v = -128;
        if (v > 127) v = 127;
        dst.data[i] = (int8_t)v;
    }
}


// Int8 conv with SiLU — input float32, output float32
// Internally quantizes input to int8, does int8 matmul, then dequantizes.
static Tensor conv_silu_i8(
    const Tensor& input, const ConvWeightI8& w,
    int stride, int padding)
{
    int in_n = input.n, in_c = input.c, in_h = input.h, in_w = input.w;
    int out_c = w.out_c, k = w.kh;
    int out_h = (in_h + 2*padding - k) / stride + 1;
    int out_w = (in_w + 2*padding - k) / stride + 1;

    // Step 1: Quantize input to int8
    float max_abs = 0.0f;
    size_t total_in = input.size();
    for (size_t i = 0; i < total_in; i++) {
        float v = fabsf(input.data[i]);
        if (v > max_abs) max_abs = v;
    }
    if (max_abs < 1e-8f) max_abs = 1e-8f;
    float scale_in = max_abs / 127.0f;
    float inv_scale_in = 1.0f / scale_in;

    int8_t* in_i8 = (int8_t*)malloc(total_in);
    for (size_t i = 0; i < total_in; i++) {
        int v = (int)roundf(input.data[i] * inv_scale_in);
        if (v < -128) v = -128;
        if (v > 127) v = 127;
        in_i8[i] = (int8_t)v;
    }

    Tensor output(in_n, out_c, out_h, out_w);

    const int in_stride_i8 = in_w;

    for (int ni = 0; ni < in_n; ni++) {
        for (int oc = 0; oc < out_c; oc++) {
            int8_t* w_oc = w.weight + oc * in_c * k * k;
            float s_w = w.scale_w[oc];
            float deq_scale = scale_in * s_w;  // combined dequantization scale
            float bias = w.bias ? w.bias[oc] : 0.0f;
            float* out_ch = output.ch(oc);

            // === 3x3 stride=1 padding=1 (fast path, interior unrolled) ===
            if (k == 3 && stride == 1 && padding == 1) {
                // Interior: unrolled int8 madd with int32 accumulate
                for (int oh = 1; oh < out_h - 1; oh++) {
                    for (int ow = 1; ow < out_w - 1; ow++) {
                        int32_t sum = 0;
                        for (int ic = 0; ic < in_c; ic++) {
                            const int8_t* p = in_i8 + (size_t)ni * in_c * in_h * in_w + ic * in_h * in_w;
                            const int8_t* wk = w_oc + ic * 9;
                            int idx = oh * in_stride_i8 + ow;
                            sum += (int32_t)p[idx - in_stride_i8 - 1] * (int32_t)wk[0]
                                 + (int32_t)p[idx - in_stride_i8]      * (int32_t)wk[1]
                                 + (int32_t)p[idx - in_stride_i8 + 1]  * (int32_t)wk[2]
                                 + (int32_t)p[idx - 1]                 * (int32_t)wk[3]
                                 + (int32_t)p[idx]                     * (int32_t)wk[4]
                                 + (int32_t)p[idx + 1]                 * (int32_t)wk[5]
                                 + (int32_t)p[idx + in_stride_i8 - 1]  * (int32_t)wk[6]
                                 + (int32_t)p[idx + in_stride_i8]      * (int32_t)wk[7]
                                 + (int32_t)p[idx + in_stride_i8 + 1]  * (int32_t)wk[8];
                        }
                        float val = (float)sum * deq_scale + bias;
                        out_ch[oh * out_w + ow] = val / (1.0f + expf(-val));
                    }
                }
                // Borders
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        if (oh >= 1 && oh < out_h-1 && ow >= 1 && ow < out_w-1) continue;
                        int32_t sum = 0;
                        for (int ic = 0; ic < in_c; ic++) {
                            const int8_t* in_ch = in_i8 + (size_t)ni * in_c * in_h * in_w + ic * in_h * in_w;
                            const int8_t* wk = w_oc + ic * 9;
                            for (int kh = -1; kh <= 1; kh++) {
                                int ih = oh + kh;
                                if (ih < 0 || ih >= in_h) continue;
                                for (int kw = -1; kw <= 1; kw++) {
                                    int iw = ow + kw;
                                    if (iw < 0 || iw >= in_w) continue;
                                    sum += (int32_t)in_ch[ih * in_stride_i8 + iw] * (int32_t)wk[(kh+1)*3 + (kw+1)];
                                }
                            }
                        }
                        float val = (float)sum * deq_scale + bias;
                        out_ch[oh * out_w + ow] = val / (1.0f + expf(-val));
                    }
                }
            }
            // === 1x1 conv ===
            else if (k == 1 && stride == 1 && padding == 0) {
                size_t hw_stride = (size_t)in_h * in_w;
                size_t base = (size_t)ni * in_c * hw_stride;
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        int32_t sum = 0;
                        size_t idx = base + oh * in_w + ow;
                        for (int ic = 0; ic < in_c; ic++) {
                            sum += (int32_t)in_i8[idx + ic * hw_stride] * (int32_t)w_oc[ic];
                        }
                        float val = (float)sum * deq_scale + bias;
                        out_ch[oh * out_w + ow] = val / (1.0f + expf(-val));
                    }
                }
            }
            // === General path ===
            else {
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        int32_t sum = 0;
                        size_t base = (size_t)ni * in_c * in_h * in_w;
                        int in_h_start = oh * stride - padding;
                        int iw_start = ow * stride - padding;
                        for (int ic = 0; ic < in_c; ic++) {
                            const int8_t* in_ch = in_i8 + base + ic * in_h * in_w;
                            int8_t* wk = w_oc + ic * k * k;
                            for (int kh = 0; kh < k; kh++) {
                                int ih = in_h_start + kh;
                                if (ih < 0 || ih >= in_h) continue;
                                for (int kw = 0; kw < k; kw++) {
                                    int iw = iw_start + kw;
                                    if (iw < 0 || iw >= in_w) continue;
                                    sum += (int32_t)in_ch[ih * in_stride_i8 + iw] * (int32_t)wk[kh * k + kw];
                                }
                            }
                        }
                        float val = (float)sum * deq_scale + bias;
                        out_ch[oh * out_w + ow] = val / (1.0f + expf(-val));
                    }
                }
            }
        }
    }

    free(in_i8);
    return output;
}


// ============================================================
// Float32 ops (same as before) + int8 variants
// These ops don't benefit much from int8 since they're cheap.
// ============================================================

// Conv without activation — detection heads (keep float32)
// Reusing from ops.h would cause duplicate symbols, so we skip this.
// Detect heads use the float32 conv_noact from ops.h

// Upsample 2x (float32)
static Tensor upsample2x_f(const Tensor& x) {
    Tensor out(x.n, x.c, x.h * 2, x.w * 2);
    for (int ni = 0; ni < x.n; ni++)
        for (int ci = 0; ci < x.c; ci++)
            for (int hi = 0; hi < x.h; hi++)
                for (int wi = 0; wi < x.w; wi++) {
                    float v = x.at(ni, ci, hi, wi);
                    out.at(ni, ci, hi*2, wi*2) = v;
                    out.at(ni, ci, hi*2, wi*2+1) = v;
                    out.at(ni, ci, hi*2+1, wi*2) = v;
                    out.at(ni, ci, hi*2+1, wi*2+1) = v;
                }
    return out;
}

// MaxPool2d (float32)
static Tensor maxpool2d_f(const Tensor& x, int k, int stride, int padding) {
    int out_h = (x.h + 2*padding - k) / stride + 1;
    int out_w = (x.w + 2*padding - k) / stride + 1;
    Tensor out(x.n, x.c, out_h, out_w);

    for (int ni = 0; ni < x.n; ni++) {
        for (int ci = 0; ci < x.c; ci++) {
            for (int oh = 0; oh < out_h; oh++) {
                for (int ow = 0; ow < out_w; ow++) {
                    float max_val = -1e30f;
                    for (int kh = 0; kh < k; kh++) {
                        int ih = oh * stride + kh - padding;
                        if (ih < 0 || ih >= x.h) continue;
                        for (int kw = 0; kw < k; kw++) {
                            int iw = ow * stride + kw - padding;
                            if (iw < 0 || iw >= x.w) continue;
                            float v = x.at(ni, ci, ih, iw);
                            if (v > max_val) max_val = v;
                        }
                    }
                    out.at(ni, ci, oh, ow) = max_val;
                }
            }
        }
    }
    return out;
}

// Concat (float32)
static Tensor concat_f(const Tensor& a, const Tensor& b) {
    int oc = a.c + b.c;
    Tensor out(a.n, oc, a.h, a.w);
    for (int ni = 0; ni < a.n; ni++) {
        for (int hi = 0; hi < a.h; hi++)
            for (int wi = 0; wi < a.w; wi++) {
                for (int ci = 0; ci < a.c; ci++)
                    out.at(ni, ci, hi, wi) = a.at(ni, ci, hi, wi);
                for (int ci = 0; ci < b.c; ci++)
                    out.at(ni, a.c + ci, hi, wi) = b.at(ni, ci, hi, wi);
            }
    }
    return out;
}

// Element-wise add (float32)
static Tensor add_f(const Tensor& a, const Tensor& b) {
    Tensor out(a.n, a.c, a.h, a.w);
    for (size_t i = 0; i < a.size(); i++)
        out.data[i] = a.data[i] + b.data[i];
    return out;
}

// Float32 conv with SiLU (used for first layer and SPPF)
// (same as ops.h but avoid duplicate symbol — use inline namespace-style)
static Tensor conv_silu_f(const Tensor& input, const ConvWeight& w,
                          int stride, int padding) {
    int in_n = input.n, in_c = input.c, in_h = input.h, in_w = input.w;
    int out_c = w.out_c, k = w.kh;
    int out_h = (in_h + 2*padding - k) / stride + 1;
    int out_w = (in_w + 2*padding - k) / stride + 1;

    Tensor output(in_n, out_c, out_h, out_w);
    const int in_stride = in_w;

    for (int ni = 0; ni < in_n; ni++) {
        for (int oc = 0; oc < out_c; oc++) {
            float bias = w.bias[oc];
            float* weight_oc = w.weight + oc * in_c * k * k;
            float* out_ch = output.ch(oc);

            if (k == 1 && stride == 1 && padding == 0) {
                size_t hw_stride = (size_t)in_h * in_w;
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        float sum = bias;
                        const float* in_ptr = input.ch(0) + oh * in_w + ow;
                        for (int ic = 0; ic < in_c; ic++)
                            sum += in_ptr[ic * hw_stride] * weight_oc[ic];
                        out_ch[oh * out_w + ow] = sum / (1.0f + expf(-sum));
                    }
                }
            } else {
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        float sum = bias;
                        int in_h_start = oh * stride - padding;
                        int iw_start = ow * stride - padding;
                        for (int ic = 0; ic < in_c; ic++) {
                            const float* in_ch = input.ch(ic);
                            float* wk = weight_oc + ic * k * k;
                            for (int kh = 0; kh < k; kh++) {
                                int ih = in_h_start + kh;
                                if (ih < 0 || ih >= in_h) continue;
                                for (int kw = 0; kw < k; kw++) {
                                    int iw = iw_start + kw;
                                    if (iw < 0 || iw >= in_w) continue;
                                    sum += in_ch[ih * in_stride + iw] * wk[kh * k + kw];
                                }
                            }
                        }
                        out_ch[oh * out_w + ow] = sum / (1.0f + expf(-sum));
                    }
                }
            }
        }
    }
    return output;
}

// Float32 conv without activation (for detection heads)
static Tensor conv_noact_f(const Tensor& input, const ConvWeight& w,
                           int stride, int padding) {
    int in_n = input.n, in_c = input.c, in_h = input.h, in_w = input.w;
    int out_c = w.out_c, k = w.kh;
    int out_h = (in_h + 2*padding - k) / stride + 1;
    int out_w = (in_w + 2*padding - k) / stride + 1;

    Tensor output(in_n, out_c, out_h, out_w);
    const int in_stride = in_w;
    size_t hw_stride = (size_t)in_h * in_w;

    for (int ni = 0; ni < in_n; ni++) {
        for (int oc = 0; oc < out_c; oc++) {
            float bias = w.bias[oc];
            float* weight_oc = w.weight + oc * in_c * k * k;
            float* out_ch = output.ch(oc);

            if (k == 1) {
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        float sum = bias;
                        const float* in_ptr = input.ch(0) + oh * in_w + ow;
                        for (int ic = 0; ic < in_c; ic++)
                            sum += in_ptr[ic * hw_stride] * weight_oc[ic];
                        out_ch[oh * out_w + ow] = sum;
                    }
                }
            } else {
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        float sum = bias;
                        for (int ic = 0; ic < in_c; ic++) {
                            const float* in_ch = input.ch(ic);
                            float* wk = weight_oc + ic * k * k;
                            for (int kh = 0; kh < k; kh++) {
                                int ih = oh * stride + kh - padding;
                                if (ih < 0 || ih >= in_h) continue;
                                for (int kw = 0; kw < k; kw++) {
                                    int iw = ow * stride + kw - padding;
                                    if (iw < 0 || iw >= in_w) continue;
                                    sum += in_ch[ih * in_stride + iw] * wk[kh * k + kw];
                                }
                            }
                        }
                        out_ch[oh * out_w + ow] = sum;
                    }
                }
            }
        }
    }
    return output;
}
