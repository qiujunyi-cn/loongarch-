#pragma once
#include "tensor.h"
#include "weights.h"

// ============================================================
// Core Neural Network Operations
// All operations use direct computation (no im2col) to save memory
// on the 378MB 2K0300 board.
// ============================================================

// SiLU activation: x * sigmoid(x)
inline void silu_inplace(Tensor& t) {
    size_t n = t.size();
    for (size_t i = 0; i < n; i++) {
        float x = t.data[i];
        t.data[i] = x / (1.0f + expf(-x));
    }
}

// Conv2d with bias and SiLU (the basic building block of YOLOv5)
// Direct convolution - memory efficient, slower but works on 378MB
// Optimized: unrolled 3x3 s1p1 (most YOLOv5 convs), cached 1x1 stride
Tensor conv_silu(const Tensor& input, const ConvWeight& w,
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

            // === Fast path: unrolled 3x3 stride=1 padding=1 ===
            if (k == 3 && stride == 1 && padding == 1) {
                // Interior pixels: unrolled, no bounds checking
                for (int oh = 1; oh < out_h - 1; oh++) {
                    for (int ow = 1; ow < out_w - 1; ow++) {
                        float sum = bias;
                        for (int ic = 0; ic < in_c; ic++) {
                            const float* p = input.ch(ic);
                            const float* wk = weight_oc + ic * 9;
                            int idx = oh * in_stride + ow;
                            sum += p[idx - in_stride - 1] * wk[0]
                                 + p[idx - in_stride]      * wk[1]
                                 + p[idx - in_stride + 1]  * wk[2]
                                 + p[idx - 1]              * wk[3]
                                 + p[idx]                  * wk[4]
                                 + p[idx + 1]              * wk[5]
                                 + p[idx + in_stride - 1]  * wk[6]
                                 + p[idx + in_stride]      * wk[7]
                                 + p[idx + in_stride + 1]  * wk[8];
                        }
                        out_ch[oh * out_w + ow] = sum / (1.0f + expf(-sum));
                    }
                }
                // Borders: bounds-checked loop
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        if (oh >= 1 && oh < out_h-1 && ow >= 1 && ow < out_w-1) continue;
                        float sum = bias;
                        for (int ic = 0; ic < in_c; ic++) {
                            const float* in_ch = input.ch(ic);
                            const float* wk = weight_oc + ic * 9;
                            for (int kh = -1; kh <= 1; kh++) {
                                int ih = oh + kh;
                                if (ih < 0 || ih >= in_h) continue;
                                for (int kw = -1; kw <= 1; kw++) {
                                    int iw = ow + kw;
                                    if (iw < 0 || iw >= in_w) continue;
                                    sum += in_ch[ih * in_stride + iw] * wk[(kh+1)*3 + (kw+1)];
                                }
                            }
                        }
                        out_ch[oh * out_w + ow] = sum / (1.0f + expf(-sum));
                    }
                }
            }
            // === Fast path: 1x1 conv (cached stride) ===
            else if (k == 1 && stride == 1 && padding == 0) {
                int hw_stride = in_h * in_w;
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        float sum = bias;
                        const float* in_ptr = input.ch(0) + oh * in_w + ow;
                        for (int ic = 0; ic < in_c; ic++) {
                            sum += in_ptr[ic * hw_stride] * weight_oc[ic];
                        }
                        out_ch[oh * out_w + ow] = sum / (1.0f + expf(-sum));
                    }
                }
            }
            // === General path ===
            else {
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

// Conv2d without activation (used in detection heads)
// Optimized: cached strides for 1x1 convs
Tensor conv_noact(const Tensor& input, const ConvWeight& w,
                  int stride, int padding) {
    int in_n = input.n, in_c = input.c, in_h = input.h, in_w = input.w;
    int out_c = w.out_c, k = w.kh;
    int out_h = (in_h + 2*padding - k) / stride + 1;
    int out_w = (in_w + 2*padding - k) / stride + 1;

    Tensor output(in_n, out_c, out_h, out_w);

    const int in_stride = in_w;
    int hw_stride = in_h * in_w;

    for (int ni = 0; ni < in_n; ni++) {
        for (int oc = 0; oc < out_c; oc++) {
            float bias = w.bias[oc];
            float* weight_oc = w.weight + oc * in_c * k * k;
            float* out_ch = output.ch(oc);

            if (k == 1) {
                // 1x1 conv (detection heads): cached stride
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        float sum = bias;
                        const float* in_ptr = input.ch(0) + oh * in_w + ow;
                        for (int ic = 0; ic < in_c; ic++) {
                            sum += in_ptr[ic * hw_stride] * weight_oc[ic];
                        }
                        out_ch[oh * out_w + ow] = sum;
                    }
                }
            } else {
                // General path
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

// Element-wise add: out = a + b (a and b must have same shape)
Tensor add(const Tensor& a, const Tensor& b) {
    Tensor out(a.n, a.c, a.h, a.w);
    size_t n = a.size();
    for (size_t i = 0; i < n; i++) {
        out.data[i] = a.data[i] + b.data[i];
    }
    return out;
}

// Concat along channel axis
Tensor concat(const Tensor& a, const Tensor& b) {
    int out_c = a.c + b.c;
    Tensor out(a.n, out_c, a.h, a.w);
    size_t ch_size = (size_t)a.h * a.w;
    for (int i = 0; i < a.c; i++)
        memcpy(out.ch(i), a.ch(i), ch_size * sizeof(float));
    for (int i = 0; i < b.c; i++)
        memcpy(out.ch(a.c + i), b.ch(i), ch_size * sizeof(float));
    return out;
}

// MaxPool2d (kernel, stride, padding) - used in SPPF
Tensor maxpool2d(const Tensor& input, int kernel, int stride, int padding) {
    int out_h = (input.h + 2*padding - kernel) / stride + 1;
    int out_w = (input.w + 2*padding - kernel) / stride + 1;
    Tensor out(input.n, input.c, out_h, out_w);

    for (int ni = 0; ni < input.n; ni++) {
        for (int ci = 0; ci < input.c; ci++) {
            const float* in_ch = input.ch(ci);
            float* out_ch = out.ch(ci);
            for (int oh = 0; oh < out_h; oh++) {
                for (int ow = 0; ow < out_w; ow++) {
                    float max_val = -1e30f;
                    int ih0 = oh * stride - padding;
                    int iw0 = ow * stride - padding;
                    for (int kh = 0; kh < kernel; kh++) {
                        int ih = ih0 + kh;
                        if (ih < 0 || ih >= input.h) continue;
                        for (int kw = 0; kw < kernel; kw++) {
                            int iw = iw0 + kw;
                            if (iw < 0 || iw >= input.w) continue;
                            float v = in_ch[ih * input.w + iw];
                            if (v > max_val) max_val = v;
                        }
                    }
                    out_ch[oh * out_w + ow] = max_val;
                }
            }
        }
    }
    return out;
}

// Nearest-neighbor upsampling (scale_factor=2)
Tensor upsample2x(const Tensor& input) {
    int out_h = input.h * 2;
    int out_w = input.w * 2;
    Tensor out(input.n, input.c, out_h, out_w);

    for (int ni = 0; ni < input.n; ni++) {
        for (int ci = 0; ci < input.c; ci++) {
            const float* in_ch = input.ch(ci);
            float* out_ch = out.ch(ci);
            for (int ih = 0; ih < input.h; ih++) {
                for (int iw = 0; iw < input.w; iw++) {
                    float v = in_ch[ih * input.w + iw];
                    int oh0 = ih * 2, ow0 = iw * 2;
                    out_ch[oh0 * out_w + ow0] = v;
                    out_ch[oh0 * out_w + ow0 + 1] = v;
                    out_ch[(oh0 + 1) * out_w + ow0] = v;
                    out_ch[(oh0 + 1) * out_w + ow0 + 1] = v;
                }
            }
        }
    }
    return out;
}
