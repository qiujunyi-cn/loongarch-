/**
 * YOLOv5n Detection - LoongArch64 2K0300 (Optimized: 320x320)
 * Uses stb_image for jpg/png input, stb_image_write for png output
 * No OpenCV dependency
 * YOLOv5n: 1.86M params, ~7MB weights
 *
 * Build: g++ -O2 -o detect detect.cpp -lm
 * Run:   ./detect input.jpg [output.png] [conf_threshold]
 */
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <sys/time.h>

#include "tensor.h"
#include "ops.h"
#include "weights.h"
#include "yolov5n.h"

// ============================================================
// Detection config
// ============================================================

struct Detection {
    float x1, y1, x2, y2;
    float conf;
    int cls;
};

static const float ANCHORS[3][3][2] = {
    {{10, 13}, {16, 30}, {33, 23}},
    {{30, 61}, {62, 45}, {59, 119}},
    {{116, 90}, {156, 198}, {373, 326}}
};
static const int STRIDES[3] = {8, 16, 32};
static const char* CLASS_NAMES[] = {"flat", "good"};
static const int SZ = 320;  // model input size (reduced for speed, 4x faster than 640)
static const int NUM_CLS = 2;

// ============================================================
// Simple bilinear resize (uint8 -> uint8)
// ============================================================

static unsigned char* bilinear_resize(
    const unsigned char* src, int sw, int sh, int dw, int dh, int ch)
{
    unsigned char* dst = new unsigned char[dw * dh * ch];
    float sx = (float)sw / dw;
    float sy = (float)sh / dh;

    for (int y = 0; y < dh; y++) {
        float fy = (y + 0.5f) * sy - 0.5f;
        if (fy < 0) fy = 0;
        int y0 = (int)fy;
        int y1 = y0 + 1;
        if (y1 >= sh) y1 = sh - 1;
        float wy = fy - y0;

        for (int x = 0; x < dw; x++) {
            float fx = (x + 0.5f) * sx - 0.5f;
            if (fx < 0) fx = 0;
            int x0 = (int)fx;
            int x1 = x0 + 1;
            if (x1 >= sw) x1 = sw - 1;
            float wx = fx - x0;

            for (int c = 0; c < ch; c++) {
                float v00 = src[(y0 * sw + x0) * ch + c];
                float v01 = src[(y0 * sw + x1) * ch + c];
                float v10 = src[(y1 * sw + x0) * ch + c];
                float v11 = src[(y1 * sw + x1) * ch + c];
                float v = (1-wy) * ((1-wx)*v00 + wx*v01) +
                           wy    * ((1-wx)*v10 + wx*v11);
                dst[(y * dw + x) * ch + c] = (unsigned char)(v + 0.5f);
            }
        }
    }
    return dst;
}

// ============================================================
// Post-processing
// ============================================================

static std::vector<Detection> decode_detections(
    const Tensor& det, int stride, const float anchors[3][2],
    int img_w, int img_h, float conf_thresh)
{
    std::vector<Detection> results;
    int h = det.h, w = det.w;

    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            for (int a = 0; a < 3; a++) {
                int bc = a * 7;
                float raw_cx  = det.at(0, bc+0, i, j);
                float raw_cy  = det.at(0, bc+1, i, j);
                float raw_w   = det.at(0, bc+2, i, j);
                float raw_h   = det.at(0, bc+3, i, j);
                float raw_obj = det.at(0, bc+4, i, j);
                float raw_c0  = det.at(0, bc+5, i, j);
                float raw_c1  = det.at(0, bc+6, i, j);

                float scx = 1.0f / (1.0f + expf(-raw_cx));
                float scy = 1.0f / (1.0f + expf(-raw_cy));
                float sw  = 1.0f / (1.0f + expf(-raw_w));
                float sh  = 1.0f / (1.0f + expf(-raw_h));
                float sobj = 1.0f / (1.0f + expf(-raw_obj));
                float sc0  = 1.0f / (1.0f + expf(-raw_c0));
                float sc1  = 1.0f / (1.0f + expf(-raw_c1));

                int cls_id = (sc0 >= sc1) ? 0 : 1;
                float score = sobj * (cls_id == 0 ? sc0 : sc1);
                if (score < conf_thresh) continue;

                float cx = (scx * 2.0f - 0.5f + (float)j) * stride;
                float cy = (scy * 2.0f - 0.5f + (float)i) * stride;
                float bw = (sw * 2.0f) * (sw * 2.0f) * anchors[a][0];
                float bh = (sh * 2.0f) * (sh * 2.0f) * anchors[a][1];

                float x1 = cx - bw/2;
                float y1 = cy - bh/2;
                float x2 = cx + bw/2;
                float y2 = cy + bh/2;

                x1 = x1 * img_w / SZ;
                y1 = y1 * img_h / SZ;
                x2 = x2 * img_w / SZ;
                y2 = y2 * img_h / SZ;

                x1 = std::max(0.0f, std::min(x1, (float)img_w - 1));
                y1 = std::max(0.0f, std::min(y1, (float)img_h - 1));
                x2 = std::max(0.0f, std::min(x2, (float)img_w - 1));
                y2 = std::max(0.0f, std::min(y2, (float)img_h - 1));

                if ((x2 - x1) < 3 || (y2 - y1) < 3) continue;
                results.push_back({x1, y1, x2, y2, score, cls_id});
            }
        }
    }
    return results;
}

static float compute_iou(const Detection& a, const Detection& b) {
    float x1 = std::max(a.x1, b.x1);
    float y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2);
    float y2 = std::min(a.y2, b.y2);
    float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-6f);
}

static std::vector<Detection> nms(std::vector<Detection>& boxes, float iou_thresh) {
    std::sort(boxes.begin(), boxes.end(),
        [](const Detection& a, const Detection& b) { return a.conf > b.conf; });

    std::vector<Detection> result;
    std::vector<bool> suppressed(boxes.size(), false);
    for (size_t i = 0; i < boxes.size(); i++) {
        if (suppressed[i]) continue;
        result.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); j++) {
            if (suppressed[j]) continue;
            if (boxes[i].cls == boxes[j].cls && compute_iou(boxes[i], boxes[j]) > iou_thresh) {
                suppressed[j] = true;
            }
        }
    }
    return result;
}

// ============================================================
// Draw boxes on image
// ============================================================

static void draw_boxes(unsigned char* img, int w, int h, int ch,
                       const std::vector<Detection>& dets) {
    // Colors: red=(255,0,0) for flat, green=(0,255,0) for good
    const unsigned char colors[2][3] = {{255, 0, 0}, {0, 255, 0}};
    const int box_width = 2;

    for (const auto& d : dets) {
        int x1 = (int)d.x1, y1 = (int)d.y1;
        int x2 = (int)d.x2, y2 = (int)d.y2;
        const auto& col = colors[d.cls % 2];

        // Draw horizontal lines
        for (int dx = x1; dx <= x2; dx++) {
            for (int bw = 0; bw < box_width; bw++) {
                int ty = y1 + bw;
                int by = y2 - bw;
                if (ty >= 0 && ty < h && dx >= 0 && dx < w) {
                    for (int c = 0; c < ch; c++)
                        img[(ty * w + dx) * ch + c] = col[c];
                }
                if (by >= 0 && by < h && dx >= 0 && dx < w) {
                    for (int c = 0; c < ch; c++)
                        img[(by * w + dx) * ch + c] = col[c];
                }
            }
        }
        // Draw vertical lines
        for (int dy = y1; dy <= y2; dy++) {
            for (int bw = 0; bw < box_width; bw++) {
                int lx = x1 + bw;
                int rx = x2 - bw;
                if (dy >= 0 && dy < h && lx >= 0 && lx < w) {
                    for (int c = 0; c < ch; c++)
                        img[(dy * w + lx) * ch + c] = col[c];
                }
                if (dy >= 0 && dy < h && rx >= 0 && rx < w) {
                    for (int c = 0; c < ch; c++)
                        img[(dy * w + rx) * ch + c] = col[c];
                }
            }
        }
    }
}

// ============================================================
// Timing
// ============================================================

static double get_time_sec() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return tv.tv_sec + tv.tv_usec / 1000000.0;
}

// ============================================================
// Main
// ============================================================

int main(int argc, char** argv) {
    setbuf(stdout, NULL);
    setbuf(stderr, NULL);

    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.jpg> [output.png] [conf_threshold]\n", argv[0]);
        fprintf(stderr, "  Example: %s test.jpg result.png 0.25\n", argv[0]);
        return 1;
    }

    const char* img_path = argv[1];
    const char* out_path = argc > 2 ? argv[2] : nullptr;
    float conf_thresh = argc > 3 ? atof(argv[3]) : 0.25f;

    printf("=== YOLOv5n Detect (Loongson 2K0300 + stb_image) ===\n");
    printf("Input:  %s\nConf:   %.2f\n\n", img_path, conf_thresh);

    // Load image with stb_image (returns RGB uint8)
    printf("Loading image...\n");
    int orig_w, orig_h, orig_ch;
    unsigned char* orig_img = stbi_load(img_path, &orig_w, &orig_h, &orig_ch, 3);
    if (!orig_img) {
        fprintf(stderr, "ERROR: cannot load: %s\n", img_path);
        return 1;
    }
    printf("  Size: %dx%d, channels: %d\n", orig_w, orig_h, orig_ch);

    // Resize to SZxSZ (bilinear)
    printf("Resizing to %dx%d...\n", SZ, SZ);
    unsigned char* resized = bilinear_resize(orig_img, orig_w, orig_h, SZ, SZ, 3);

    // Convert to float NCHW tensor [0,1]
    printf("Converting to tensor...\n");
    Tensor input(1, 3, SZ, SZ);
    for (int c = 0; c < 3; c++) {
        for (int y = 0; y < SZ; y++) {
            for (int x = 0; x < SZ; x++) {
                input.at(0, c, y, x) = resized[(y * SZ + x) * 3 + c] / 255.0f;
            }
        }
    }
    delete[] resized;

    // Inference
    printf("Loading weights...\n");
    YOLOv5nDetector detector("yolov5n_weights.bin");
    printf("Running inference...\n");
    double t0 = get_time_sec();
    Tensor det0, det1, det2;
    detector.forward(input, det0, det1, det2);
    double t1 = get_time_sec();
    printf("Inference time: %.2fs\n", t1 - t0);

    // Decode
    printf("\nDecoding...\n");
    auto d0 = decode_detections(det0, STRIDES[0], ANCHORS[0], orig_w, orig_h, conf_thresh);
    auto d1 = decode_detections(det1, STRIDES[1], ANCHORS[1], orig_w, orig_h, conf_thresh);
    auto d2 = decode_detections(det2, STRIDES[2], ANCHORS[2], orig_w, orig_h, conf_thresh);

    std::vector<Detection> all;
    all.insert(all.end(), d0.begin(), d0.end());
    all.insert(all.end(), d1.begin(), d1.end());
    all.insert(all.end(), d2.begin(), d2.end());
    printf("  Raw detections: %zu\n", all.size());

    // NMS
    auto final = nms(all, 0.45f);
    printf("  After NMS: %zu\n", final.size());

    // Print results
    printf("\n=== Results ===\n");
    for (size_t i = 0; i < final.size(); i++) {
        const auto& box = final[i];
        printf("  [%zu] %s: conf=%.3f, box=(%.0f,%.0f,%.0f,%.0f)\n",
               i, CLASS_NAMES[box.cls % 2], box.conf,
               box.x1, box.y1, box.x2, box.y2);
    }
    if (final.empty()) printf("  No detections.\n");

    // Save result image
    if (out_path && !final.empty()) {
        printf("\nDrawing boxes and saving to %s...\n", out_path);
        draw_boxes(orig_img, orig_w, orig_h, 3, final);
        stbi_write_png(out_path, orig_w, orig_h, 3, orig_img, orig_w * 3);
        printf("  Saved.\n");
    }

    stbi_image_free(orig_img);
    return 0;
}
