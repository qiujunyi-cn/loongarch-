#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>

// INT8 quantized conv weight (per-channel)
struct ConvWeightI8 {
    int8_t* weight;   // [out_c * in_c * k * k]  quantized to int8
    float* scale_w;   // [out_c]  per-channel scales
    float* bias;      // [out_c]  float32 bias (not quantized)
    int out_c, in_c, kh, kw;
};

// Loader for int8-quantized weights binary
class WeightLoaderI8 {
public:
    WeightLoaderI8(const char* path) {
        FILE* f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }

        fseek(f, 0, SEEK_END);
        size_t sz = ftell(f);
        fseek(f, 0, SEEK_SET);

        buf = (uint8_t*)malloc(sz);
        fread(buf, 1, sz, f);
        fclose(f);

        num_weights = *(uint32_t*)buf;
        offsets = (uint32_t*)(buf + 4);
        printf("Loaded %d weights (int8), %.1f MB\n", num_weights, sz / 1048576.0);
    }

    ~WeightLoaderI8() { if (buf) free(buf); }

    // Get raw data pointer and dtype for a weight
    // Returns: dtype (0=float32, 1=int8), data_ptr, n_scales, scales_ptr
    int get_raw(const char* name, void** out_data, int* out_n_scales, float** out_scales) {
        for (uint32_t i = 0; i < num_weights; i++) {
            uint32_t off = offsets[i];
            uint16_t name_len = *(uint16_t*)(buf + off);
            const char* wname = (const char*)(buf + off + 2);
            if (strncmp(wname, name, name_len) == 0 && strlen(name) == name_len) {
                uint8_t* p = buf + off + 2 + name_len;
                int dtype = *p;
                p += 1;

                if (dtype == 1) {
                    // int8: [2] n_scales, [4*n_scales] scales, [...] int8 data
                    int n_scales = *(uint16_t*)p;
                    p += 2;
                    *out_scales = (float*)p;
                    p += n_scales * sizeof(float);
                    *out_data = p;
                    *out_n_scales = n_scales;
                } else {
                    // float32: [...] data
                    *out_data = p;
                    *out_scales = nullptr;
                    *out_n_scales = 0;
                }
                return dtype;
            }
        }
        fprintf(stderr, "Weight not found: %s\n", name);
        return -1;
    }

    // Load float32 bias (from int8 binary, bias kept as float32)
    float* find_bias(const char* name) {
        void* data; int ns; float* sc;
        int dtype = get_raw(name, &data, &ns, &sc);
        if (dtype == 0) return (float*)data;
        fprintf(stderr, "Expected float32 for %s, got int8\n", name);
        return nullptr;
    }

    // Load int8 weight with scales
    bool load_i8(const char* wname, int8_t** out_w, float** out_s, int* out_n) {
        void* data; int ns; float* sc;
        int dtype = get_raw(wname, &data, &ns, &sc);
        if (dtype == 1) {
            *out_w = (int8_t*)data;
            *out_s = sc;
            *out_n = ns;
            return true;
        }
        fprintf(stderr, "Expected int8 for %s, got float32\n", wname);
        return false;
    }

    // Load full ConvWeightI8
    ConvWeightI8 load_conv_i8(const char* wname, const char* bname, int oc, int ic, int k) {
        ConvWeightI8 cw;
        cw.out_c = oc; cw.in_c = ic; cw.kh = cw.kw = k;
        int ns;
        if (!load_i8(wname, &cw.weight, &cw.scale_w, &ns)) {
            fprintf(stderr, "Failed to load int8 weight: %s\n", wname);
            exit(1);
        }
        cw.bias = find_bias(bname);
        return cw;
    }

private:
    uint8_t* buf = nullptr;
    uint32_t num_weights = 0;
    uint32_t* offsets = nullptr;
};
