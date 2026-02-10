#ifndef HW_RECOMMEND_H
#define HW_RECOMMEND_H

#include <stddef.h>

typedef enum {
    DEVICE_VCPU = 0,
    DEVICE_VGPU = 1,
    DEVICE_VNPU = 2,
    DEVICE_NONE = 3
} DeviceType;

typedef struct {
    const char *model_type;
    double total_flops;
    double activation_mem_bytes;
    double weight_mem_bytes;
    double kv_cache_mem_bytes;
    int seq_len;
} HwRequest;

typedef struct {
    DeviceType device_type;
    int score_vcpu;
    int score_vgpu;
    int score_vnpu;
    double power_w;
    double energy_j;
    char message[256];
} HwRecommendation;

int recommend_hardware_c(const HwRequest *request, HwRecommendation *result);
const char *device_type_to_string(DeviceType device_type);

#endif
