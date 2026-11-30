#include "hw_recommend.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    const char *name;
    double memory_gb;
    double tflops;
    double power_w;
    int num_cores;
} AcceleratorSpec;

typedef struct {
    DeviceType type;
    const char *variant;
    int count;
    double total_time;
    double load_time;
    double transfer_time;
    double inf_time;
    double power_w;
    double energy_j;
    double time_norm;
    double energy_norm;
    double total_score;
} Option;

static const double K_BW_SSD_TO_CPU_GBPS = 7.0;
static const double K_BW_CPU_TO_GPU_GBPS = 32.0;
static const double K_BW_CPU_TO_NPU_GBPS = 32.0;

static const double K_VCPU_GFLOPS_PER_CORE = 5.0;
static const double K_VCPU_POWER_W_PER_CORE = 5.0;
static const double K_VCPU_RAM_GB_PER_CORE = 4.0;
static const int K_VCPU_MAX_CORES = 16;

static const AcceleratorSpec K_VGPU_VARIANTS[] = {
    {"small", 8.0, 50.0, 75.0, 2},
    {"medium", 16.0, 100.0, 150.0, 4},
    {"large", 24.0, 150.0, 200.0, 1},
    {"xlarge", 40.0, 312.0, 250.0, 3},
    {"xxlarge", 80.0, 1000.0, 700.0, 2},
};

static const AcceleratorSpec K_VNPU_VARIANTS[] = {
    {"small", 4.0, 100.0, 40.0, 1},
    {"medium", 8.0, 500.0, 60.0, 1},
    {"large", 5.0, 1000.0, 100.0, 1},
    {"xlarge", 10.0, 1836.0, 150.0, 1},
};

static int ceil_div_double(double numerator, double denominator) {
    if (denominator <= 0.0) {
        return 999;
    }
    if (numerator <= 0.0) {
        return 0;
    }
    return (int)ceil(numerator / denominator);
}

static void calc_cpu_time(
    int vcpu_cores,
    double weight_gb,
    double flops_gflops,
    double *total_time,
    double *load_time,
    double *inference_time
) {
    *load_time = (K_BW_SSD_TO_CPU_GBPS > 0.0) ? (weight_gb / K_BW_SSD_TO_CPU_GBPS) : 999.0;
    {
        const double compute_power = (double)vcpu_cores * K_VCPU_GFLOPS_PER_CORE;
        *inference_time = (compute_power > 0.0) ? (flops_gflops / compute_power) : 999.0;
    }
    *total_time = *load_time + *inference_time;
}

static void calc_gpu_time(
    const AcceleratorSpec *spec,
    int count,
    double weight_gb,
    double activation_gb,
    double flops_tflops,
    double *total_time,
    double *load_time,
    double *transfer_time,
    double *inference_time
) {
    *load_time = weight_gb / K_BW_SSD_TO_CPU_GBPS + weight_gb / K_BW_CPU_TO_GPU_GBPS;
    *transfer_time = (activation_gb > 0.0) ? (activation_gb / K_BW_CPU_TO_GPU_GBPS) : 0.0;
    {
        const double total_compute = spec->tflops * (double)count;
        *inference_time = (total_compute > 0.0) ? (flops_tflops / total_compute) : 999.0;
    }
    *total_time = *load_time + *transfer_time + *inference_time;
}

static void calc_npu_time(
    const AcceleratorSpec *spec,
    int count,
    double weight_gb,
    double activation_gb,
    double flops_tflops,
    double *total_time,
    double *load_time,
    double *transfer_time,
    double *inference_time
) {
    *load_time = weight_gb / K_BW_SSD_TO_CPU_GBPS + weight_gb / K_BW_CPU_TO_NPU_GBPS;
    *transfer_time = (activation_gb > 0.0) ? (activation_gb / K_BW_CPU_TO_NPU_GBPS) : 0.0;
    {
        const double total_compute = spec->tflops * (double)count;
        *inference_time = (total_compute > 0.0) ? (flops_tflops / total_compute) : 999.0;
    }
    *total_time = *load_time + *transfer_time + *inference_time;
}

static int select_minimal_accelerator(
    double required_memory_gb,
    double required_tflops,
    const AcceleratorSpec *variants,
    size_t variant_count,
    size_t *selected_index,
    int *selected_count
) {
    size_t i;
    int found = 0;
    double best_total_power = 0.0;

    *selected_index = 0;
    *selected_count = 0;

    for (i = 0; i < variant_count; i++) {
        const AcceleratorSpec *spec = &variants[i];
        const int memory_count = ceil_div_double(required_memory_gb, spec->memory_gb);
        const int compute_count = (spec->tflops > 0.0) ? ceil_div_double(required_tflops, spec->tflops) : 999;
        const int required_count = (memory_count > compute_count) ? memory_count : compute_count;
        double total_power;

        if (required_count > spec->num_cores) {
            continue;
        }
        total_power = spec->power_w * (double)required_count;

        if (!found || total_power < best_total_power) {
            found = 1;
            best_total_power = total_power;
            *selected_index = i;
            *selected_count = required_count;
        }
    }

    return found;
}

const char *device_type_to_string(DeviceType device_type) {
    switch (device_type) {
        case DEVICE_VCPU:
            return "vCPU";
        case DEVICE_VGPU:
            return "vGPU";
        case DEVICE_VNPU:
            return "vNPU";
        default:
            return "none";
    }
}

int recommend_hardware_c(const HwRequest *request, HwRecommendation *result) {
    Option options[3];
    size_t option_count = 0;
    size_t i;
    size_t best_index = 0;
    double min_time;
    double max_time;
    double min_energy;
    double max_energy;
    double time_range;
    double energy_range;

    const double weight_gb = request->weight_mem_bytes / (1024.0 * 1024.0 * 1024.0);
    const double activation_gb = request->activation_mem_bytes / (1024.0 * 1024.0 * 1024.0);
    const double kv_cache_gb = request->kv_cache_mem_bytes / (1024.0 * 1024.0 * 1024.0);
    const double total_mem_gb = weight_gb + activation_gb + kv_cache_gb;
    const double flops_tflops = request->total_flops / 1e12;
    const double flops_gflops = request->total_flops / 1e9;

    (void)request->model_type;
    (void)request->seq_len;

    memset(result, 0, sizeof(*result));
    result->device_type = DEVICE_NONE;

    {
        int required_vcores = ceil_div_double(flops_gflops, K_VCPU_GFLOPS_PER_CORE);
        const double required_vram = weight_gb + activation_gb + kv_cache_gb + 1.0;
        const int max_vcpu_cores = K_VCPU_MAX_CORES;
        double available_ram;

        if (required_vcores > max_vcpu_cores) {
            required_vcores = max_vcpu_cores;
        }
        available_ram = (double)required_vcores * K_VCPU_RAM_GB_PER_CORE;

        if (available_ram >= required_vram) {
            Option *opt = &options[option_count++];
            opt->type = DEVICE_VCPU;
            opt->variant = NULL;
            opt->count = required_vcores;
            calc_cpu_time(
                required_vcores,
                weight_gb,
                flops_gflops,
                &opt->total_time,
                &opt->load_time,
                &opt->inf_time
            );
            opt->transfer_time = 0.0;
            opt->power_w = (double)required_vcores * K_VCPU_POWER_W_PER_CORE;
            opt->energy_j = opt->total_time * opt->power_w;
        }
    }

    {
        size_t selected_idx = 0;
        int selected_count = 0;
        if (select_minimal_accelerator(
                total_mem_gb,
                flops_tflops,
                K_VGPU_VARIANTS,
                sizeof(K_VGPU_VARIANTS) / sizeof(K_VGPU_VARIANTS[0]),
                &selected_idx,
                &selected_count
            )) {
            const AcceleratorSpec *spec = &K_VGPU_VARIANTS[selected_idx];
            Option *opt = &options[option_count++];
            opt->type = DEVICE_VGPU;
            opt->variant = spec->name;
            opt->count = selected_count;
            calc_gpu_time(
                spec,
                selected_count,
                weight_gb,
                activation_gb,
                flops_tflops,
                &opt->total_time,
                &opt->load_time,
                &opt->transfer_time,
                &opt->inf_time
            );
            opt->power_w = spec->power_w * (double)selected_count;
            opt->energy_j = opt->total_time * opt->power_w;
        }
    }

    {
        size_t selected_idx = 0;
        int selected_count = 0;
        if (select_minimal_accelerator(
                total_mem_gb,
                flops_tflops,
                K_VNPU_VARIANTS,
                sizeof(K_VNPU_VARIANTS) / sizeof(K_VNPU_VARIANTS[0]),
                &selected_idx,
                &selected_count
            )) {
            const AcceleratorSpec *spec = &K_VNPU_VARIANTS[selected_idx];
            Option *opt = &options[option_count++];
            opt->type = DEVICE_VNPU;
            opt->variant = spec->name;
            opt->count = selected_count;
            calc_npu_time(
                spec,
                selected_count,
                weight_gb,
                activation_gb,
                flops_tflops,
                &opt->total_time,
                &opt->load_time,
                &opt->transfer_time,
                &opt->inf_time
            );
            opt->power_w = spec->power_w * (double)selected_count;
            opt->energy_j = opt->total_time * opt->power_w;
        }
    }

    if (option_count == 0) {
        snprintf(
            result->message,
            sizeof(result->message),
            "No suitable virtual resources. Requires %.2fGB, %.3f TFLOPs",
            total_mem_gb,
            flops_tflops
        );
        result->device_type = DEVICE_VCPU;
        return 0;
    }

    min_time = max_time = options[0].total_time;
    min_energy = max_energy = options[0].energy_j;
    for (i = 1; i < option_count; i++) {
        if (options[i].total_time < min_time) {
            min_time = options[i].total_time;
        }
        if (options[i].total_time > max_time) {
            max_time = options[i].total_time;
        }
        if (options[i].energy_j < min_energy) {
            min_energy = options[i].energy_j;
        }
        if (options[i].energy_j > max_energy) {
            max_energy = options[i].energy_j;
        }
    }

    time_range = (max_time > min_time) ? (max_time - min_time) : 1.0;
    energy_range = (max_energy > min_energy) ? (max_energy - min_energy) : 1.0;

    for (i = 0; i < option_count; i++) {
        Option *opt = &options[i];
        if (time_range > 0.0) {
            opt->time_norm = 1.0 - ((opt->total_time - min_time) / time_range);
        } else {
            opt->time_norm = 0.5;
        }
        if (energy_range > 0.0) {
            opt->energy_norm = 1.0 - ((opt->energy_j - min_energy) / energy_range);
        } else {
            opt->energy_norm = 0.5;
        }
        opt->total_score = 0.6 * opt->time_norm + 0.4 * opt->energy_norm;
    }

    for (i = 1; i < option_count; i++) {
        if (options[i].total_score > options[best_index].total_score) {
            best_index = i;
        }
    }

    result->device_type = options[best_index].type;
    result->power_w = options[best_index].power_w;
    result->energy_j = options[best_index].energy_j;
    result->score_vcpu = 0;
    result->score_vgpu = 0;
    result->score_vnpu = 0;

    if (options[best_index].type == DEVICE_VCPU) {
        result->score_vcpu = 100;
        snprintf(
            result->message,
            sizeof(result->message),
            "HW Mapping: %d vCPU cores",
            options[best_index].count
        );
    } else if (options[best_index].type == DEVICE_VGPU) {
        result->score_vgpu = 100;
        snprintf(
            result->message,
            sizeof(result->message),
            "HW Mapping: %dx vGPU-%s",
            options[best_index].count,
            options[best_index].variant
        );
    } else {
        result->score_vnpu = 100;
        snprintf(
            result->message,
            sizeof(result->message),
            "HW Mapping: %dx vNPU-%s",
            options[best_index].count,
            options[best_index].variant
        );
    }

    return 0;
}
