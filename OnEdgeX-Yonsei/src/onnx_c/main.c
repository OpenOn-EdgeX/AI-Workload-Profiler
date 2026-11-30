#define _POSIX_C_SOURCE 200809L

#include "hw_recommend.h"

#include <ctype.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>

typedef struct {
    char model_type[32];
    char model_name[1024];
    int has_model_type;
    int has_model_name;

    int batch_size;
    int img_height;
    int img_width;
    int seq_len;
    int latent_height;
    int latent_width;
    int hidden_size;
    int num_inference_steps;
    char export_device[128];
    int has_export_device;
    char dtype[16];

    int skip_flops;
    int sd_components;

    int img_height_set;
    int img_width_set;
    int latent_height_set;
    int latent_width_set;
    int seq_len_set;
} Args;

typedef struct {
    int status_seen;
    int ok;
    char error[1024];
    char mode[128];
    int compiled_program_count;
    int selected_program_count;
    int edf_count;
    int pt2_count;

    double weight_memory_mb;
    double input_memory_mb;
    double output_memory_mb;
    double total_memory_mb;
    double activation_buffer_mb;
    double activation_memory_mb;

    double weight_memory_gb;
    double kv_cache_gb;
    double state_memory_mb;
    double total_memory_gb;
    double estimated_total_memory_gb;
    double runtime_peak_memory_gb;
    int has_runtime_peak_memory;

    int has_flops;
    double flops_gflops;
} AnalysisResult;

static void print_usage(const char *prog) {
    printf("Usage:\n");
    printf("  %s -model_type <type> -model_name <name_or_path> [options]\n\n", prog);
    printf("Options:\n");
    printf("  -model_type <cv|llm|diffusion|rnn|lstm|text-to-audio|voice>\n");
    printf("  -model_name <name_or_path>\n");
    printf("  -batch_size <int>           (default: 1)\n");
    printf("  -img_size, --image_size <int>      (sets both height/width)\n");
    printf("  -img_height, --image_height <int> (default: 224, diffusion default: 512)\n");
    printf("  -img_width, --image_width <int>   (default: 224, diffusion default: 512)\n");
    printf("  -seq_len <int>              (default: 1024; diffusion default maps to 77)\n");
    printf("  --text_seq_len <int>        (alias of -seq_len)\n");
    printf("  -latent_height <int>        (default: 128; diffusion default: img_height/8)\n");
    printf("  -latent_width <int>         (default: 128; diffusion default: img_width/8)\n");
    printf("  -hidden_size <int>          (default: 2048)\n");
    printf("  --num_inference_steps <int> (default: 1)\n");
    printf("  --dtype <auto|fp16|bf16|fp32> (default: auto)\n");
    printf("  --export_device <device>\n");
    printf("  --skip_flops\n");
    printf("  --sd_components\n");
    printf("  -h, --help\n");
}

static int parse_int_arg(const char *s, int *out) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (s[0] == '\0' || end == s || *end != '\0') {
        return -1;
    }
    *out = (int)v;
    return 0;
}

static int is_valid_model_type(const char *model_type) {
    static const char *kAllowed[] = {"cv", "llm", "diffusion", "rnn", "lstm", "text-to-audio", "voice"};
    size_t i;
    for (i = 0; i < sizeof(kAllowed) / sizeof(kAllowed[0]); i++) {
        if (strcmp(model_type, kAllowed[i]) == 0) {
            return 1;
        }
    }
    return 0;
}

static int is_valid_dtype(const char *dtype) {
    static const char *kAllowed[] = {"auto", "fp16", "bf16", "fp32"};
    size_t i;
    for (i = 0; i < sizeof(kAllowed) / sizeof(kAllowed[0]); i++) {
        if (strcmp(dtype, kAllowed[i]) == 0) {
            return 1;
        }
    }
    return 0;
}

static void init_args(Args *args) {
    memset(args, 0, sizeof(*args));
    args->batch_size = 1;
    args->img_height = 224;
    args->img_width = 224;
    args->seq_len = 1024;
    args->latent_height = 128;
    args->latent_width = 128;
    args->hidden_size = 2048;
    args->num_inference_steps = 1;
    strncpy(args->dtype, "auto", sizeof(args->dtype) - 1);
}

static int has_suffix(const char *s, const char *suffix) {
    size_t n = strlen(s);
    size_t m = strlen(suffix);
    if (m > n) {
        return 0;
    }
    return strcmp(s + n - m, suffix) == 0;
}

static int is_split_artifact_path(const char *path) {
    struct stat st;
    DIR *dir;
    struct dirent *entry;
    int has_edf = 0;
    int has_pt2 = 0;

    if (stat(path, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return 0;
    }

    dir = opendir(path);
    if (!dir) {
        return 0;
    }

    while ((entry = readdir(dir)) != NULL) {
        if (has_suffix(entry->d_name, ".edf")) {
            has_edf = 1;
        } else if (has_suffix(entry->d_name, ".pt2")) {
            has_pt2 = 1;
        }
        if (has_edf && has_pt2) {
            closedir(dir);
            return 1;
        }
    }

    closedir(dir);
    return 0;
}

static int parse_args(int argc, char **argv, Args *args) {
    int i = 1;
    init_args(args);

    while (i < argc) {
        const char *opt = argv[i];

        if (strcmp(opt, "-h") == 0 || strcmp(opt, "--help") == 0) {
            print_usage(argv[0]);
            return 1;
        } else if (strcmp(opt, "-model_type") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: -model_type requires a value.\n");
                return -1;
            }
            strncpy(args->model_type, argv[++i], sizeof(args->model_type) - 1);
            args->has_model_type = 1;
        } else if (strcmp(opt, "-model_name") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: -model_name requires a value.\n");
                return -1;
            }
            strncpy(args->model_name, argv[++i], sizeof(args->model_name) - 1);
            args->has_model_name = 1;
        } else if (strcmp(opt, "-batch_size") == 0) {
            if (i + 1 >= argc || parse_int_arg(argv[++i], &args->batch_size) != 0) {
                fprintf(stderr, "Error: invalid -batch_size value.\n");
                return -1;
            }
        } else if (strcmp(opt, "-img_size") == 0 || strcmp(opt, "--image_size") == 0) {
            int size = 0;
            if (i + 1 >= argc || parse_int_arg(argv[++i], &size) != 0 || size <= 0) {
                fprintf(stderr, "Error: invalid -img_size value.\n");
                return -1;
            }
            args->img_height = size;
            args->img_width = size;
            args->img_height_set = 1;
            args->img_width_set = 1;
        } else if (strcmp(opt, "-img_height") == 0 || strcmp(opt, "--image_height") == 0) {
            if (i + 1 >= argc || parse_int_arg(argv[++i], &args->img_height) != 0) {
                fprintf(stderr, "Error: invalid -img_height value.\n");
                return -1;
            }
            args->img_height_set = 1;
        } else if (strcmp(opt, "-img_width") == 0 || strcmp(opt, "--image_width") == 0) {
            if (i + 1 >= argc || parse_int_arg(argv[++i], &args->img_width) != 0) {
                fprintf(stderr, "Error: invalid -img_width value.\n");
                return -1;
            }
            args->img_width_set = 1;
        } else if (strcmp(opt, "-seq_len") == 0 || strcmp(opt, "--text_seq_len") == 0) {
            if (i + 1 >= argc || parse_int_arg(argv[++i], &args->seq_len) != 0) {
                fprintf(stderr, "Error: invalid -seq_len value.\n");
                return -1;
            }
            args->seq_len_set = 1;
        } else if (strcmp(opt, "-latent_height") == 0) {
            if (i + 1 >= argc || parse_int_arg(argv[++i], &args->latent_height) != 0) {
                fprintf(stderr, "Error: invalid -latent_height value.\n");
                return -1;
            }
            args->latent_height_set = 1;
        } else if (strcmp(opt, "-latent_width") == 0) {
            if (i + 1 >= argc || parse_int_arg(argv[++i], &args->latent_width) != 0) {
                fprintf(stderr, "Error: invalid -latent_width value.\n");
                return -1;
            }
            args->latent_width_set = 1;
        } else if (strcmp(opt, "-hidden_size") == 0) {
            if (i + 1 >= argc || parse_int_arg(argv[++i], &args->hidden_size) != 0) {
                fprintf(stderr, "Error: invalid -hidden_size value.\n");
                return -1;
            }
        } else if (strcmp(opt, "--num_inference_steps") == 0) {
            if (i + 1 >= argc || parse_int_arg(argv[++i], &args->num_inference_steps) != 0) {
                fprintf(stderr, "Error: invalid --num_inference_steps value.\n");
                return -1;
            }
        } else if (strcmp(opt, "--dtype") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --dtype requires a value.\n");
                return -1;
            }
            strncpy(args->dtype, argv[++i], sizeof(args->dtype) - 1);
            if (!is_valid_dtype(args->dtype)) {
                fprintf(stderr, "Error: invalid --dtype value: %s\n", args->dtype);
                return -1;
            }
        } else if (strcmp(opt, "--export_device") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --export_device requires a value.\n");
                return -1;
            }
            strncpy(args->export_device, argv[++i], sizeof(args->export_device) - 1);
            args->has_export_device = 1;
        } else if (strcmp(opt, "--skip_flops") == 0) {
            args->skip_flops = 1;
        } else if (strcmp(opt, "--sd_components") == 0) {
            args->sd_components = 1;
        } else {
            fprintf(stderr, "Error: unknown option: %s\n", opt);
            return -1;
        }
        i++;
    }

    if (!args->has_model_type || !args->has_model_name) {
        fprintf(stderr, "Error: -model_type and -model_name are required.\n");
        return -1;
    }
    if (strcmp(args->model_type, "voice") == 0) {
        strncpy(args->model_type, "text-to-audio", sizeof(args->model_type) - 1);
    }
    if (!is_valid_model_type(args->model_type)) {
        fprintf(stderr, "Error: invalid model_type: %s\n", args->model_type);
        return -1;
    }
    return 0;
}

static void apply_diffusion_defaults(Args *args) {
    if (strcmp(args->model_type, "diffusion") != 0) {
        return;
    }

    if (!args->seq_len_set && args->seq_len == 1024) {
        args->seq_len = 77;
    }
    if (args->seq_len > 77 && !is_split_artifact_path(args->model_name)) {
        printf("[warn] diffusion seq_len=%d requested. Many SD text encoders cap at 77; export may clamp to model limit.\n", args->seq_len);
    }

    if (!args->img_height_set) {
        args->img_height = 512;
    }
    if (!args->img_width_set) {
        args->img_width = 512;
    }
    if (!args->latent_height_set) {
        args->latent_height = args->img_height / 8;
    }
    if (!args->latent_width_set) {
        args->latent_width = args->img_width / 8;
    }
}

static char *shell_quote(const char *src) {
    size_t i;
    size_t needed = 2;
    char *out;
    char *p;

    for (i = 0; src[i] != '\0'; i++) {
        needed += (src[i] == '\'') ? 4 : 1;
    }

    out = (char *)malloc(needed + 1);
    if (!out) {
        return NULL;
    }

    p = out;
    *p++ = '\'';
    for (i = 0; src[i] != '\0'; i++) {
        if (src[i] == '\'') {
            memcpy(p, "'\\''", 4);
            p += 4;
        } else {
            *p++ = src[i];
        }
    }
    *p++ = '\'';
    *p = '\0';
    return out;
}

static void rstrip(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r' || isspace((unsigned char)s[n - 1]))) {
        s[n - 1] = '\0';
        n--;
    }
}

static int run_bridge(const Args *args, AnalysisResult *result) {
    const char *python_env = getenv("ONNXC_PYTHON_BIN");
    const char *python_bin = python_env ? python_env : "python3";
    const char *script_env = getenv("ONNXC_BRIDGE_PATH");
    const char *script = script_env ? script_env : "analysis_bridge.py";
    char *q_python_bin = shell_quote(python_bin);
    char *q_script = shell_quote(script);
    char *q_model_type = shell_quote(args->model_type);
    char *q_model_name = shell_quote(args->model_name);
    char *q_dtype = shell_quote(args->dtype);
    char *q_export_device = NULL;
    char command[8192];
    FILE *fp;
    char line[2048];
    int status;

    memset(result, 0, sizeof(*result));
    result->ok = 0;

    if (!q_python_bin || !q_script || !q_model_type || !q_model_name || !q_dtype) {
        snprintf(result->error, sizeof(result->error), "Failed to allocate memory for command arguments.");
        free(q_python_bin);
        free(q_script);
        free(q_model_type);
        free(q_model_name);
        free(q_dtype);
        return -1;
    }
    if (args->has_export_device) {
        q_export_device = shell_quote(args->export_device);
        if (!q_export_device) {
            snprintf(result->error, sizeof(result->error), "Failed to allocate memory for export_device.");
            free(q_python_bin);
            free(q_script);
            free(q_model_type);
            free(q_model_name);
            free(q_dtype);
            return -1;
        }
    }

    snprintf(
        command,
        sizeof(command),
        "%s %s --model_type %s --model_name %s --batch_size %d --seq_len %d --img_height %d --img_width %d --latent_height %d --latent_width %d --hidden_size %d --num_inference_steps %d --dtype %s%s%s%s%s",
        q_python_bin,
        q_script,
        q_model_type,
        q_model_name,
        args->batch_size,
        args->seq_len,
        args->img_height,
        args->img_width,
        args->latent_height,
        args->latent_width,
        args->hidden_size,
        args->num_inference_steps,
        q_dtype,
        args->has_export_device ? " --export_device " : "",
        args->has_export_device ? q_export_device : "",
        args->skip_flops ? " --skip_flops" : "",
        args->sd_components ? " --sd_components" : ""
    );

    free(q_python_bin);
    free(q_script);
    free(q_model_type);
    free(q_model_name);
    free(q_dtype);
    free(q_export_device);

    fp = popen(command, "r");
    if (!fp) {
        snprintf(result->error, sizeof(result->error), "Failed to run analysis bridge.");
        return -1;
    }

    while (fgets(line, sizeof(line), fp) != NULL) {
        char *eq;
        char *key;
        char *value;

        rstrip(line);
        if (line[0] == '\0') {
            continue;
        }

        eq = strchr(line, '=');
        if (!eq) {
            continue;
        }
        *eq = '\0';
        key = line;
        value = eq + 1;

        if (strcmp(key, "STATUS") == 0) {
            result->status_seen = 1;
            result->ok = (strcmp(value, "OK") == 0);
        } else if (strcmp(key, "MODE") == 0) {
            strncpy(result->mode, value, sizeof(result->mode) - 1);
        } else if (strcmp(key, "MESSAGE") == 0) {
            strncpy(result->error, value, sizeof(result->error) - 1);
        } else if (strcmp(key, "COMPILED_PROGRAM_COUNT") == 0) {
            result->compiled_program_count = atoi(value);
        } else if (strcmp(key, "SELECTED_PROGRAM_COUNT") == 0) {
            result->selected_program_count = atoi(value);
        } else if (strcmp(key, "EDF_COUNT") == 0) {
            result->edf_count = atoi(value);
        } else if (strcmp(key, "PT2_COUNT") == 0) {
            result->pt2_count = atoi(value);
        } else if (strcmp(key, "WEIGHT_MEMORY_MB") == 0) {
            result->weight_memory_mb = atof(value);
        } else if (strcmp(key, "INPUT_MEMORY_MB") == 0) {
            result->input_memory_mb = atof(value);
        } else if (strcmp(key, "OUTPUT_MEMORY_MB") == 0) {
            result->output_memory_mb = atof(value);
        } else if (strcmp(key, "TOTAL_MEMORY_MB") == 0) {
            result->total_memory_mb = atof(value);
        } else if (strcmp(key, "ACTIVATION_BUFFER_MB") == 0) {
            result->activation_buffer_mb = atof(value);
        } else if (strcmp(key, "ACTIVATION_MEMORY_MB") == 0) {
            result->activation_memory_mb = atof(value);
        } else if (strcmp(key, "WEIGHT_MEMORY_GB") == 0) {
            result->weight_memory_gb = atof(value);
        } else if (strcmp(key, "KV_CACHE_GB") == 0) {
            result->kv_cache_gb = atof(value);
        } else if (strcmp(key, "STATE_MEMORY_MB") == 0) {
            result->state_memory_mb = atof(value);
        } else if (strcmp(key, "TOTAL_MEMORY_GB") == 0) {
            result->total_memory_gb = atof(value);
        } else if (strcmp(key, "ESTIMATED_TOTAL_MEMORY_GB") == 0) {
            result->estimated_total_memory_gb = atof(value);
        } else if (strcmp(key, "RUNTIME_PEAK_MEMORY_GB") == 0) {
            result->runtime_peak_memory_gb = atof(value);
            result->has_runtime_peak_memory = 1;
        } else if (strcmp(key, "FLOPS_GFLOPS") == 0) {
            result->has_flops = 1;
            result->flops_gflops = atof(value);
        }
    }

    status = pclose(fp);
    if (!result->status_seen) {
        snprintf(result->error, sizeof(result->error), "No response from analysis bridge.");
        return -1;
    }
    if (!result->ok) {
        if (result->error[0] == '\0') {
            snprintf(result->error, sizeof(result->error), "Analysis bridge failed.");
        }
        return -1;
    }
    if (status == -1 || (WIFEXITED(status) && WEXITSTATUS(status) != 0)) {
        if (result->error[0] == '\0') {
            snprintf(result->error, sizeof(result->error), "Analysis bridge exited with non-zero status.");
        }
        return -1;
    }
    return 0;
}

static void print_model_header(const Args *args) {
    printf("Model: type=%s, name=%s", args->model_type, args->model_name);

    if (strcmp(args->model_type, "cv") == 0) {
        printf(", input=%dx%d, batch=%d", args->img_height, args->img_width, args->batch_size);
    } else if (strcmp(args->model_type, "diffusion") == 0) {
        printf(", image=%dx%d, latent=%dx%d, text_seq_len=%d, steps=%d, batch=%d",
               args->img_height,
               args->img_width,
               args->latent_height,
               args->latent_width,
               args->seq_len,
               args->num_inference_steps,
               args->batch_size);
        if (args->sd_components) {
            printf(", mode=sd_components");
        }
    } else if (strcmp(args->model_type, "rnn") == 0 || strcmp(args->model_type, "lstm") == 0) {
        printf(", seq_len=%d, hidden_size=%d, batch=%d", args->seq_len, args->hidden_size, args->batch_size);
    } else {
        printf(", seq_len=%d, batch=%d", args->seq_len, args->batch_size);
    }

    printf("\n");
}

static void format_memory_auto_from_mb(double memory_mb, char *out, size_t out_sz) {
    if (memory_mb >= 1000.0) {
        snprintf(out, out_sz, "%.2f GB", memory_mb / 1024.0);
    } else {
        snprintf(out, out_sz, "%.2f MB", memory_mb);
    }
}

static void format_flops_auto_from_gflops(double flops_gflops, char *out, size_t out_sz) {
    if (flops_gflops >= 1000.0) {
        double tflops = flops_gflops / 1000.0;
        if (tflops >= 1000.0) {
            snprintf(out, out_sz, "%.2f PFLOPs", tflops / 1000.0);
        } else {
            snprintf(out, out_sz, "%.2f TFLOPs", tflops);
        }
    } else {
        snprintf(out, out_sz, "%.2f GFLOPs", flops_gflops);
    }
}

static int print_and_recommend_sd_components(const Args *args, const AnalysisResult *result) {
    HwRequest req;
    HwRecommendation rec;
    char memory_text[64];
    char flops_text[64];

    format_memory_auto_from_mb(result->total_memory_mb, memory_text, sizeof(memory_text));
    if (!args->skip_flops && result->has_flops) {
        format_flops_auto_from_gflops(result->flops_gflops, flops_text, sizeof(flops_text));
        printf("Memory: %s, FLOPs: %s\n", memory_text, flops_text);
    } else {
        printf("Memory: %s\n", memory_text);
    }

    if (!args->skip_flops && result->has_flops && result->flops_gflops > 0.0) {
        memset(&req, 0, sizeof(req));
        req.model_type = "diffusion";
        req.total_flops = result->flops_gflops * 1e9;
        req.activation_mem_bytes = result->activation_memory_mb * 1024.0 * 1024.0;
        req.weight_mem_bytes = result->weight_memory_mb * 1024.0 * 1024.0;
        req.kv_cache_mem_bytes = 0.0;
        req.seq_len = args->seq_len;

        recommend_hardware_c(&req, &rec);

        printf("HW Recommendation (based on total SD components):\n");
        printf("  %s\n", rec.message);
    }
    return 0;
}

static int print_and_recommend_single(const Args *args, const AnalysisResult *result) {
    HwRequest req;
    HwRecommendation rec;
    double weight_bytes = 0.0;
    double activation_bytes = 0.0;
    double kv_cache_bytes = 0.0;
    double total_memory_mb = 0.0;
    char memory_text[64];
    char flops_text[64];
    int has_flops = !args->skip_flops && result->has_flops;
    int use_mb_total = (strcmp(args->model_type, "cv") == 0 || strcmp(args->model_type, "diffusion") == 0);

    if (use_mb_total) {
        total_memory_mb = result->total_memory_mb;
    } else if (strcmp(args->model_type, "llm") == 0 && result->has_runtime_peak_memory) {
        total_memory_mb = result->runtime_peak_memory_gb * 1024.0;
    } else {
        total_memory_mb = result->total_memory_gb * 1024.0;
    }
    format_memory_auto_from_mb(total_memory_mb, memory_text, sizeof(memory_text));

    if (has_flops) {
        format_flops_auto_from_gflops(result->flops_gflops, flops_text, sizeof(flops_text));
        printf("Memory: %s, FLOPs: %s\n", memory_text, flops_text);
    } else {
        printf("Memory: %s\n", memory_text);
        return 0;
    }
    if (result->mode[0] != '\0' && strstr(result->mode, "ARTIFACT") != NULL) {
        printf("Artifact: mode=%s", result->mode);
        if (result->compiled_program_count > 0) {
            printf(", compiled_programs=%d", result->compiled_program_count);
        }
        if (result->selected_program_count > 0) {
            printf(", selected_programs=%d", result->selected_program_count);
        }
        if (result->edf_count > 0 || result->pt2_count > 0) {
            printf(", edf=%d, pt2=%d", result->edf_count, result->pt2_count);
        }
        printf("\n");
    }

    if (strcmp(args->model_type, "cv") == 0) {
        weight_bytes = result->weight_memory_mb * 1024.0 * 1024.0;
        activation_bytes = (result->activation_buffer_mb > 0.0 ? result->activation_buffer_mb : result->output_memory_mb) * 1024.0 * 1024.0;
        kv_cache_bytes = 0.0;
    } else if (strcmp(args->model_type, "diffusion") == 0) {
        weight_bytes = result->weight_memory_mb * 1024.0 * 1024.0;
        activation_bytes = (result->activation_buffer_mb > 0.0 ? result->activation_buffer_mb : result->output_memory_mb) * 1024.0 * 1024.0;
        kv_cache_bytes = 0.0;
    } else if (strcmp(args->model_type, "rnn") == 0) {
        weight_bytes = result->weight_memory_gb * 1024.0 * 1024.0 * 1024.0;
        activation_bytes = result->output_memory_mb * 1024.0 * 1024.0;
        kv_cache_bytes = result->state_memory_mb * 1024.0 * 1024.0;
    } else if (strcmp(args->model_type, "text-to-audio") == 0) {
        weight_bytes = result->weight_memory_gb * 1024.0 * 1024.0 * 1024.0;
        activation_bytes = result->output_memory_mb * 1024.0 * 1024.0;
        kv_cache_bytes = 0.0;
    } else {
        weight_bytes = result->weight_memory_gb * 1024.0 * 1024.0 * 1024.0;
        activation_bytes = result->output_memory_mb * 1024.0 * 1024.0;
        kv_cache_bytes = result->kv_cache_gb * 1024.0 * 1024.0 * 1024.0;
    }

    memset(&req, 0, sizeof(req));
    req.model_type = args->model_type;
    req.total_flops = result->flops_gflops * 1e9;
    req.activation_mem_bytes = activation_bytes;
    req.weight_mem_bytes = weight_bytes;
    req.kv_cache_mem_bytes = kv_cache_bytes;
    req.seq_len = (strcmp(args->model_type, "llm") == 0 ||
                   strcmp(args->model_type, "diffusion") == 0 ||
                   strcmp(args->model_type, "rnn") == 0)
                      ? args->seq_len
                      : args->img_height;

    recommend_hardware_c(&req, &rec);
    // printf("HW Recommendation:\n");
    // printf("  %s\n", rec.message);

    return 0;
}

int main(int argc, char **argv) {
    Args args;
    AnalysisResult result;
    int parse_status = parse_args(argc, argv, &args);

    if (parse_status != 0) {
        return (parse_status > 0) ? 0 : 1;
    }

    apply_diffusion_defaults(&args);

    if (run_bridge(&args, &result) != 0) {
        fprintf(stderr, "Error: %s\n", result.error);
        return 1;
    }

    printf("edge ai profiler\n");
    print_model_header(&args);

    if (strcmp(args.model_type, "diffusion") == 0 && args.sd_components) {
        return print_and_recommend_sd_components(&args, &result);
    }
    return print_and_recommend_single(&args, &result);
}
