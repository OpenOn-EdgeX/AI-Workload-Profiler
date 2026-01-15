import json
from pathlib import Path


RESOURCE_POOL_PATH = Path(__file__).with_name("virtual_resource_pool.json")


def get_virtual_resource_pool(config_path=None):
    """
    Get virtual resource pool definition

    Args:
        config_path: Custom resource pool JSON file path

    Returns:
        dict: Available virtual resource types with performance/power info per unit
    """
    path = Path(config_path) if config_path else RESOURCE_POOL_PATH
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def calculate_required_vcpu(flops_gflops, gflops_per_core=5.0):
    """
    Calculate required number of vCPU cores

    Args:
        flops_gflops: Required GFLOPS
        gflops_per_core: GFLOPS per vCore

    Returns:
        int: Required number of vCores (rounded up)
    """
    import math
    return math.ceil(flops_gflops / gflops_per_core)


def calculate_required_vram(weight_gb, activation_gb, kv_cache_gb, safety_margin=1.0):
    """
    Calculate required vRAM

    Args:
        weight_gb: Weight memory (GB)
        activation_gb: Activation memory (GB)
        kv_cache_gb: KV Cache memory (GB)
        safety_margin: Safety margin (GB)

    Returns:
        float: Required RAM (GB)
    """
    return weight_gb + activation_gb + kv_cache_gb + safety_margin


def select_minimal_accelerator(required_memory_gb, required_tflops, variants, tflops_key):
    """
    Select minimal accelerator (vGPU/vNPU) that meets requirements and calculate required count

    Args:
        required_memory_gb: Required memory (GB)
        required_tflops: Required TFLOPs
        variants: Accelerator variant list
        tflops_key: TFLOPs key ("fp16_tflops" or "bf16_tflops")

    Returns:
        tuple: (variant_name, variant_spec, count) or (None, None, 0)
    """
    import math

    suitable = []
    for name, spec in variants.items():
        max_units = spec.get("num_cores", 1)
        
        memory_count = math.ceil(required_memory_gb / spec["memory_gb"])
        compute_count = math.ceil(required_tflops / spec[tflops_key]) if spec[tflops_key] > 0 else 999

        required_count = max(memory_count, compute_count)
        
        if required_count > max_units:
            continue

        total_power = spec["power_w"] * required_count

        suitable.append((name, spec, required_count, total_power))

    if not suitable:
        return None, None, 0

    suitable.sort(key=lambda x: x[3])
    name, spec, count, _ = suitable[0]
    return name, spec, count


def calc_cpu_time(vcpu_cores, bw, weight_gb, flops_gflops):
    """Calculate vCPU execution time"""
    load_time = weight_gb / bw["ssd_to_cpu_gbps"] if bw["ssd_to_cpu_gbps"] > 0 else 999
    compute_power = vcpu_cores * 5
    inference_time = flops_gflops / compute_power if compute_power > 0 else 999
    return load_time + inference_time, load_time, inference_time


def calc_gpu_time(vgpu_spec, vgpu_count, bw, weight_gb, activation_gb, flops_tflops):
    """Calculate vGPU execution time (parallel processing considered)"""
    load_time = weight_gb / bw["ssd_to_cpu_gbps"] + weight_gb / bw["cpu_to_gpu_gbps"]
    transfer_time = activation_gb / bw["cpu_to_gpu_gbps"] if activation_gb > 0 else 0

    total_compute_power = vgpu_spec["fp16_tflops"] * vgpu_count
    inference_time = flops_tflops / total_compute_power if total_compute_power > 0 else 999

    return load_time + transfer_time + inference_time, load_time, transfer_time, inference_time


def calc_npu_time(vnpu_spec, vnpu_count, bw, weight_gb, activation_gb, flops_tflops):
    """Calculate vNPU execution time (parallel processing considered)"""
    load_time = weight_gb / bw["ssd_to_cpu_gbps"] + weight_gb / bw["cpu_to_npu_gbps"]
    transfer_time = activation_gb / bw["cpu_to_npu_gbps"] if activation_gb > 0 else 0

    total_compute_power = vnpu_spec["bf16_tflops"] * vnpu_count
    inference_time = flops_tflops / total_compute_power if total_compute_power > 0 else 999

    return load_time + transfer_time + inference_time, load_time, transfer_time, inference_time


def recommend_hardware(model_params, total_flops, activation_mem, weight_mem, seq_len, kv_cache_mem, model_type="llm", verbose=False):
    """
    Recommend optimal hardware based on virtual resource pool (performance-focused)

    Args:
        model_params: Number of model parameters
        total_flops: Total FLOPs
        activation_mem: Activation memory (bytes)
        weight_mem: Weight memory (bytes)
        seq_len: Sequence length (LLM) or image size (CV)
        kv_cache_mem: KV Cache memory (bytes)
        model_type: Model type ("llm" or "cv")
        verbose: Enable verbose output (default: False)

    Returns:
        tuple: (device_type, scores, messages, power_w, energy_j)
    """
    resource_pool = get_virtual_resource_pool()

    weight_gb = weight_mem / (1024**3)
    activation_gb = activation_mem / (1024**3)
    kv_cache_gb = kv_cache_mem / (1024**3)
    total_mem_gb = weight_gb + activation_gb + kv_cache_gb

    flops_tflops = total_flops / 1e12
    flops_gflops = total_flops / 1e9

    bw = resource_pool["bandwidth"]
    vcpu_config = resource_pool["vCPU"]
    vgpu_variants = resource_pool["vGPU"]["variants"]
    vnpu_variants = resource_pool["vNPU"]["variants"]

    options = []

    required_vcores = calculate_required_vcpu(flops_gflops, vcpu_config["performance"]["gflops_per_core"])
    required_vram = calculate_required_vram(weight_gb, activation_gb, kv_cache_gb)

    max_vcpu_cores = vcpu_config.get("num_cores", required_vcores)
    vcpu_exceeds = required_vcores > max_vcpu_cores
    if vcpu_exceeds:
        required_vcores = max_vcpu_cores

    available_ram = required_vcores * vcpu_config["memory"]["default_ram_gb_per_core"]
    vcpu_insufficient_ram = available_ram < required_vram

    if not vcpu_insufficient_ram:
        total_time, load_time, inf_time = calc_cpu_time(required_vcores, bw, weight_gb, flops_gflops)
        power_w = required_vcores * vcpu_config["power_w_per_core"]
        energy_j = total_time * power_w

        options.append({
            "type": "vCPU",
            "count": required_vcores,
            "variant": None,
            "spec": f"{required_vcores} vCores, {required_vcores * vcpu_config['memory']['default_ram_gb_per_core']:.0f}GB vRAM",
            "total_time": total_time,
            "load_time": load_time,
            "inf_time": inf_time,
            "transfer_time": 0,
            "power_w": power_w,
            "energy_j": energy_j,
        })

    vgpu_name, vgpu_spec, vgpu_count = select_minimal_accelerator(
        total_mem_gb, flops_tflops, vgpu_variants, "fp16_tflops"
    )
    if vgpu_spec and vgpu_count > 0:
        total_time, load_time, trans_time, inf_time = calc_gpu_time(
            vgpu_spec, vgpu_count, bw, weight_gb, activation_gb, flops_tflops
        )
        power_w = vgpu_spec["power_w"] * vgpu_count
        energy_j = total_time * power_w

        max_units = vgpu_spec.get("num_cores", 1)
        options.append({
            "type": "vGPU",
            "count": vgpu_count,
            "variant": vgpu_name,
            "spec": f"{vgpu_count}x vGPU-{vgpu_name} ({vgpu_spec['memory_gb']}GB, {vgpu_spec['fp16_tflops']} TFLOPs each, max {max_units} units)",
            "total_time": total_time,
            "load_time": load_time,
            "inf_time": inf_time,
            "transfer_time": trans_time,
            "power_w": power_w,
            "energy_j": energy_j,
        })

    vnpu_name, vnpu_spec, vnpu_count = select_minimal_accelerator(
        total_mem_gb, flops_tflops, vnpu_variants, "bf16_tflops"
    )
    if vnpu_spec and vnpu_count > 0:
        total_time, load_time, trans_time, inf_time = calc_npu_time(
            vnpu_spec, vnpu_count, bw, weight_gb, activation_gb, flops_tflops
        )
        power_w = vnpu_spec["power_w"] * vnpu_count
        energy_j = total_time * power_w

        max_units = vnpu_spec.get("num_cores", 1)
        options.append({
            "type": "vNPU",
            "count": vnpu_count,
            "variant": vnpu_name,
            "spec": f"{vnpu_count}x vNPU-{vnpu_name} ({vnpu_spec['memory_gb']}GB, {vnpu_spec['bf16_tflops']} TFLOPs each, max {max_units} units)",
            "total_time": total_time,
            "load_time": load_time,
            "inf_time": inf_time,
            "transfer_time": trans_time,
            "power_w": power_w,
            "energy_j": energy_j,
        })

    if not options:
        msg = [f"❌ No suitable virtual resources. Requires {total_mem_gb:.2f}GB, {flops_tflops:.3f} TFLOPs"]
        return "vCPU", {"vCPU": 0, "vGPU": 0, "vNPU": 0}, msg, 0, 0

    times_list = [opt["total_time"] for opt in options]
    energies_list = [opt["energy_j"] for opt in options]

    min_time = min(times_list)
    max_time = max(times_list)
    min_energies = min(energies_list)
    max_energies = max(energies_list)

    time_range = max_time - min_time if max_time > min_time else 1.0
    # power_range = max_power - min_power if max_power > min_power else 1.0
    energies_range = max_energies - min_energies if max_energies > min_energies else 1.0

    scored_options = []
    for opt in options:
        time_norm = 1.0 - ((opt["total_time"] - min_time) / time_range) if time_range > 0 else 0.5
        energy_norm = 1.0 - ((opt["energy_j"] - min_energies) / energies_range) if energies_range > 0 else 0.5

        total_score = 0.6 * time_norm + 0.4 * energy_norm

        opt["time_norm"] = time_norm
        opt["energy_norm"] = energy_norm
        opt["total_score"] = total_score
        scored_options.append(opt)

    scored_options.sort(key=lambda x: x["total_score"], reverse=True)
    best = scored_options[0]

    msg = []

    if verbose:
        if vcpu_exceeds:
            msg.append(f"⚠️ vCPU requirement exceeds available cores; capped to {max_vcpu_cores} cores for scoring.")
        if vcpu_insufficient_ram:
            msg.append(f"⚠️ vCPU RAM不足: requires {required_vram:.2f}GB, but only {available_ram:.2f}GB available; vCPU option excluded.")
        msg.append(f"📊 Model Requirements:")
        msg.append(f"   - Total Memory: {total_mem_gb:.2f}GB (Weight: {weight_gb:.2f}GB, Activation: {activation_gb:.2f}GB, KV Cache: {kv_cache_gb:.2f}GB)")
        msg.append(f"   - Computation: {flops_tflops:.3f} TFLOPs ({flops_gflops:.2f} GFLOPs)")

        msg.append(f"\n💻 Available Resource Options:")
        msg.append(f"{'='*100}")

        for i, opt in enumerate(scored_options, 1):
            is_best = (opt == best)
            prefix = "⭐" if is_best else f"{i}."

            msg.append(f"\n{prefix} {opt['type']} Configuration:")

            if opt['type'] == 'vCPU':
                msg.append(f"   └─ Resources: {opt['count']} vCPU cores")
                msg.append(f"   └─ Total RAM: {opt['count'] * vcpu_config['memory']['default_ram_gb_per_core']:.0f}GB ({vcpu_config['memory']['default_ram_gb_per_core']}GB per core)")
                msg.append(f"   └─ Compute Power: {opt['count'] * vcpu_config['performance']['gflops_per_core']:.1f} GFLOPs ({vcpu_config['performance']['gflops_per_core']} GFLOPs per core)")
            elif opt['type'] == 'vGPU':
                variant_spec = vgpu_variants[opt['variant']]
                max_units = variant_spec.get("num_cores", 1)
                total_compute = variant_spec['fp16_tflops'] * opt['count']
                msg.append(f"   └─ Resources: {opt['count']}x vGPU-{opt['variant']} (max {max_units} units)")
                msg.append(f"   └─ Per Unit: {variant_spec['memory_gb']}GB memory, {variant_spec['fp16_tflops']:.2f} TFLOPs (FP16)")
                msg.append(f"   └─ Total Capacity: {variant_spec['memory_gb'] * opt['count']:.0f}GB memory, {total_compute:.2f} TFLOPs")
            else:  # vNPU
                variant_spec = vnpu_variants[opt['variant']]
                max_units = variant_spec.get("num_cores", 1)
                total_compute = variant_spec['bf16_tflops'] * opt['count']
                msg.append(f"   └─ Resources: {opt['count']}x vNPU-{opt['variant']} (max {max_units} units)")
                msg.append(f"   └─ Per Unit: {variant_spec['memory_gb']}GB memory, {variant_spec['bf16_tflops']:.2f} TFLOPs (BF16)")
                msg.append(f"   └─ Total Capacity: {variant_spec['memory_gb'] * opt['count']:.0f}GB memory, {total_compute:.2f} TFLOPs")

            msg.append(f"   └─ Performance:")
            msg.append(f"      • Total Time: {opt['total_time']:.4f}s (Load: {opt['load_time']:.4f}s" +
                       (f", Transfer: {opt['transfer_time']:.4f}s" if opt['transfer_time'] > 0 else "") +
                       f", Inference: {opt['inf_time']:.4f}s)")
            msg.append(f"      • Power: {opt['power_w']:.1f}W")
            msg.append(f"      • Energy: {opt['energy_j']:.4f}J ({opt['energy_j']/3600:.6f}Wh)")
            msg.append(f"      • Overall Score: {opt['total_score']:.3f} (Time: {opt['time_norm']:.3f}, Power: {opt['energy_norm']:.3f})")

            if is_best:
                msg.append(f"   └─ ✅ RECOMMENDED (Best overall score)")

        msg.append(f"\n{'='*100}")
        msg.append(f"\n📊 Quick Comparison Table:")
        msg.append(f"{'Type':<8} | {'Resources':<25} | {'Time (s)':<10} | {'Power (W)':<10} | {'Energy (J)':<12} | {'Score':<7}")
        msg.append(f"{'-'*100}")
        for opt in scored_options:
            if opt['type'] == 'vCPU':
                resource_str = f"{opt['count']} cores"
            else:
                resource_str = f"{opt['count']}x {opt['variant']}"

            marker = "⭐" if opt == best else "  "
            msg.append(f"{marker}{opt['type']:<6} | {resource_str:<25} | {opt['total_time']:<10.4f} | {opt['power_w']:<10.1f} | {opt['energy_j']:<12.4f} | {opt['total_score']:<7.3f}")

        msg.append(f"\n💡 Scoring Details:")
        msg.append(f"   - Overall Score = 60% × Time Score + 40% × Power Score")
        msg.append(f"   - Lower time and power consumption result in higher scores")
        msg.append(f"   - Time Score: normalized from 0.0 (worst) to 1.0 (best)")
        msg.append(f"   - Power Score: normalized from 0.0 (worst) to 1.0 (best)")
    else:
        if best['type'] == 'vCPU':
            resource_str = f"{best['count']} vCPU cores"
        else:
            resource_str = f"{best['count']}x {best['type']}-{best['variant']}"

        msg.append(f"HW Mapping: {resource_str}")

    scores = {"vCPU": 0, "vGPU": 0, "vNPU": 0}
    scores[best["type"]] = 100

    return best["type"], scores, msg, best["power_w"], best["energy_j"]
