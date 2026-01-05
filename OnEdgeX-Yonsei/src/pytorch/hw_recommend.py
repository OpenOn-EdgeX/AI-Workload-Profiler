def get_virtual_resource_pool():
    """
    가상 리소스 풀 정의

    Returns:
        dict: 사용 가능한 가상 리소스 타입과 단위당 성능/전력 정보
    """
    return {
        "vCPU": {
            "description": "Virtual CPU Core",
            "performance": {
                "gflops_per_core": 5.0,  # GFLOPS per vCore
            },
            "power_w_per_core": 5.0,  # Watts per vCore
            "memory": {
                "default_ram_gb_per_core": 4.0,  # Default RAM per vCore
            }
        },
        "vGPU": {
            "description": "Virtual GPU",
            "variants": {
                "small": {
                    "memory_gb": 8,
                    "fp16_tflops": 50,
                    "power_w": 75,
                },
                "medium": {
                    "memory_gb": 16,
                    "fp16_tflops": 100,
                    "power_w": 150,
                },
                "large": {
                    "memory_gb": 24,
                    "fp16_tflops": 150,
                    "power_w": 200,
                },
                "xlarge": {
                    "memory_gb": 40,
                    "fp16_tflops": 312,
                    "power_w": 250,
                },
                "xxlarge": {
                    "memory_gb": 80,
                    "fp16_tflops": 1000,
                    "power_w": 700,
                },
            }
        },
        "vNPU": {
            "description": "Virtual NPU (Neural Processing Unit)",
            "variants": {
                "small": {
                    "memory_gb": 4,
                    "bf16_tflops": 100,
                    "power_w": 40,
                },
                "medium": {
                    "memory_gb": 8,
                    "bf16_tflops": 500,
                    "power_w": 60,
                },
                "large": {
                    "memory_gb": 16,
                    "bf16_tflops": 1000,
                    "power_w": 100,
                },
                "xlarge": {
                    "memory_gb": 32,
                    "bf16_tflops": 1836,
                    "power_w": 150,
                },
            }
        },
        "bandwidth": {
            "description": "Data transfer bandwidth",
            "ssd_to_cpu_gbps": 7.0,      # GB/s
            "cpu_to_gpu_gbps": 32.0,     # GB/s (PCIe Gen4)
            "cpu_to_npu_gbps": 32.0,     # GB/s
        }
    }


def calculate_required_vcpu(flops_gflops, gflops_per_core=5.0):
    """
    필요한 vCPU 코어 수 계산

    Args:
        flops_gflops: 필요한 GFLOPS
        gflops_per_core: vCore당 GFLOPS

    Returns:
        int: 필요한 vCore 수 (올림)
    """
    import math
    return math.ceil(flops_gflops / gflops_per_core)


def calculate_required_vram(weight_gb, activation_gb, kv_cache_gb, safety_margin=1.0):
    """
    필요한 vRAM 계산

    Args:
        weight_gb: Weight 메모리 (GB)
        activation_gb: Activation 메모리 (GB)
        kv_cache_gb: KV Cache 메모리 (GB)
        safety_margin: 안전 여유 (GB)

    Returns:
        float: 필요한 RAM (GB)
    """
    return weight_gb + activation_gb + kv_cache_gb + safety_margin


def select_minimal_accelerator(required_memory_gb, required_tflops, variants, tflops_key):
    """
    요구사항을 만족하는 최소 가속기(vGPU/vNPU) 선택 및 필요 개수 계산

    Args:
        required_memory_gb: 필요 메모리 (GB)
        required_tflops: 필요 TFLOPs
        variants: 가속기 변형 목록
        tflops_key: TFLOPs 키 ("fp16_tflops" or "bf16_tflops")

    Returns:
        tuple: (variant_name, variant_spec, count) or (None, None, 0)
    """
    import math

    suitable = []
    for name, spec in variants.items():
        # 메모리와 연산 성능 모두를 만족해야 함
        memory_count = math.ceil(required_memory_gb / spec["memory_gb"])
        compute_count = math.ceil(required_tflops / spec[tflops_key])

        # 둘 중 더 많이 필요한 개수
        required_count = max(memory_count, compute_count)

        # 총 전력 소비 계산
        total_power = spec["power_w"] * required_count

        suitable.append((name, spec, required_count, total_power))

    if not suitable:
        return None, None, 0

    # 전력 소비가 가장 적은 옵션 선택
    suitable.sort(key=lambda x: x[3])
    name, spec, count, _ = suitable[0]
    return name, spec, count


def calc_cpu_time(vcpu_cores, bw, weight_gb, flops_gflops):
    """vCPU 실행 시간 계산"""
    load_time = weight_gb / bw["ssd_to_cpu_gbps"] if bw["ssd_to_cpu_gbps"] > 0 else 999
    compute_power = vcpu_cores * 5  # GFLOPS (vCore당 5 GFLOPS)
    inference_time = flops_gflops / compute_power if compute_power > 0 else 999
    return load_time + inference_time, load_time, inference_time


def calc_gpu_time(vgpu_spec, vgpu_count, bw, weight_gb, activation_gb, flops_tflops):
    """vGPU 실행 시간 계산 (병렬 처리 고려)"""
    load_time = weight_gb / bw["ssd_to_cpu_gbps"] + weight_gb / bw["cpu_to_gpu_gbps"]
    transfer_time = activation_gb / bw["cpu_to_gpu_gbps"] if activation_gb > 0 else 0

    # 병렬 처리: 여러 GPU가 연산을 나눠서 처리
    total_compute_power = vgpu_spec["fp16_tflops"] * vgpu_count
    inference_time = flops_tflops / total_compute_power if total_compute_power > 0 else 999

    return load_time + transfer_time + inference_time, load_time, transfer_time, inference_time


def calc_npu_time(vnpu_spec, vnpu_count, bw, weight_gb, activation_gb, flops_tflops):
    """vNPU 실행 시간 계산 (병렬 처리 고려)"""
    load_time = weight_gb / bw["ssd_to_cpu_gbps"] + weight_gb / bw["cpu_to_npu_gbps"]
    transfer_time = activation_gb / bw["cpu_to_npu_gbps"] if activation_gb > 0 else 0

    # 병렬 처리: 여러 NPU가 연산을 나눠서 처리
    total_compute_power = vnpu_spec["bf16_tflops"] * vnpu_count
    inference_time = flops_tflops / total_compute_power if total_compute_power > 0 else 999

    return load_time + transfer_time + inference_time, load_time, transfer_time, inference_time


def recommend_hardware(model_params, total_flops, activation_mem, weight_mem, seq_len, kv_cache_mem, model_type="llm"):
    """
    가상 리소스 풀 기반 최적 하드웨어 추천 (성능 중심)

    Args:
        model_params: 모델 파라미터 수
        total_flops: 총 FLOPs
        activation_mem: Activation 메모리 (bytes)
        weight_mem: Weight 메모리 (bytes)
        seq_len: 시퀀스 길이 (LLM) 또는 이미지 크기 (CV)
        kv_cache_mem: KV Cache 메모리 (bytes)
        model_type: 모델 타입 ("llm" or "cv")

    Returns:
        tuple: (device_type, scores, messages, power_w, energy_j)
    """
    resource_pool = get_virtual_resource_pool()

    # 모델 요구사항 계산 (GB 단위로 변환)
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

    # ===== Option 1: vCPU 기반 =====
    required_vcores = calculate_required_vcpu(flops_gflops, vcpu_config["performance"]["gflops_per_core"])
    required_vram = calculate_required_vram(weight_gb, activation_gb, kv_cache_gb)

    # vCPU는 메모리가 충분하다고 가정 (default_ram_gb_per_core * vcores)
    available_ram = required_vcores * vcpu_config["memory"]["default_ram_gb_per_core"]
    if available_ram < required_vram:
        # RAM이 부족하면 vCore 수를 늘림
        import math
        required_vcores = math.ceil(required_vram / vcpu_config["memory"]["default_ram_gb_per_core"])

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

    # ===== Option 2: vGPU 기반 =====
    vgpu_name, vgpu_spec, vgpu_count = select_minimal_accelerator(
        total_mem_gb, flops_tflops, vgpu_variants, "fp16_tflops"
    )
    if vgpu_spec and vgpu_count > 0:
        total_time, load_time, trans_time, inf_time = calc_gpu_time(
            vgpu_spec, vgpu_count, bw, weight_gb, activation_gb, flops_tflops
        )
        power_w = vgpu_spec["power_w"] * vgpu_count
        energy_j = total_time * power_w

        options.append({
            "type": "vGPU",
            "count": vgpu_count,
            "variant": vgpu_name,
            "spec": f"{vgpu_count}x vGPU-{vgpu_name} ({vgpu_spec['memory_gb']}GB, {vgpu_spec['fp16_tflops']} TFLOPs each)",
            "total_time": total_time,
            "load_time": load_time,
            "inf_time": inf_time,
            "transfer_time": trans_time,
            "power_w": power_w,
            "energy_j": energy_j,
        })

    # ===== Option 3: vNPU 기반 =====
    vnpu_name, vnpu_spec, vnpu_count = select_minimal_accelerator(
        total_mem_gb, flops_tflops, vnpu_variants, "bf16_tflops"
    )
    if vnpu_spec and vnpu_count > 0:
        total_time, load_time, trans_time, inf_time = calc_npu_time(
            vnpu_spec, vnpu_count, bw, weight_gb, activation_gb, flops_tflops
        )
        power_w = vnpu_spec["power_w"] * vnpu_count
        energy_j = total_time * power_w

        options.append({
            "type": "vNPU",
            "count": vnpu_count,
            "variant": vnpu_name,
            "spec": f"{vnpu_count}x vNPU-{vnpu_name} ({vnpu_spec['memory_gb']}GB, {vnpu_spec['bf16_tflops']} TFLOPs each)",
            "total_time": total_time,
            "load_time": load_time,
            "inf_time": inf_time,
            "transfer_time": trans_time,
            "power_w": power_w,
            "energy_j": energy_j,
        })

    # ===== 옵션이 없으면 에러 반환 =====
    if not options:
        msg = [f"❌ No suitable virtual resources. Requires {total_mem_gb:.2f}GB, {flops_tflops:.3f} TFLOPs"]
        return "vCPU", {"vCPU": 0, "vGPU": 0, "vNPU": 0}, msg, 0, 0

    # ===== 종합 점수 계산 (시간 + 전력 기준) =====
    times_list = [opt["total_time"] for opt in options]
    powers_list = [opt["power_w"] for opt in options]

    min_time = min(times_list)
    max_time = max(times_list)
    min_power = min(powers_list)
    max_power = max(powers_list)

    time_range = max_time - min_time if max_time > min_time else 1.0
    power_range = max_power - min_power if max_power > min_power else 1.0

    # 각 옵션의 종합 점수 계산 (시간과 전력이 낮을수록 높은 점수)
    scored_options = []
    for opt in options:
        time_norm = 1.0 - ((opt["total_time"] - min_time) / time_range) if time_range > 0 else 0.5
        power_norm = 1.0 - ((opt["power_w"] - min_power) / power_range) if power_range > 0 else 0.5

        # 종합 점수 (시간 60%, 전력 40% 가중치)
        total_score = 0.6 * time_norm + 0.4 * power_norm

        opt["time_norm"] = time_norm
        opt["power_norm"] = power_norm
        opt["total_score"] = total_score
        scored_options.append(opt)

    # 종합 점수가 가장 높은 옵션 선택
    scored_options.sort(key=lambda x: x["total_score"], reverse=True)
    best = scored_options[0]

    # ===== 결과 메시지 생성 =====
    msg = []
    msg.append(f"📊 Model Requirements:")
    msg.append(f"   - Total Memory: {total_mem_gb:.2f}GB (Weight: {weight_gb:.2f}GB, Activation: {activation_gb:.2f}GB, KV Cache: {kv_cache_gb:.2f}GB)")
    msg.append(f"   - Computation: {flops_tflops:.3f} TFLOPs ({flops_gflops:.2f} GFLOPs)")

    msg.append(f"\n⚡ Recommended Configuration:")
    msg.append(f"   Type: {best['type']}")

    # 리소스 개수 정보 출력
    if best['type'] == 'vCPU':
        msg.append(f"   Resources: {best['count']} vCPU cores")
        msg.append(f"   Total RAM: {best['count'] * vcpu_config['memory']['default_ram_gb_per_core']:.0f}GB")
    else:
        msg.append(f"   Resources: {best['count']}x {best['type']}-{best['variant']}")
        if best['type'] == 'vGPU':
            variant_spec = vgpu_variants[best['variant']]
            msg.append(f"   Per Unit: {variant_spec['memory_gb']}GB memory, {variant_spec['fp16_tflops']} TFLOPs")
            msg.append(f"   Total: {variant_spec['memory_gb'] * best['count']}GB memory, {variant_spec['fp16_tflops'] * best['count']} TFLOPs")
        else:  # vNPU
            variant_spec = vnpu_variants[best['variant']]
            msg.append(f"   Per Unit: {variant_spec['memory_gb']}GB memory, {variant_spec['bf16_tflops']} TFLOPs")
            msg.append(f"   Total: {variant_spec['memory_gb'] * best['count']}GB memory, {variant_spec['bf16_tflops'] * best['count']} TFLOPs")

    msg.append(f"   Execution Time: {best['total_time']:.4f}s")
    msg.append(f"     - Load: {best['load_time']:.4f}s")
    if best['transfer_time'] > 0:
        msg.append(f"     - Transfer: {best['transfer_time']:.4f}s")
    msg.append(f"     - Inference: {best['inf_time']:.4f}s")
    msg.append(f"   Power: {best['power_w']:.1f}W")
    msg.append(f"   Energy: {best['energy_j']:.4f}J ({best['energy_j']/3600:.6f}Wh)")

    msg.append(f"\n📈 Performance Comparison (sorted by score):")
    for i, opt in enumerate(scored_options, 1):
        resource_str = f"{opt['count']}x {opt['variant']}" if opt['variant'] else f"{opt['count']} cores"
        msg.append(f"   {i}. {opt['type']:5s} ({resource_str:12s}) | {opt['total_time']:7.4f}s | {opt['power_w']:7.1f}W | {opt['energy_j']:10.4f}J | Score: {opt['total_score']:.3f}")

    msg.append(f"\n💡 Details:")
    msg.append(f"   - Time normalization: lower is better (best=1.0, worst=0.0)")
    msg.append(f"   - Power normalization: lower is better (best=1.0, worst=0.0)")
    msg.append(f"   - Overall score: 60% time + 40% power")

    # 점수 딕셔너리 생성 (기존 인터페이스 호환성)
    scores = {"vCPU": 0, "vGPU": 0, "vNPU": 0}
    scores[best["type"]] = 100

    return best["type"], scores, msg, best["power_w"], best["energy_j"]

