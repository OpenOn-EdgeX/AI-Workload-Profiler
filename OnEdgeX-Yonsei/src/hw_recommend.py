def get_hw_info():
    """하드웨어 스펙 정보 반환"""
    return {
        "server_1": {
            "name": "High-Performance GPU Server",
            "cpu": {"name": "AMD EPYC 9654 (96-core)", "cores": 96, "memory_gb": 512, "power_w": 360},
            "gpu": {"name": "NVIDIA H100 (80GB)", "memory_gb": 80, "fp16_tflops": 1000, "power_w": 700},
            "npu": {"name": "None", "memory_gb": 0, "power_w": 0},
            "bw": {"ssd_to_cpu": 7.0, "cpu_to_gpu": 64.0, "cpu_to_npu": 0.0}
        },
        "server_2": {
            "name": "Balanced Edge Server",
            "cpu": {"name": "Intel Xeon Gold 6430 (32-core)", "cores": 32, "memory_gb": 256, "power_w": 270},
            "gpu": {"name": "NVIDIA RTX 6000 Ada (48GB)", "memory_gb": 48, "fp16_tflops": 330, "power_w": 300},
            "npu": {"name": "TPUv6", "memory_gb": 7, "bf16_tflops": 1000, "power_w": 80},
            "bw": {"ssd_to_cpu": 5.0, "cpu_to_gpu": 32.0, "cpu_to_npu": 32.0}
        },
        "server_3": {
            "name": "Efficient NPU-Optimized Server",
            "cpu": {"name": "AMD EPYC 7713 (64-core)", "cores": 64, "memory_gb": 512, "power_w": 225},
            "gpu": {"name": "NVIDIA A100 (40GB)", "memory_gb": 40, "fp16_tflops": 312, "power_w": 250},
            "npu": {"name": "Habana Gaudi2", "memory_gb": 10, "bf16_tflops": 1836, "power_w": 100},
            "bw": {"ssd_to_cpu": 6.5, "cpu_to_gpu": 32.0, "cpu_to_npu": 64.0}
        }
    }


def calc_cpu_time(cpu, bw, weight_gb, flops_gflops):
    """CPU 실행 시간 계산"""
    load_time = weight_gb / bw["ssd_to_cpu"] if bw["ssd_to_cpu"] > 0 else 999
    compute_power = cpu["cores"] * 5  # GFLOPS
    inference_time = flops_gflops / compute_power if compute_power > 0 else 999
    return load_time + inference_time, load_time, inference_time


def calc_gpu_time(gpu, bw, weight_gb, activation_gb, flops_tflops):
    """GPU 실행 시간 계산"""
    load_time = weight_gb / bw["ssd_to_cpu"] + weight_gb / bw["cpu_to_gpu"]
    transfer_time = activation_gb / bw["cpu_to_gpu"] if activation_gb > 0 else 0
    inference_time = flops_tflops / gpu["fp16_tflops"] if gpu["fp16_tflops"] > 0 else 999
    return load_time + transfer_time + inference_time, load_time, transfer_time, inference_time


def calc_npu_time(npu, bw, weight_gb, activation_gb, flops_tflops):
    """NPU 실행 시간 계산"""
    load_time = weight_gb / bw["ssd_to_cpu"] + weight_gb / bw["cpu_to_npu"]
    transfer_time = activation_gb / bw["cpu_to_npu"] if activation_gb > 0 else 0
    inference_time = flops_tflops / npu["bf16_tflops"] if npu["bf16_tflops"] > 0 else 999
    return load_time + transfer_time + inference_time, load_time, transfer_time, inference_time


def recommend_hardware(model_params, total_flops, activation_mem, weight_mem, seq_len, kv_cache_mem, model_type="llm"):
    """가장 빠른 하드웨어 추천"""
    hw_info = get_hw_info()
    
    # 모델 요구사항 계산
    mem_gb = (weight_mem + activation_mem + kv_cache_mem) / (1024**3)
    flops_tflops = total_flops / 1e12
    flops_gflops = total_flops / 1e9
    weight_gb = weight_mem / (1024**3)
    activation_gb = activation_mem / (1024**3)
    
    options = []
    
    # 각 서버/디바이스 조합 평가
    for srv_id, srv in hw_info.items():
        # CPU
        if mem_gb <= srv["cpu"]["memory_gb"]:
            total, load, inf = calc_cpu_time(srv["cpu"], srv["bw"], weight_gb, flops_gflops)
            power_w = srv["cpu"]["power_w"]
            energy_j = total * power_w  # 에너지 (J = W * s)
            options.append((srv_id, srv["name"], "CPU", srv["cpu"]["name"], total, {"load": load, "inf": inf, "power_w": power_w, "energy_j": energy_j}))
        
        # GPU
        gpu = srv["gpu"]
        if gpu["memory_gb"] > 0 and mem_gb <= gpu["memory_gb"]:
            total, load, trans, inf = calc_gpu_time(gpu, srv["bw"], weight_gb, activation_gb, flops_tflops)
            power_w = gpu["power_w"]
            energy_j = total * power_w  # 에너지 (J = W * s)
            options.append((srv_id, srv["name"], "GPU", gpu["name"], total, {"load": load, "trans": trans, "inf": inf, "power_w": power_w, "energy_j": energy_j}))
        
        # NPU
        npu = srv["npu"]
        if npu["memory_gb"] > 0 and mem_gb <= npu["memory_gb"]:
            total, load, trans, inf = calc_npu_time(npu, srv["bw"], weight_gb, activation_gb, flops_tflops)
            power_w = npu["power_w"]
            energy_j = total * power_w  # 에너지 (J = W * s)
            options.append((srv_id, srv["name"], "NPU", npu["name"], total, {"load": load, "trans": trans, "inf": inf, "power_w": power_w, "energy_j": energy_j}))
    
    # 실행 가능한 옵션이 없으면 반환 (메모리 필터링 완료)
    if not options:
        msg = [f"No suitable hardware. Requires {mem_gb:.2f}GB, {flops_tflops:.3f} TFLOPs"]
        return "CPU", {"CPU": 0, "NPU": 0, "GPU": 0}, msg, 0, 0
    
    # 실행 시간과 전력을 normalize하여 종합 점수 계산
    times_list = [opt[4] for opt in options]
    powers_list = [opt[5]["power_w"] for opt in options]
    
    min_time = min(times_list)
    max_time = max(times_list)
    min_power = min(powers_list)
    max_power = max(powers_list)
    
    # 시간 범위가 0이거나 전력 범위가 0인 경우 처리
    time_range = max_time - min_time if max_time > min_time else 1.0
    power_range = max_power - min_power if max_power > min_power else 1.0
    
    # 각 옵션의 종합 점수 계산 (낮을수록 좋으므로 역수로 normalize)
    scored_options = []
    for opt in options:
        srv_id, srv_name, dev_type, dev_name, total_time, times = opt
        power_w = times["power_w"]
        
        # Normalize: 0~1 사이 값으로 변환 (낮을수록 좋으므로 1에 가까울수록 좋음)
        time_norm = 1.0 - ((total_time - min_time) / time_range) if time_range > 0 else 0.5
        power_norm = 1.0 - ((power_w - min_power) / power_range) if power_range > 0 else 0.5
        
        # 종합 점수 (시간과 전력 동일 가중치)
        total_score = time_norm + power_norm
        
        scored_options.append((total_score, srv_id, srv_name, dev_type, dev_name, total_time, times))
    
    # 종합 점수가 가장 높은 옵션 선택 (점수가 높을수록 좋음)
    scored_options.sort(key=lambda x: x[0], reverse=True)
    _, srv_id, srv_name, dev_type, dev_name, total_time, times = scored_options[0]
    
    # 결과 생성
    msg = []
    msg.append(f"Requirements: {mem_gb:.2f}GB, {flops_tflops:.3f} TFLOPs")
    msg.append(f"\n⚡ Best: {total_time:.3f}s")
    msg.append(f"   Server: {srv_name} ({srv_id})")
    msg.append(f"   Device: {dev_type} ({dev_name})")
    msg.append(f"   - Load: {times['load']:.3f}s, Inference: {times['inf']:.3f}s")
    if "trans" in times:
        msg[-1] = f"   - Load: {times['load']:.3f}s, Transfer: {times['trans']:.3f}s, Inference: {times['inf']:.3f}s"
    msg.append(f"   - Power: {times['power_w']:.0f}W, Energy: {times['energy_j']:.6f}J ({times['energy_j']/3600:.6f}Wh)")
    
    msg.append(f"\n📊 All options (sorted by score):")
    for i, (score, sid, sn, dt, dn, t, ts) in enumerate(scored_options[:5], 1):
        msg.append(f"   {i}. {dt} on {sn}: {t:.3f}s ({ts['power_w']:.0f}W, {ts['energy_j']:.6f}J) [score: {score:.3f}]")
    
    scores = {"CPU": 0, "NPU": 0, "GPU": 0}
    scores[dev_type] = 100
    
    power_w = times['power_w']
    energy_j = times.get('energy_j', total_time * power_w)
    
    return dev_type, scores, msg, power_w, energy_j

