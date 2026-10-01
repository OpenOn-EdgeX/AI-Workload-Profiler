"""파드 안에서 요청 1건을 처리한다: 모델 로드 → 추론 1회 → 결과 한 줄 출력 → 종료.

파드 1개 = 요청 1건 = MIG 슬라이스 1개 (HAMi dynamic MIG 가 파드 생성 시 슬라이스를
만들고 파드가 지워지면 회수한다). 디스패처(scenario.py)가 마지막 줄의
"RESULT {json}" 을 kubectl logs 로 읽어 간다.

요청 1건의 작업량:
  cv        배치 32장(224x224) 분류 1회
  llm       프롬프트 1개, 128 토큰 생성 (greedy, 길이 고정)
  diffusion 1024x1024 이미지 1장, 20 step
  audio     256 토큰(~5초) 오디오 생성
"""
import json
import os
import sys
import time

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS  # noqa: E402

import torch  # noqa: E402

PROMPT = "Explain how GPU partitioning helps an edge AI server run many models at once."


def run(name, args):
    kind, src, _ = MODELS[name]
    dev = "cuda"
    t_load = time.time()
    info = {}

    if kind == "cv":
        from torchvision.models import get_model, get_model_weights
        m = get_model(src, weights=get_model_weights(src).DEFAULT).eval().half().to(dev)
        x = torch.randn(args["cv_batch"], 3, 224, 224, device=dev, dtype=torch.half)
        torch.cuda.synchronize()
        t_inf = time.time()
        with torch.no_grad():
            y = m(x)
        torch.cuda.synchronize()
        info["out"] = list(y.shape)

    elif kind == "llm":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
        m = AutoModelForCausalLM.from_pretrained(
            src, dtype=torch.bfloat16, trust_remote_code=True).to(dev).eval()
        ids = tok(PROMPT, return_tensors="pt").to(dev)
        n = args["llm_tokens"]
        torch.cuda.synchronize()
        t_inf = time.time()
        with torch.no_grad():
            out = m.generate(**ids, max_new_tokens=n, min_new_tokens=n, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        torch.cuda.synchronize()
        info["prompt_tokens"] = int(ids["input_ids"].shape[1])
        info["new_tokens"] = int(out.shape[1] - ids["input_ids"].shape[1])

    elif kind == "diffusion":
        from diffusers import StableDiffusionXLPipeline
        from huggingface_hub import snapshot_download
        # fp16 변형만 받아 둬서 repo id 로는 오프라인 해석이 안 된다(IncompleteSnapshotError)
        # → 받은 패턴 그대로 로컬 스냅샷 경로를 찾아 넘긴다
        path = snapshot_download(src, allow_patterns=MODELS[name][2], local_files_only=True)
        pipe = StableDiffusionXLPipeline.from_pretrained(
            path, torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to(dev)
        pipe.set_progress_bar_config(disable=True)
        torch.cuda.synchronize()
        t_inf = time.time()
        img = pipe("a photo of an edge AI server rack", num_inference_steps=args["sd_steps"],
                   height=1024, width=1024).images[0]
        torch.cuda.synchronize()
        info["image"] = list(img.size)

    elif kind == "audio":
        from transformers import AutoProcessor, MusicgenForConditionalGeneration
        proc = AutoProcessor.from_pretrained(src)
        m = MusicgenForConditionalGeneration.from_pretrained(src, dtype=torch.float16).to(dev).eval()
        inp = proc(text=["calm lo-fi beat with soft piano"], padding=True, return_tensors="pt").to(dev)
        n = args["audio_tokens"]
        torch.cuda.synchronize()
        t_inf = time.time()
        with torch.no_grad():
            wav = m.generate(**inp, max_new_tokens=n, do_sample=False)
        torch.cuda.synchronize()
        sr = m.config.audio_encoder.sampling_rate
        info["audio_sec"] = round(wav.shape[-1] / sr, 2)

    t_end = time.time()
    return {
        "load_s": round(t_inf - t_load, 3),
        "infer_s": round(t_end - t_inf, 3),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        **info,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--cv-batch", type=int, default=32)
    ap.add_argument("--llm-tokens", type=int, default=128)
    ap.add_argument("--sd-steps", type=int, default=20)
    ap.add_argument("--audio-tokens", type=int, default=256)
    a = ap.parse_args()

    t_import = time.time() - T0
    torch.cuda.init()
    res = {
        "model": a.model,
        "kind": MODELS[a.model][0],
        "device": torch.cuda.get_device_name(0),
        "visible": os.environ.get("NVIDIA_VISIBLE_DEVICES", ""),
        "import_s": round(t_import, 3),
    }
    res.update(run(a.model, {"cv_batch": a.cv_batch, "llm_tokens": a.llm_tokens,
                             "sd_steps": a.sd_steps, "audio_tokens": a.audio_tokens}))
    res["total_s"] = round(time.time() - T0, 3)
    print("RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
