from flask import Flask, jsonify, request
from pathlib import Path
from shutil import which
from threading import Lock
import os
import socket
import subprocess
import time

from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

app = Flask(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_THREADS = int(os.getenv("TORCH_THREADS", "2"))
torch.set_num_threads(TORCH_THREADS)

LLM_MODEL_ID = os.getenv("LLM_MODEL_ID", "meta-llama/Llama-2-7b-chat-hf")
HF_TOKEN = os.getenv("HF_TOKEN")
DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

CV_IMAGE_DIR = Path(os.getenv("CV_IMAGE_DIR", "/tmp/cv_samples"))
CV_IMAGE_SIZE = int(os.getenv("CV_IMAGE_SIZE", "128"))
CV_LABELS = [f"class_{i}" for i in range(10)]

_LLM_LOCK = Lock()
_LLM_MODEL = None
_LLM_TOKENIZER = None
_LLM_LOADED_AT = None


class TinyCV(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, len(CV_LABELS)),
        )

    def forward(self, x):
        return self.net(x)


CV_MODEL = TinyCV().to(DEVICE).eval()


def runtime_context(req_id: str) -> dict:
    return {
        "req_id": req_id,
        "pod": os.getenv("HOSTNAME", "unknown-pod"),
        "node": os.getenv("NODE_NAME", "unknown-node"),
        "ip": socket.gethostbyname(socket.gethostname()),
    }


def load_llm():
    global _LLM_MODEL, _LLM_TOKENIZER, _LLM_LOADED_AT

    if _LLM_MODEL is not None and _LLM_TOKENIZER is not None:
        return _LLM_TOKENIZER, _LLM_MODEL, False, 0.0

    with _LLM_LOCK:
        if _LLM_MODEL is not None and _LLM_TOKENIZER is not None:
            return _LLM_TOKENIZER, _LLM_MODEL, False, 0.0

        t0 = time.time()
        kwargs = {}
        if HF_TOKEN:
            kwargs["token"] = HF_TOKEN

        tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID, **kwargs)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL_ID,
            torch_dtype=DTYPE,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True,
            **kwargs,
        )
        if not torch.cuda.is_available():
            model.to(DEVICE)
        model.eval()

        _LLM_MODEL = model
        _LLM_TOKENIZER = tokenizer
        _LLM_LOADED_AT = time.time()
        return tokenizer, model, True, (_LLM_LOADED_AT - t0) * 1000


def generate_llm(prompt: str, max_new_tokens: int, temperature: float, top_p: float):
    tokenizer, model, loaded_now, load_ms = load_llm()
    max_new_tokens = max(1, min(max_new_tokens, 512))
    temperature = max(0.1, min(temperature, 2.0))
    top_p = max(0.1, min(top_p, 1.0))

    inputs = tokenizer(prompt, return_tensors="pt")
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            min_new_tokens=max_new_tokens,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = out_ids[0, prompt_len:].tolist()
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    generated_words = generated_text.split()
    return generated_ids, generated_text, generated_words, loaded_now, load_ms


def ensure_cv_images(count: int):
    count = max(1, min(count, 100))
    CV_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(CV_IMAGE_DIR.glob("sample_*.png"))

    if len(existing) < count:
        for idx in range(len(existing), count):
            img = Image.new("RGB", (CV_IMAGE_SIZE, CV_IMAGE_SIZE), (20 + idx * 10, 40, 80))
            draw = ImageDraw.Draw(img)
            draw.rectangle((10, 10, CV_IMAGE_SIZE - 10, CV_IMAGE_SIZE - 10), outline=(255, 255, 255), width=2)
            draw.ellipse((16, 16, CV_IMAGE_SIZE - 16, CV_IMAGE_SIZE - 16), outline=(255, 200, 0), width=3)
            draw.text((20, CV_IMAGE_SIZE // 2 - 8), f"img{idx:02d}", fill=(255, 255, 255))
            img.save(CV_IMAGE_DIR / f"sample_{idx:02d}.png")
        existing = sorted(CV_IMAGE_DIR.glob("sample_*.png"))

    return existing[:count]


def image_file_to_tensor(path: Path):
    img = Image.open(path).convert("RGB").resize((CV_IMAGE_SIZE, CV_IMAGE_SIZE))
    flat = torch.tensor(list(img.getdata()), dtype=torch.float32)
    x = flat.view(CV_IMAGE_SIZE, CV_IMAGE_SIZE, 3).permute(2, 0, 1).unsqueeze(0) / 255.0
    return x.to(DEVICE)


def infer_cv_batch(count: int):
    image_paths = ensure_cv_images(count)
    outputs = []
    with torch.inference_mode():
        for path in image_paths:
            logits = CV_MODEL(image_file_to_tensor(path))
            probs = F.softmax(logits, dim=-1)
            score, cls_idx = torch.max(probs, dim=-1)
            outputs.append(
                {
                    "file": path.name,
                    "pred_class": CV_LABELS[int(cls_idx.item())],
                    "confidence": float(score.item()),
                }
            )
    return outputs


def perf_status():
    perf_path = which("perf")
    paranoid = None
    if os.path.exists("/proc/sys/kernel/perf_event_paranoid"):
        with open("/proc/sys/kernel/perf_event_paranoid", "r", encoding="utf-8") as f:
            paranoid = f.read().strip()

    if not perf_path:
        return {
            "perf_installed": False,
            "perf_usable": False,
            "perf_event_paranoid": paranoid,
            "detail": "perf binary not found",
        }

    proc = subprocess.run(
        [perf_path, "stat", "-e", "cycles,instructions", "sleep", "0.1"],
        capture_output=True,
        text=True,
    )
    detail = "ok"
    if proc.stderr:
        detail = proc.stderr.strip().splitlines()[-1]

    return {
        "perf_installed": True,
        "perf_usable": proc.returncode == 0,
        "perf_event_paranoid": paranoid,
        "detail": detail,
    }


@app.get("/healthz")
def healthz():
    return "ok", 200


@app.get("/generate-llm")
def generate_llm_route():
    t0 = time.time()
    req_id = request.headers.get("X-Request-Id", "no-id")
    prompt = request.args.get("prompt", "edge ai inference")
    tokens = int(request.args.get("tokens", "128"))
    temperature = float(request.args.get("temperature", "0.8"))
    top_p = float(request.args.get("top_p", "0.9"))
    include_ids = request.args.get("include_ids", "0") == "1"
    ctx = runtime_context(req_id)

    try:
        generated_ids, generated_text, generated_words, loaded_now, load_ms = generate_llm(
            prompt, tokens, temperature, top_p
        )
    except Exception as e:
        return (
            jsonify(
                {
                    **ctx,
                    "error": str(e),
                    "hint": "Llama2-7B는 HF 토큰이 필요합니다. HF_TOKEN env/secret을 설정하세요.",
                    "model_id": LLM_MODEL_ID,
                }
            ),
            500,
        )

    dt_ms = (time.time() - t0) * 1000
    resp = {
        **ctx,
        "device": str(DEVICE),
        "torch_threads": TORCH_THREADS,
        "model_id": LLM_MODEL_ID,
        "prompt": prompt,
        "generated_token_count": len(generated_ids),
        "generated_words": generated_words,
        "generated_text": generated_text,
        "llm_loaded_now": loaded_now,
        "llm_load_ms": load_ms,
        "dt_ms": dt_ms,
    }
    if include_ids:
        resp["generated_token_ids"] = generated_ids

    print(
        f"[llm] req_id={ctx['req_id']} pod={ctx['pod']} model={LLM_MODEL_ID} tokens={len(generated_ids)} dt_ms={dt_ms:.2f}",
        flush=True,
    )
    return jsonify(resp)


@app.get("/infer-cv10")
def infer_cv10_route():
    t0 = time.time()
    req_id = request.headers.get("X-Request-Id", "no-id")
    count = int(request.args.get("count", "10"))
    count = max(1, min(count, 50))
    results = infer_cv_batch(count)
    dt_ms = (time.time() - t0) * 1000
    ctx = runtime_context(req_id)

    print(
        f"[cv] req_id={ctx['req_id']} pod={ctx['pod']} images={len(results)} dt_ms={dt_ms:.2f}",
        flush=True,
    )

    return jsonify(
        {
            **ctx,
            "device": str(DEVICE),
            "torch_threads": TORCH_THREADS,
            "image_count": len(results),
            "results": results,
            "dt_ms": dt_ms,
        }
    )


@app.get("/infer")
def infer_compat():
    model = request.args.get("model", "llm").lower()
    if model == "llm":
        return generate_llm_route()
    if model == "cv":
        return infer_cv10_route()
    return jsonify({"error": "model must be llm or cv"}), 400


@app.get("/perf")
def perf():
    req_id = request.headers.get("X-Request-Id", "no-id")
    ctx = runtime_context(req_id)
    return jsonify({**ctx, **perf_status()})
