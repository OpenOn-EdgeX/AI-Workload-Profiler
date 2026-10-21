#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Runtime model profiler for real PyTorch forward execution.

Example:
  python src/profiler/main.py -model_type llm -model_name openai-community/gpt2 -seq_len 512
"""

import argparse
import os
import sys
import time
from typing import Dict, Iterable, Optional, Tuple

import torch
from torch.profiler import profile, ProfilerActivity, record_function


BYTES_PER_MB = 1024 ** 2
BYTES_PER_GB = 1024 ** 3

CV_MODEL_ALIASES = {
    "resnet50": "resnet50",
    "resnet_50": "resnet50",
    "resnet101": "resnet101",
    "resnet_101": "resnet101",
    "efficientnet_b7": "efficientnet_b7",
    "efficientnetb7": "efficientnet_b7",
    "vit_b_16": "vit_b_16",
    "vit_b16": "vit_b_16",
    "mobilenet_v3_large": "mobilenet_v3_large",
    "mobilenetv3_large": "mobilenet_v3_large",
    "mobilenet-v3-large": "mobilenet_v3_large",
    "mobilenet_v2": "mobilenet_v2",
    "mobilenetv2": "mobilenet_v2",
    "regnet_y_800mf": "regnet_y_800mf",
    "regnety_800mf": "regnet_y_800mf",
}

LLM_MODEL_ALIASES = {
    "gpt2": "openai-community/gpt2",
    "openai/gpt2": "openai-community/gpt2",
    "openai-community/gpt2": "openai-community/gpt2",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen/qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "llama-2-7b": "meta-llama/Llama-2-7b-hf",
    "llama2-7b": "meta-llama/Llama-2-7b-hf",
    "meta-llama/llama-2-7b-hf": "meta-llama/Llama-2-7b-hf",
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "tinyllama/tinyllama-1.1b-chat-v1.0": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "phi-2": "microsoft/phi-2",
    "microsoft/phi-2": "microsoft/phi-2",
}

VOICE_MODEL_ALIASES = {
    "facebook/musicgen-large": "facebook/musicgen-large",
    "musicgen-large": "facebook/musicgen-large",
    "facebook/musicgen-medium": "facebook/musicgen-medium",
    "musicgen-medium": "facebook/musicgen-medium",
    "musicgen": "facebook/musicgen-large",
}


def _normalize_cv_key(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def normalize_model_selection(args: argparse.Namespace) -> None:
    if args.model_type == "voice":
        args.model_type = "text-to-audio"

    if args.model_name is None:
        return

    if args.model_type == "cv":
        key = _normalize_cv_key(args.model_name)
        if key in CV_MODEL_ALIASES:
            args.model_name = CV_MODEL_ALIASES[key]
        return

    key = args.model_name.strip().lower()
    if args.model_type == "llm" and key in LLM_MODEL_ALIASES:
        args.model_name = LLM_MODEL_ALIASES[key]
        return
    if args.model_type == "text-to-audio" and key in VOICE_MODEL_ALIASES:
        args.model_name = VOICE_MODEL_ALIASES[key]
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Runtime profiler for PyTorch models (FLOPs + memory)."
    )
    parser.add_argument(
        "-model_type",
        type=str,
        required=True,
        choices=["cv", "llm", "diffusion", "text-to-audio", "voice"],
        help="Model type: cv, llm, diffusion, text-to-audio (or voice)",
    )
    parser.add_argument(
        "-model_name",
        type=str,
        required=False,
        default=None,
        help="Model name/id (e.g., resnet50, mobilenet_v3_large, gpt2, facebook/musicgen-medium)",
    )
    parser.add_argument(
        "-seq_len",
        type=int,
        default=1024,
        help="Sequence length for llm/diffusion/text-to-audio/voice (default: 1024)",
    )
    parser.add_argument(
        "-batch_size",
        type=int,
        default=1,
        help="Batch size (default: 1)",
    )
    parser.add_argument(
        "-img_height", "--image_height",
        dest="img_height",
        type=int,
        default=224,
        help="Image height for cv models (default: 224)",
    )
    parser.add_argument(
        "-img_size", "--image_size",
        dest="img_size",
        type=int,
        default=None,
        help="Image size for cv models; sets both img_height and img_width",
    )
    parser.add_argument(
        "-img_width", "--image_width",
        dest="img_width",
        type=int,
        default=224,
        help="Image width for cv models (default: 224)",
    )
    parser.add_argument(
        "-latent_height",
        type=int,
        default=128,
        help="Latent height for diffusion models (default: 128)",
    )
    parser.add_argument(
        "-latent_width",
        type=int,
        default=128,
        help="Latent width for diffusion models (default: 128)",
    )
    parser.add_argument(
        "-hidden_size",
        type=int,
        default=2048,
        help="Fallback hidden size for diffusion encoder hidden states (default: 2048)",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=1,
        help="Number of denoiser steps for diffusion profiling (default: 1)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "fp16", "bf16", "fp32"],
        help="Inference dtype (default: auto)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Execution device (default: auto)",
    )
    parser.add_argument(
        "--trace_file",
        type=str,
        default=None,
        help="Optional Chrome trace output path (.json)",
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Use only local Hugging Face cache files (no network).",
    )
    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="For cv models, do not load torchvision pretrained weights.",
    )
    args = parser.parse_args()
    if args.img_size is not None:
        args.img_height = args.img_size
        args.img_width = args.img_size
    if args.model_name is None:
        if args.model_type == "cv":
            args.model_name = "resnet50"
        elif args.model_type == "llm":
            args.model_name = "openai-community/gpt2"
        elif args.model_type == "diffusion":
            args.model_name = "stabilityai/stable-diffusion-3.5-large"
        elif args.model_type in ("text-to-audio", "voice"):
            args.model_name = "facebook/musicgen-large"
    normalize_model_selection(args)
    return args


def resolve_device(user_device: str) -> str:
    if user_device == "cpu":
        return "cpu"
    if user_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(user_dtype: str, device: str) -> torch.dtype:
    if user_dtype == "fp16":
        return torch.float16
    if user_dtype == "bf16":
        return torch.bfloat16
    if user_dtype == "fp32":
        return torch.float32
    if device == "cuda":
        return torch.float16
    return torch.float32


def apply_model_type_defaults(args: argparse.Namespace) -> None:
    if args.model_type != "diffusion":
        return

    if args.seq_len == 1024:
        args.seq_len = 77
    if args.seq_len > 77:
        print(
            f"[warn] diffusion seq_len={args.seq_len} requested. "
            "Many SD text encoders cap at 77; model may clamp to its limit."
        )

    if "-img_height" not in sys.argv and "--image_height" not in sys.argv:
        args.img_height = 512
    if "-img_width" not in sys.argv and "--image_width" not in sys.argv:
        args.img_width = 512
    if "-latent_height" not in sys.argv:
        args.latent_height = args.img_height // 8
    if "-latent_width" not in sys.argv:
        args.latent_width = args.img_width // 8


def tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def model_weight_bytes(model: torch.nn.Module) -> int:
    params = sum(p.numel() * p.element_size() for p in model.parameters())
    buffers = sum(b.numel() * b.element_size() for b in model.buffers())
    return int(params + buffers)


def modules_weight_bytes_unique(modules: Iterable[Optional[torch.nn.Module]]) -> int:
    seen: set = set()
    total = 0
    for module in modules:
        if module is None:
            continue
        for p in module.parameters(recurse=True):
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            total += p.numel() * p.element_size()
        for b in module.buffers(recurse=True):
            bid = ("b", id(b))
            if bid in seen:
                continue
            seen.add(bid)
            total += b.numel() * b.element_size()
    return int(total)


def build_inputs(
    tokenizer,
    device: str,
    seq_len: int,
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    texts = ["hello"] * batch_size
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=seq_len,
    )
    return {k: v.to(device) for k, v in encoded.items()}


def make_activities(device: str):
    activities = [ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(ProfilerActivity.CUDA)
    return activities


def prepare_cuda_memory_stats(device: str) -> None:
    if device != "cuda":
        return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()


def finalize_cuda_memory_stats(device: str) -> int:
    if device != "cuda":
        return 0
    torch.cuda.synchronize()
    return int(torch.cuda.max_memory_allocated())


def run_profile(forward_fn, device: str, trace_file: Optional[str]):
    activities = make_activities(device)
    prepare_cuda_memory_stats(device)
    wall_start = time.perf_counter()
    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_flops=True,
    ) as prof:
        with record_function("model_inference"):
            with torch.no_grad():
                outputs = forward_fn()
    peak_cuda_bytes = finalize_cuda_memory_stats(device)
    wall_sec = time.perf_counter() - wall_start
    if trace_file:
        prof.export_chrome_trace(trace_file)
    return prof, outputs, wall_sec, peak_cuda_bytes


def profiler_flops_gflops(prof) -> float:
    total_flops = 0.0
    for evt in prof.key_averages():
        flops = getattr(evt, "flops", 0)
        if flops:
            total_flops += float(flops)
    return total_flops / 1e9


def cpu_memory_from_profiler_mb(prof) -> float:
    # Sum of positive self CPU memory allocations from profiled ops.
    # This is allocation volume, not strict peak RSS.
    total = 0
    for evt in prof.key_averages():
        mem = getattr(evt, "self_cpu_memory_usage", 0)
        if mem and mem > 0:
            total += int(mem)
    return total / BYTES_PER_MB


def summarize_result(
    args: argparse.Namespace,
    device: str,
    dtype: torch.dtype,
    prof,
    wall_sec: float,
    weight_bytes: int,
    input_bytes: int,
    output_bytes: int,
    peak_cuda_bytes: int,
    flops_fallback: float = 0.0,
) -> int:
    flops_g = profiler_flops_gflops(prof)
    if flops_g <= 0 and flops_fallback > 0:
        flops_g = flops_fallback / 1e9

    cpu_alloc_mb = cpu_memory_from_profiler_mb(prof)

    if device == "cuda":
        peak_cuda_mb = peak_cuda_bytes / BYTES_PER_MB
        activation_peak_mb = max(0.0, (peak_cuda_bytes - weight_bytes - input_bytes) / BYTES_PER_MB)
    else:
        peak_cuda_mb = 0.0
        # CPU only에서는 profiler allocation volume을 activation 추정치로 사용.
        activation_peak_mb = cpu_alloc_mb

    print("Runtime Profile:")
    print(f"  model_type: {args.model_type}")
    print(f"  model_name: {args.model_name}")
    print(f"  device: {device}")
    print(f"  dtype: {str(dtype).replace('torch.', '')}")
    print(f"  batch_size: {args.batch_size}")
    print(f"  seq_len: {args.seq_len}")
    print(f"  wall_time: {wall_sec:.4f} s")

    print("Memory:")
    print(f"  weight: {weight_bytes / BYTES_PER_GB:.2f} GB")
    print(f"  input: {input_bytes / BYTES_PER_MB:.2f} MB")
    print(f"  output: {output_bytes / BYTES_PER_MB:.2f} MB")
    print(f"  activation_peak_est: {activation_peak_mb:.2f} MB")
    if device == "cuda":
        print(f"  cuda_peak_allocated: {peak_cuda_mb:.2f} MB")
    print(f"  cpu_alloc_sum_profiler: {cpu_alloc_mb:.2f} MB")

    print("FLOPs:")
    print(f"  flops: {flops_g:.2f} GFLOPs")

    if args.trace_file:
        print(f"Trace:")
        print(f"  chrome_trace: {args.trace_file}")

    return 0


def extract_output_bytes(outputs) -> int:
    if hasattr(outputs, "logits") and torch.is_tensor(outputs.logits):
        return tensor_nbytes(outputs.logits)
    if hasattr(outputs, "sample") and torch.is_tensor(outputs.sample):
        return tensor_nbytes(outputs.sample)
    if torch.is_tensor(outputs):
        return tensor_nbytes(outputs)
    if isinstance(outputs, (list, tuple)):
        total = 0
        for item in outputs:
            if torch.is_tensor(item):
                total += tensor_nbytes(item)
        return total
    if isinstance(outputs, dict):
        total = 0
        for value in outputs.values():
            if torch.is_tensor(value):
                total += tensor_nbytes(value)
        return total
    return 0


def run_llm_profile(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        local_files_only=args.local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
    )
    model.eval()
    model.to(device)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    inputs = build_inputs(tokenizer, device, args.seq_len, args.batch_size)
    input_bytes = sum(tensor_nbytes(v) for v in inputs.values())
    weight_bytes = model_weight_bytes(model)

    def forward_fn():
        return model(**inputs, use_cache=False)

    prof, outputs, wall_sec, peak_cuda_bytes = run_profile(forward_fn, device, args.trace_file)
    output_bytes = extract_output_bytes(outputs)

    flops_fallback = 0.0
    if hasattr(model, "floating_point_ops"):
        try:
            flops_fallback = float(model.floating_point_ops(inputs))
        except Exception:
            flops_fallback = 0.0

    return summarize_result(
        args=args,
        device=device,
        dtype=dtype,
        prof=prof,
        wall_sec=wall_sec,
        weight_bytes=weight_bytes,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        peak_cuda_bytes=peak_cuda_bytes,
        flops_fallback=flops_fallback,
    )


def load_cv_model(model_name: str, device: str, no_pretrained: bool):
    from torchvision.models import (
        resnet50, ResNet50_Weights,
        resnet101, ResNet101_Weights,
        efficientnet_b7, EfficientNet_B7_Weights,
        vit_b_16, ViT_B_16_Weights,
        mobilenet_v3_large, MobileNet_V3_Large_Weights,
        mobilenet_v2, MobileNet_V2_Weights,
        regnet_y_800mf, RegNet_Y_800MF_Weights,
    )

    name = model_name.lower()
    constructors = {
        "resnet50": (resnet50, ResNet50_Weights.DEFAULT),
        "resnet101": (resnet101, ResNet101_Weights.DEFAULT),
        "efficientnet_b7": (efficientnet_b7, EfficientNet_B7_Weights.DEFAULT),
        "vit_b_16": (vit_b_16, ViT_B_16_Weights.DEFAULT),
        "mobilenet_v3_large": (mobilenet_v3_large, MobileNet_V3_Large_Weights.DEFAULT),
        "mobilenet_v2": (mobilenet_v2, MobileNet_V2_Weights.DEFAULT),
        "regnet_y_800mf": (regnet_y_800mf, RegNet_Y_800MF_Weights.DEFAULT),
    }
    if name not in constructors:
        raise ValueError(
            f"Unsupported cv model: {model_name}. "
            "Supported: resnet50, resnet101, efficientnet_b7, vit_b_16, mobilenet_v3_large, mobilenet_v2, regnet_y_800mf"
        )

    ctor, default_weights = constructors[name]
    model = None

    if no_pretrained:
        model = ctor(weights=None)
    else:
        try:
            model = ctor(weights=default_weights)
        except Exception as e:
            print(f"[warn] pretrained weights load failed ({e}). Falling back to random weights.")
            model = ctor(weights=None)

    model.eval().to(device)
    return model


def run_cv_profile(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    model = load_cv_model(args.model_name, device, args.no_pretrained)
    if dtype != torch.float32:
        model = model.to(dtype=dtype)

    inputs = torch.randn(args.batch_size, 3, args.img_height, args.img_width, device=device, dtype=dtype)
    input_bytes = tensor_nbytes(inputs)
    weight_bytes = model_weight_bytes(model)

    def forward_fn():
        return model(inputs)

    prof, outputs, wall_sec, peak_cuda_bytes = run_profile(forward_fn, device, args.trace_file)
    output_bytes = extract_output_bytes(outputs)
    return summarize_result(
        args=args,
        device=device,
        dtype=dtype,
        prof=prof,
        wall_sec=wall_sec,
        weight_bytes=weight_bytes,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        peak_cuda_bytes=peak_cuda_bytes,
    )


def _load_diffusion_pipe(model_name: str, dtype: torch.dtype, local_files_only: bool):
    from diffusers import DiffusionPipeline

    try:
        return DiffusionPipeline.from_pretrained(
            model_name,
            torch_dtype=dtype,
            use_safetensors=True,
            variant="fp16" if dtype == torch.float16 else None,
            local_files_only=local_files_only,
        )
    except Exception:
        return DiffusionPipeline.from_pretrained(
            model_name,
            torch_dtype=dtype,
            use_safetensors=True,
            local_files_only=local_files_only,
        )


def _diffusion_denoiser_inputs(
    denoiser: torch.nn.Module,
    args: argparse.Namespace,
    device: str,
    dtype: torch.dtype,
) -> Tuple[dict, str]:
    cfg = getattr(denoiser, "config", None)
    if hasattr(denoiser, "__class__") and denoiser.__class__.__name__.lower().startswith("sd3transformer"):
        in_channels = int(getattr(cfg, "in_channels", 16))
        joint_attention_dim = int(getattr(cfg, "joint_attention_dim", 4096))
        pooled_projection_dim = int(getattr(cfg, "pooled_projection_dim", 2048))
        data = {
            "hidden_states": torch.randn(
                args.batch_size, in_channels, args.latent_height, args.latent_width, device=device, dtype=dtype
            ),
            "encoder_hidden_states": torch.randn(
                args.batch_size, args.seq_len, joint_attention_dim, device=device, dtype=dtype
            ),
            "pooled_projections": torch.randn(
                args.batch_size, pooled_projection_dim, device=device, dtype=dtype
            ),
            "timestep": torch.randint(0, 1000, (args.batch_size,), device=device, dtype=torch.long),
        }
        return data, "transformer"

    latent_channels = 4
    cross_attn_dim = getattr(cfg, "cross_attention_dim", None)
    hidden_size = int(cross_attn_dim) if cross_attn_dim is not None else int(args.hidden_size)
    base = {
        "sample": torch.randn(
            args.batch_size, latent_channels, args.latent_height, args.latent_width, device=device, dtype=dtype
        ),
        "timestep": torch.randint(0, 1000, (args.batch_size,), device=device, dtype=torch.long),
        "encoder_hidden_states": torch.randn(
            args.batch_size, args.seq_len, hidden_size, device=device, dtype=dtype
        ),
    }
    addition_time_embed_dim = getattr(cfg, "addition_time_embed_dim", None)
    if addition_time_embed_dim not in (None, 0):
        base["added_cond_kwargs"] = {
            "text_embeds": torch.randn(args.batch_size, 1280, device=device, dtype=dtype),
            "time_ids": torch.randn(args.batch_size, 6, device=device, dtype=dtype),
        }
    return base, "unet"


def run_diffusion_profile(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    pipe = _load_diffusion_pipe(args.model_name, dtype, args.local_files_only)

    denoiser = None
    if getattr(pipe, "unet", None) is not None:
        denoiser = pipe.unet
    elif getattr(pipe, "transformer", None) is not None:
        denoiser = pipe.transformer
    else:
        raise RuntimeError("Diffusion pipeline has no denoiser module (unet/transformer).")

    denoiser = denoiser.to(device=device, dtype=dtype).eval()
    denoiser_inputs, denoiser_kind = _diffusion_denoiser_inputs(denoiser, args, device, dtype)

    modules = [
        getattr(pipe, "text_encoder", None),
        getattr(pipe, "text_encoder_2", None),
        getattr(pipe, "text_encoder_3", None),
        getattr(pipe, "unet", None),
        getattr(pipe, "transformer", None),
        getattr(pipe, "vae", None),
    ]
    weight_bytes = modules_weight_bytes_unique(modules)

    if denoiser_kind == "transformer":
        input_bytes = (
            tensor_nbytes(denoiser_inputs["hidden_states"]) +
            tensor_nbytes(denoiser_inputs["encoder_hidden_states"]) +
            tensor_nbytes(denoiser_inputs["pooled_projections"]) +
            tensor_nbytes(denoiser_inputs["timestep"])
        )
    else:
        input_bytes = (
            tensor_nbytes(denoiser_inputs["sample"]) +
            tensor_nbytes(denoiser_inputs["timestep"]) +
            tensor_nbytes(denoiser_inputs["encoder_hidden_states"])
        )
        if "added_cond_kwargs" in denoiser_inputs:
            input_bytes += tensor_nbytes(denoiser_inputs["added_cond_kwargs"]["text_embeds"])
            input_bytes += tensor_nbytes(denoiser_inputs["added_cond_kwargs"]["time_ids"])

    def forward_fn():
        out = None
        steps = max(1, int(args.num_inference_steps))
        if denoiser_kind == "transformer":
            for _ in range(steps):
                out = denoiser(
                    hidden_states=denoiser_inputs["hidden_states"],
                    encoder_hidden_states=denoiser_inputs["encoder_hidden_states"],
                    pooled_projections=denoiser_inputs["pooled_projections"],
                    timestep=denoiser_inputs["timestep"],
                    return_dict=False,
                )
        else:
            for _ in range(steps):
                out = denoiser(
                    denoiser_inputs["sample"],
                    denoiser_inputs["timestep"],
                    encoder_hidden_states=denoiser_inputs["encoder_hidden_states"],
                    added_cond_kwargs=denoiser_inputs.get("added_cond_kwargs"),
                    return_dict=False,
                )
        return out

    prof, outputs, wall_sec, peak_cuda_bytes = run_profile(forward_fn, device, args.trace_file)
    output_bytes = extract_output_bytes(outputs)
    return summarize_result(
        args=args,
        device=device,
        dtype=dtype,
        prof=prof,
        wall_sec=wall_sec,
        weight_bytes=weight_bytes,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        peak_cuda_bytes=peak_cuda_bytes,
    )


def run_text_to_audio_profile(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    if dtype == torch.bfloat16:
        # MusicGen path may be unstable in bf16 depending on backend.
        dtype = torch.float16 if device == "cuda" else torch.float32

    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from transformers import MusicgenForConditionalGeneration, AutoProcessor

    model = MusicgenForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
    ).eval().to(device)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model, "generation_config") and hasattr(model.generation_config, "use_cache"):
        model.generation_config.use_cache = False

    processor = AutoProcessor.from_pretrained(
        args.model_name,
        local_files_only=args.local_files_only,
    )
    texts = ["instrumental music"] * args.batch_size
    encoded = processor(
        text=texts,
        padding="max_length",
        truncation=True,
        max_length=args.seq_len,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    num_codebooks = model.decoder.config.num_codebooks
    decoder_input_ids = torch.zeros(
        (args.batch_size, 4, num_codebooks),
        dtype=torch.long,
        device=device,
    )

    input_bytes = tensor_nbytes(input_ids) + tensor_nbytes(attention_mask) + tensor_nbytes(decoder_input_ids)
    weight_bytes = model_weight_bytes(model)

    def forward_fn():
        return model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            use_cache=False,
            return_dict=False,
        )

    prof, outputs, wall_sec, peak_cuda_bytes = run_profile(forward_fn, device, args.trace_file)
    output_bytes = extract_output_bytes(outputs)
    return summarize_result(
        args=args,
        device=device,
        dtype=dtype,
        prof=prof,
        wall_sec=wall_sec,
        weight_bytes=weight_bytes,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        peak_cuda_bytes=peak_cuda_bytes,
    )


def main() -> int:
    args = parse_args()
    apply_model_type_defaults(args)
    try:
        if args.model_type == "llm":
            return run_llm_profile(args)
        if args.model_type == "cv":
            return run_cv_profile(args)
        if args.model_type == "diffusion":
            return run_diffusion_profile(args)
        if args.model_type == "text-to-audio":
            return run_text_to_audio_profile(args)
        raise ValueError(f"Unsupported model_type: {args.model_type}")
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
