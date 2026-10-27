#!/usr/bin/env python3
"""README LLM 을 SDK 2026.4 `fxb build` 로 빌드하기 위한 우회 (레지스트리 대체 항목).

fxb build 는 모델이 레지스트리(Rust 에 내장, 기본 config = furiosa/kernels/<arch>/common/*.json)에
정확히 없으면 같은 아키텍처·양자화의 가장 가까운 항목(예: Llama-3.1-8B)으로 대체하고, 우리 모델의
config 일부(hidden/layers/heads/head_dim/vocab/rope_scaling ...)를 그 항목의 기본 config 에 덮어써서
커널을 만든다. README 소형 모델은 전부 이 대체 경로를 타는데, 아래 차이 때문에 그대로는 실패한다.

  llama (TinyLlama, Llama-3.2)  - config 에 기본 config 에 없는 키(head_dim)가 있으면 KeyError
                                  -> head_dim == hidden/heads 일 때만 지운다 (값이 같음)
                                - rope_scaling: null 은 dict 와 타입이 달라 TypeError
                                  -> llama3 factor 1.0 (= 기본 RoPE, 주파수 식이 그대로 나옴)
  공통                           - 장치 샘플러 커널은 대체 항목의 eos 를 쓴다 (덮어쓰기에 eos 없음)
                                  -> --no-enable-sampler (샘플링은 호스트)
                                - 대체 항목은 lm_head 가 따로 있는데 tie_word_embeddings 모델은
                                  체크포인트에 lm_head.weight 가 없어 로드 실패
                                  -> embed_tokens 를 lm_head.weight 로 복사 (같은 값)
  exaone4 (EXAONE-4.0-1.2B)     - 32B 래퍼가 칩 4개, QKV 타일 5(32B 의 40 그룹 기준)를 고정
                                  -> 칩 수·타일 수를 바꿔 실행 (1.2B 는 16 그룹, 1칩 분할은 커널이 못 함)
                                - 32B 의 sliding-window 커널도 만드는데 1.2B 는 전 층 full attention
                                  -> 실행 때 안 쓰는 그 커널에만 32B window 값을 넣는다

prepare_source() 는 위 config/가중치 수정을 담은 로컬 모델 폴더를 만든다 (가중치는 HF 캐시로
symlink). 실행할 때도 이 폴더를 LLM(<폴더>, fxb=...) 에 넘긴다.
이 파일을 직접 실행하면 fxb CLI 다: `python fxb_compat.py [--exaone-chips N --exaone-qkv-tile T] build ...`
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _rewrite_config(cfg: dict) -> list[str]:
    """대체 항목 기본 config 에 덮어쓸 수 없는 값 고치기. 바꾼 내용을 돌려준다."""
    changes = []
    if cfg.get("model_type") != "llama":
        return changes
    head_dim = cfg.get("head_dim")
    if head_dim is not None:
        if head_dim != cfg["hidden_size"] // cfg["num_attention_heads"]:
            raise ValueError(f"head_dim {head_dim} != hidden/heads: llama 커널이 못 받는 config")
        del cfg["head_dim"]
        changes.append("head_dim 제거 (= hidden/heads)")
    if "rope_scaling" in cfg and cfg["rope_scaling"] is None:
        cfg["rope_scaling"] = {"factor": 1.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                               "original_max_position_embeddings": cfg["max_position_embeddings"],
                               "rope_type": "llama3"}
        changes.append("rope_scaling null -> llama3 factor 1.0 (기본 RoPE 와 같음)")
    return changes


def _safetensors_header(path: Path) -> tuple[dict, int]:
    """(header, 데이터 시작 위치). torch 없이 읽는다 (빌드 환경에선 torch import 가 furiosa 백엔드를 띄움)."""
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(size)), 8 + size


def _untie_lm_head(out: Path) -> str | None:
    """tie_word_embeddings 체크포인트에 lm_head.weight 를 embed_tokens 바이트 복사본으로 추가."""
    index_path = out / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
    else:
        header, _ = _safetensors_header(out / "model.safetensors")
        index = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in header if k != "__metadata__"}}
    weight_map = index["weight_map"]
    if "lm_head.weight" in weight_map:
        return None
    shard = out / weight_map["model.embed_tokens.weight"]
    header, base = _safetensors_header(shard)
    entry = header["model.embed_tokens.weight"]
    begin, end = entry["data_offsets"]
    with open(shard, "rb") as f:
        f.seek(base + begin)
        data = f.read(end - begin)
    new_header = json.dumps({"__metadata__": {"format": "pt"},
                             "lm_head.weight": {"dtype": entry["dtype"], "shape": entry["shape"],
                                                "data_offsets": [0, len(data)]}}).encode()
    new_header += b" " * (-len(new_header) % 8)
    with open(out / "lm_head.safetensors", "wb") as f:
        f.write(len(new_header).to_bytes(8, "little") + new_header + data)
    weight_map["lm_head.weight"] = "lm_head.safetensors"
    if index_path.is_symlink():
        index_path.unlink()
    index_path.write_text(json.dumps(index, indent=2) + "\n")
    return f"lm_head.weight <- model.embed_tokens.weight {entry['dtype']} {entry['shape']}"


def prepare_source(hf_id: str, out: Path) -> list[str]:
    """HF 모델을 out/ 에 로컬 폴더로 (파일은 HF 캐시 symlink, config 와 lm_head 만 새로 씀)."""
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(hf_id, ignore_patterns=["original/*"]))   # Meta 원본 형식은 안 씀
    out.mkdir(parents=True, exist_ok=True)
    for f in snapshot.iterdir():
        dst = out / f.name
        if f.name != "config.json" and not dst.exists() and not dst.is_symlink():
            dst.symlink_to(f.resolve())
    cfg = json.loads((snapshot / "config.json").read_text())
    changes = _rewrite_config(cfg)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if cfg.get("tie_word_embeddings"):
        untied = _untie_lm_head(out)
        if untied:
            changes.append(untied)
    return changes


def _patch_exaone4(num_chips: int, qkv_tile: int) -> None:
    import furiosa.kernels.exaone4.entry_function.exaone4_32b_w8fa8fdkv16 as wrapper
    import furiosa.kernels.exaone4.entry_function.optimized as optimized

    wrapper.NUM_CHIPS = num_chips
    load = wrapper._load_hf_config

    def load_hf_config(overrides=None):
        cfg = load(overrides)
        if cfg.get("sliding_window") is None:   # 안 쓰는 sliding-window 커널용 자리 값
            cfg["sliding_window"] = wrapper.EXAONE4_32B_FP8_CONFIG["sliding_window"]
        return cfg

    wrapper._load_hf_config = load_hf_config
    for fn in vars(optimized).values():
        code = getattr(fn, "__code__", None)
        if code is None or not fn.__defaults__:
            continue
        params = code.co_varnames[:code.co_argcount]
        if "num_qkv_proj_tile" in params:
            defaults = list(fn.__defaults__)
            defaults[params.index("num_qkv_proj_tile") - (len(params) - len(defaults))] = qkv_tile
            fn.__defaults__ = tuple(defaults)


def main() -> int:
    argv = sys.argv[1:]
    opts = {}
    while argv and argv[0] in ("--exaone-chips", "--exaone-qkv-tile"):
        opts[argv[0]] = int(argv[1])
        argv = argv[2:]
    if opts:
        _patch_exaone4(opts["--exaone-chips"], opts["--exaone-qkv-tile"])
    from furiosa_llm.cli.fxb_main import main as fxb_main

    sys.argv = ["fxb"] + argv
    fxb_main()   # 실패하면 안에서 sys.exit(1)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
