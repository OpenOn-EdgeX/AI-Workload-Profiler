#!/usr/bin/env python3
"""README 모델들이 GPU / RNGD NPU 에서 실제로 돌아가는지 확인하는 스모크 테스트.

측정이 아니라 "한 번 돌아가고 출력이 말이 되는가"만 본다:
  CV  : 1x3x224x224 bf16 forward (pretrained). CPU fp32 참조와 출력 cosine 비교.
  LLM : 채팅 프롬프트 1개로 16 토큰 greedy 생성. 생성 텍스트를 그대로 보여준다.
        GPU = HF transformers, NPU = furiosa_llm.LLM(<아티팩트>/source, fxb=...) (Python API, serve 아님).
        FXB 가 없는 model_set.NPU_SPLIT 모델은 prefill 전용이라 NPU 스모크에서 빠진다
        (measure.py 가 CPU 대비 top1 · logits 오차를 기록).

각 (모델, 디바이스)는 자식 프로세스 하나에서 돈다. NPU 네이티브 런타임이 종료 시
죽거나 set_fusion 이 프로세스당 1회라서, 한 모델의 실패가 나머지를 막지 않게 하려는 것.
자식 로그는 outputs/measurements/smoke_logs/, 결과는 outputs/measurements/smoke.json.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python scripts/smoke_run.py --device gpu   # L40S
    python scripts/smoke_run.py --device npu                 # npu0
    python scripts/smoke_run.py --device npu --models qwen3-1.7b --profile
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART_DIR = ROOT / "outputs" / "furiosa_artifacts" / "llm"
OUT_DIR = ROOT / "outputs" / "measurements"
LOG_DIR = OUT_DIR / "smoke_logs"
TRACE_DIR = OUT_DIR / "npu_trace"
RESULTS_PATH = OUT_DIR / "smoke.json"
MARK = "@@SMOKE "

sys.path.insert(0, str(ROOT / "src" / "profiler"))
from model_set import CV_MODELS, LLM_MODELS, NPU_SPLIT, NPU_UNSUPPORTED, npu_llm_load  # noqa: E402  README 모델 세트
CV_MODELS = list(CV_MODELS)

QUESTION = "What is the capital of France?"
MAX_TOKENS = 16


def _prompt(tok) -> str:
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": QUESTION}],
                                       tokenize=False, add_generation_prompt=True)
    return "The capital of France is"  # base 모델(채팅 템플릿 없음)


def _emit(**kw) -> None:
    sys.stdout.write(MARK + json.dumps(kw, ensure_ascii=False) + "\n")
    sys.stdout.flush()


# --------------------------------------------------------------------------- child: CV

def _cv_compare(out, ref) -> dict:
    import torch
    o, r = out.float().flatten().cpu(), ref.float().flatten()
    return {"shape": list(out.shape), "finite": bool(torch.isfinite(o).all()),
            "cos": float(torch.nn.functional.cosine_similarity(o, r, dim=0))}


def child_cv(name: str, device: str, npu: int, fusion: int) -> dict:
    import torch
    import torchvision.models as tvm

    # pretrained 가중치: weights=None 랜덤 초기화는 출력이 ~0 (vit 헤드는 0 초기화)이라
    # cos 비교가 무의미하다. 처음 실행 시 ~/.cache/torch/hub/checkpoints 로 받는다.
    torch.manual_seed(0)
    x = torch.randn(1, 3, 224, 224)

    if device == "gpu":
        model = getattr(tvm, name)(weights="DEFAULT").eval()
        with torch.no_grad():
            ref = model(x)  # CPU fp32 참조
            out = model.to("cuda", torch.bfloat16)(x.to("cuda", torch.bfloat16))
        torch.cuda.synchronize()
        return {**_cv_compare(out, ref), "where": torch.cuda.get_device_name(0)}

    # NPU: measure.py 와 같은 경로 (bench.prepare_for_rngd -> bf16 -> CompileModule 컴파일).
    # bench.build_model 은 weights=None 이라 같은 단계를 pretrained 가중치로 밟는다.
    import importlib.util
    spec = importlib.util.spec_from_file_location("furiosa_bench", ROOT / "src" / "furiosa" / "bench.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    # furiosa:K 는 fusion 개 PE 묶음 번호다 (NPU 하나 = PE 8개). fusion=4 에서 furiosa:1 은
    # npu1 이 아니라 npu0 PE4-7 이므로 물리 NPU 번호를 묶음 번호로 바꾼다.
    dev = f"furiosa:{npu * 8 // fusion}"
    xb = x.to(torch.bfloat16)
    model = bench.prepare_for_rngd(getattr(tvm, name)(weights="DEFAULT").eval()).to(torch.bfloat16)
    runnable, lifted = bench.compile_for_rngd(model, (xb,), dev, fusion)
    out = runnable(xb.to(dev))
    out = out[0] if isinstance(out, (list, tuple)) else out
    # 참조 = NPU 에 올라간 것과 같은 (prepare_for_rngd 된) 모델의 CPU fp32 출력
    with torch.no_grad():
        ref = model.float()(x)
    return {**_cv_compare(out.to("cpu"), ref), "where": dev, "fusion": fusion}


# --------------------------------------------------------------------------- child: LLM

def child_llm(name: str, device: str, npu: int) -> dict:
    hf_id = LLM_MODELS[name]

    if device == "gpu":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16).eval().to("cuda")
        enc = tok(_prompt(tok), return_tensors="pt").to("cuda")
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=MAX_TOKENS, do_sample=False)
        text = tok.decode(ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return {"text": text, "where": torch.cuda.get_device_name(0), "source": hf_id}

    art = ART_DIR / name
    fxb = art / "model.fxb"
    if not fxb.exists():
        raise FileNotFoundError(f"NPU FXB 없음: {fxb} (build_artifact.py --type llm 로 먼저 빌드)")

    from furiosa_llm import LLM, SamplingParams

    # SDK 2026.4: FXB 는 커널만 담는다. 가중치는 build_artifact.py 가 만든 source/ (HF 캐시 symlink
    # + 대체 항목용 config) 에서 읽고, 빌드 때 정한 칩 수만큼 npu 부터 쓴다.
    source, fxb, devices = npu_llm_load(art, npu)
    # with 블록을 벗어날 때 shutdown -> --profile 이면 이때 profile.json 이 쓰인다.
    with LLM(source, fxb=fxb, devices=devices) as llm:
        outs = llm.generate([_prompt(llm.tokenizer)],
                            SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS))
        text = outs[0].outputs[0].text
    return {"text": text, "where": f"npu:{npu}", "source": source}


def run_child(args) -> int:
    t0 = time.time()
    try:
        if args.kind == "cv":
            r = child_cv(args.model, args.child_device, args.npu, args.fusion)
        else:
            r = child_llm(args.model, args.child_device, args.npu)
        _emit(ok=True, sec=round(time.time() - t0, 1), **r)
    except BaseException as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        _emit(ok=False, sec=round(time.time() - t0, 1),
              error=f"{type(exc).__name__}: {exc}".splitlines()[0][:300])
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)  # furiosa 네이티브 런타임이 인터프리터 종료 중 abort(134) 하는 것 회피


# --------------------------------------------------------------------------- parent

def _summary(kind: str, r: dict) -> str:
    if not r.get("ok"):
        return r.get("error", "")
    if kind == "cv":
        return f"cos={r['cos']:.4f} finite={r['finite']} shape={r['shape']}"
    return repr(r["text"].strip())[:70]


def main() -> int:
    p = argparse.ArgumentParser(description="README 모델 GPU/NPU 실행 가능 여부 스모크 테스트")
    p.add_argument("--device", choices=["gpu", "npu", "both"], required=True)
    p.add_argument("--kind", choices=["cv", "llm", "both"], default="both")
    p.add_argument("--models", default=None, help="comma-separated subset (CV 이름 / LLM 아티팩트 이름)")
    p.add_argument("--npu", type=int, default=0, help="물리 NPU 번호 (npu0 기본)")
    p.add_argument("--fusion", type=int, default=4, help="CV NPU PE fusion (measure.py 와 같은 4)")
    p.add_argument("--timeout", type=int, default=1800, help="모델당 초")
    p.add_argument("--profile", action="store_true",
                   help="NPU LLM: Furiosa 프로파일러(TUC) 켜고 npu_trace/smoke_<model>.json 생성")
    # internal
    p.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_kind", dest="kind_child", help=argparse.SUPPRESS)
    p.add_argument("--_model", dest="model", help=argparse.SUPPRESS)
    p.add_argument("--_dev", dest="child_device", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args._child:
        args.kind = args.kind_child
        return run_child(args)

    want = set(args.models.split(",")) if args.models else None
    kinds = ["cv", "llm"] if args.kind == "both" else [args.kind]
    devices = ["gpu", "npu"] if args.device == "both" else [args.device]
    jobs = [(k, n, d) for k in kinds
            for n in (CV_MODELS if k == "cv" else LLM_MODELS)
            if not want or n in want
            for d in devices
            if not (k == "llm" and d == "npu" and (n in NPU_UNSUPPORTED or n in NPU_SPLIT))]
    unknown = (want or set()) - set(CV_MODELS) - set(LLM_MODELS)
    if unknown:
        p.error(f"모르는 모델: {sorted(unknown)}. 가능: {CV_MODELS + list(LLM_MODELS)}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}

    print(f"{'model':26} {'dev':4} {'result':5} {'sec':>6}  detail", flush=True)
    print("-" * 100, flush=True)
    for kind, name, dev in jobs:
        env = dict(os.environ)
        if dev == "npu" and kind == "llm" and args.profile:
            TRACE_DIR.mkdir(parents=True, exist_ok=True)
            env.update({"RUST_LOG": "span=info", "TUC_PROFILE_LEVEL": "info",
                        "FURIOSA_TELEMETRY_TARGET": "telemetry_core,telemetry_sprinter",
                        "FURIOSA_PROFILER_OUTPUT_PATH": str(TRACE_DIR / f"smoke_{name}.json")})
        log = LOG_DIR / f"{name}_{dev}.log"
        cmd = [sys.executable, __file__, "--device", dev, "--npu", str(args.npu),
               "--fusion", str(args.fusion), "--_child", "--_kind", kind,
               "--_model", name, "--_dev", dev]
        # 자식 출력은 실행 중에 로그 파일로 바로 흘린다 (tail -f 로 진행 확인 가능).
        # CV NPU 는 매번 즉석 컴파일이라 큰 모델(efficientnet_b7 등)은 수십 분 조용할 수 있다.
        print(f"  ... {name} [{dev}] 실행 중 -- tail -f {log}", flush=True)
        t0 = time.time()
        with open(log, "w") as fh:
            try:
                rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                    timeout=args.timeout).returncode
                r = None
            except subprocess.TimeoutExpired:
                r = {"ok": False, "error": f"timeout {args.timeout}s (--timeout 로 늘리기)"}
        if r is None:
            marks = [l[len(MARK):] for l in log.read_text(errors="replace").splitlines()
                     if l.startswith(MARK)]
            r = json.loads(marks[-1]) if marks else {
                "ok": False, "error": f"자식 프로세스 비정상 종료 (rc={rc}), 로그 확인"}
        r.setdefault("sec", round(time.time() - t0, 1))

        r.update({"model": name, "kind": kind, "device": dev,
                  "ts": time.strftime("%Y-%m-%d %H:%M:%S")})
        results[f"{name}|{dev}"] = r
        RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"{name:26} {dev:4} {'PASS' if r['ok'] else 'FAIL':5} {r['sec']:>6}  "
              f"{_summary(kind, r)}  [{r.get('where', '')}]", flush=True)

    print(f"\nSaved: {RESULTS_PATH}\nLogs : {LOG_DIR}/<model>_<dev>.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
