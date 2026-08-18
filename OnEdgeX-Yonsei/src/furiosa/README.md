# Furiosa Integration

This directory groups the repository's RNGD/Furiosa-specific code into three
entrypoints.

| path | role |
|---|---|
| `src/furiosa/build_artifact.py` | Build LLM artifacts with Furiosa-LLM or CV EDF artifacts with `torch.export -> decompose -> rewrite -> compile` |
| `src/furiosa/profile.py` | Static profile without executing on RNGD |
| `src/furiosa/trace.py` | Execute an artifact on RNGD and export trace/summary output |

Generated files live under:

| path | contents |
|---|---|
| `outputs/furiosa_artifacts/` | Built/materialized artifacts |
| `src/furiosa/profile_outputs/` | Runtime trace summaries and profiler output |

Examples:

```bash
python src/furiosa/build_artifact.py --model furiosa-ai/Qwen2.5-0.5B-Instruct
python src/furiosa/build_artifact.py --type llm --model Qwen/Qwen2.5-0.5B-Instruct --mode build --output outputs/furiosa_artifacts/llm/qwen2.5-0.5b-instruct-build
python src/furiosa/build_artifact.py --type llm --model furiosa-ai/Qwen2.5-0.5B-Instruct --download
python src/furiosa/build_artifact.py --type cv --model resnet50 --output outputs/furiosa_artifacts/cv/resnet50
python src/furiosa/build_artifact.py --type cv --model resnet50 --split --image-size 128 --output outputs/furiosa_artifacts/cv/resnet50_split_i128
python src/furiosa/profile.py --artifact outputs/furiosa_artifacts/llm/qwen2.5-0.5b-instruct
python src/furiosa/trace.py --artifact outputs/furiosa_artifacts/llm/qwen2.5-0.5b-instruct --devices npu:0
python src/furiosa/trace.py --artifact outputs/furiosa_artifacts/cv/resnet50_split_i128 --component layer1_0 --devices npu:0
```

For CV split builds, each compiled component gets its own EDF under
`<artifact>/<component>/<component>.edf`, and `<artifact>/artifact.json`
records which components compiled or failed.

For LLM builds, `--download` is only for repositories that already contain a
Furiosa artifact (`artifact.json` and `binary_bundle.zip`). Regular HuggingFace
model repositories should use `--mode build`. GPT-2-style configs are not a good
target for the current Furiosa-LLM builder path; use a supported Llama/Qwen-style
causal model or a Furiosa prebuilt artifact repository. The wrapper defaults LLM
builds to `--model-dtype bfloat16` so model activations and KV cache example
inputs use the same dtype during Furiosa-LLM tracing. Use `--model-dtype auto`
to fall back to the raw `furiosa-llm` CLI behavior. It also defaults to
`--bucket-mode small`, which compiles a minimal bucket set first instead of the
large Furiosa preset bucket set. Use `--bucket-mode preset` only when you want
the full preset artifact.

LLM troubleshooting:

| message | cause | action |
|---|---|---|
| `unsupported model: the class 'PhiForCausalLM' not available in furiosa.models` | The installed SDK has Phi3 support, not Phi/Phi-2 support. | Use a supported Phi3, Llama, Qwen, EXAONE-style model, or build the model manually like the CV path. |
| `Cache dtype must match input dtype ... float32 ... bfloat16` | Non-quantized Llama-family metadata used FP32 KV cache while the Furiosa model server traced BF16 activations. | Keep the default `--model-dtype bfloat16`, or set `FURIOSA_MODEL_DTYPE=bfloat16`. |
| `Ray ... OutOfMemoryError ... 59 buckets` | The full Furiosa bucket preset expands into many tracing/compile pipelines and can exceed host memory. | Keep the default `--bucket-mode small`, or pass explicit small buckets. Use `--bucket-mode preset` only for a full build on enough memory. |
| `No extend buckets ... Hang detected` | The artifact has no append/extend bucket where `kv_cache_size > 0` and `input_ids_size > 1`. | Rebuild with the current default small buckets, or pass `--append-bucket 1,128,64`. |
| `Hang detected` without the `No extend buckets` warning | Attention buckets exist, but matching tokenwise buckets are missing. Example: attention needs `q_len=1,64,128` but tokenwise only has `1`. | Rebuild with the current default small buckets, or pass `--tokenwise-seq-len 1 --tokenwise-seq-len 64 --tokenwise-seq-len 128` together with matching prefill/decode/append buckets. |
| `furiosa-smi` shows almost all NPU memory used during LLM trace | The current Furiosa-LLM artifact runtime reserves remaining NPU DRAM as KV cache. Runtime `--max-model-len` does not shrink this allocation for saved artifacts. | This is expected while the LLM process is alive. Stop the trace/server process to release memory, or build/use a smaller or more sharded artifact. |
| `bitsandbytes ... libnvJitLink.so.13` | Local bitsandbytes CUDA dependency warning during import. | Usually non-fatal for Furiosa artifact build unless the selected model path requires bitsandbytes kernels. |

KV cache memory investigation:

| attempted control | result |
|---|---|
| Smaller build buckets / `--max-model-len 128` | Limits compiled/request shapes, but saved-artifact runtime still reserves most remaining NPU DRAM as KV cache. |
| Runtime `--max-model-len` through `furiosa_llm.LLM` | In the installed SDK path this is not forwarded to `NativeLLMEngine`, so it does not reduce NPU memory. |
| `KV_OFFLOAD_HOST_MEMORY_RATIO=0.5` | Hidden native env var exists and the model runs, but observed NPU allocation stayed around `45.50/47.50 GiB`. |
| `EXPECTED_AVERAGE_SEQ_LENGTH=128` | Official Furiosa docs describe this as a hybrid-attention tuning hint for partitioning global-attention versus sliding-window KV pools. It is not a total KV cache cap, and observed NPU allocation stayed around `45.50/47.50 GiB` for this global-attention Llama artifact. |
| `trace.py --expected-average-seq-length 128` | Convenience wrapper for `EXPECTED_AVERAGE_SEQ_LENGTH`. Use only as a hybrid-attention KV pool partition hint. |
| `SchedulerConfig(max_concurrency=1, max_num_batched_tokens=128, prefix_cache disabled)` | Request scheduling constraints changed, but observed NPU allocation stayed around `45.50/47.50 GiB`. |
| KV dtype / quantized artifact | Potential way to reduce KV bytes per token if a supported quantized artifact/config uses smaller KV dtype. This is model/artifact dependent and is separate from limiting context length. |

Small LLM smoke test:

```bash
python src/furiosa/build_artifact.py --type llm --model meta-llama/Llama-2-7b-hf --mode build --max-model-len 128 --num-hidden-layers 1
```

This checks the build path with a reduced config. Omit `--num-hidden-layers`
for a real full-model artifact.

The directory intentionally has no `__init__.py` so it does not shadow the
external `furiosa` Python package when running SDK code.
