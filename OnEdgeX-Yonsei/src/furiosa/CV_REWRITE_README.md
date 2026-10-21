# Furiosa RNGD CV Rewrite Notes

This document records the compatibility rewrites used before calling
`furiosa.torch.compiler.compile()` for torchvision CV models.

The rewrites are intentionally placed in Python before the native compiler:

```text
torch.export.export
-> furiosa.torch.export.passes.decompose
-> local CV rewrite passes
-> CPU equivalence check
-> furiosa.torch.compiler.compile
```

The native compiler is not patched. Unsupported ATen patterns are rewritten into
ATen operators that the installed RNGD SDK reports as supported/importable.

## Safety Rule

Every rewrite must pass a CPU output comparison before compile starts.

Default tolerance:

```text
rtol=1e-4
atol=1e-4
```

If the rewritten graph output is not `torch.allclose()` to the original model
output, the build fails before NPU compilation.

Verification-only command:

```bash
cd ~/Edge/OnEdgeX-Yonsei
TORCH_DEVICE_BACKEND_AUTOLOAD=0 /home/seungwon/miniconda3/envs/rngd/bin/python \
  src/furiosa/build_artifact.py \
  --type cv \
  --model vit_b_16 \
  --image-size 224 \
  --output outputs/furiosa_artifacts/cv/vit_b_16 \
  --skip-compile
```

The per-model verification summary is written to:

```text
outputs/furiosa_artifacts/cv/<model>/rewrite_summary.json
```

## Quick Reference Tables

### 저장 위치

| 내용 | 위치 |
|---|---|
| unsupported op rewrite 설명 | `src/furiosa/CV_REWRITE_README.md` |
| rewrite 실제 구현 | `src/furiosa/build_artifact.py` |
| 모델별 rewrite 검증 결과 | `outputs/furiosa_artifacts/cv/<model>/rewrite_summary.json` |
| split CV component별 compile 결과 | `outputs/furiosa_artifacts/cv/<model>_split*/artifact.json` |
| CV/LLM artifact 저장 | `outputs/furiosa_artifacts/` |
| 실행 trace/profile 결과 | `src/furiosa/profile_outputs/*/summary.json`, `src/furiosa/profile_outputs/*/trace.json` |

### Unsupported Op Rewrite 요약

| 안 되는 op / 패턴 | 왜 문제였나 | 변환한 형태 | 적용 모델 | 정확도 / 성능 영향 |
|---|---|---|---|---|
| `aten::conv2d.default` | RNGD SDK에서 unsupported/import 불가 | `aten::convolution.default` | ResNet50, ResNet101, EfficientNet-B7, MobileNetV3-Large, ViT-B/16 patch embedding | 의미상 같은 convolution이라 정확도 리스크 낮음. 성능 변화는 거의 없을 것으로 보는 변환 |
| `aten::_native_batch_norm_legit_no_training.default` | tuple output이고 실제로는 index `0`만 쓰는데 importer가 tuple access 실패 | `rsqrt`, `mul`, `sub`, `add`, `view`로 inference BatchNorm 전개 | ResNet50, ResNet101, EfficientNet-B7, MobileNetV3-Large | CPU 검증상 exact 또는 near-exact. 단일 BN op가 여러 elementwise op로 풀려 성능은 backend fusion 여부에 영향받음 |
| `aten::var_mean.correction` | `(variance, mean)` tuple output access 실패 | `mean -> sub -> mul -> mean` | ViT-B/16 LayerNorm | 수학적으로 동일하나 reduction order 차이 가능. fused/reduction op 대비 성능은 약간 불리할 수 있음 |
| `aten::_scaled_dot_product_flash_attention_for_cpu.default` | unsupported이고 tuple output access 실패 | `bmm(q, kT) -> softmax -> bmm(probs, v)` | ViT-B/16 self-attention | CPU 검증은 `max_abs_diff=0.0`, `max_rel_diff=0.0`, `allclose=True`. fused attention을 풀어쓴 것이므로 성능/메모리 측면에서는 불리할 가능성 있음 |
| `aten::max_pool2d_with_indices.default` | `(values, indices)` tuple output인데 values만 써도 importer가 실패 | ResNet export 전에 `ConvMaxPool2d`: 9개 depthwise conv + `relu(a-b)+b` pairwise max | ResNet50, ResNet101 | ResNet maxpool 입력은 ReLU 이후라 CPU 검증 통과. native maxpool보다 op 수가 늘어 stem 성능은 불리할 수 있음 |

### 현재 상태

| 모델 | rewrite 검증 | RNGD compile 결과 |
|---|---:|---|
| ResNet50 | 통과 | `--split --image-size 128`에서는 18개 component EDF 모두 생성 성공. `image_size=32/64`는 layer4 feature map이 너무 작아져 실패 |
| ResNet101 | 통과 | backend kernelize 실패: `TensorOperation must not have non-tile operations` |
| EfficientNet-B7 | 통과 | native compile 300초 timeout |
| MobileNetV3-Large | 통과 | native compile 300초 timeout |
| ViT-B/16 | 통과 | full native compile이 길어서 이전에 timeout |
| MobileNetV2 | 통과 | `bench.py --fusion 4` (224, bf16) compile/실행 성공 |
| RegNetY-800MF | 통과 | `bench.py --fusion 4` (224, bf16) compile/실행 성공 |
| ConvNeXt-Tiny | 미실행 | `bench.py --fusion 4` lower 실패: `TensorOperation must not have non-tile operations` (ResNet101과 같은 에러) |

성능 영향은 op별 benchmark field로 별도 저장하지 않는다. 현재 저장되는 값은
`rewrite_summary.json`의 CPU 출력 동등성 검증값이며, 실제 runtime 성능은
`src/furiosa/profile_outputs/*/summary.json`과 `trace.json`에서 확인한다.

### Split CV Artifact

전체 ResNet50 graph compile이 layer3 이후에서 막히므로, CV는 LLM artifact
builder 대신 `furiosa.torch.compiler.compile()`을 component별로 반복 호출할 수
있다.

```bash
cd ~/Edge/OnEdgeX-Yonsei
/home/seungwon/miniconda3/envs/rngd/bin/python \
  src/furiosa/build_artifact.py \
  --type cv \
  --model resnet50 \
  --split \
  --image-size 128 \
  --output outputs/furiosa_artifacts/cv/resnet50_split_i128
```

저장 구조:

| 내용 | 위치 |
|---|---|
| split 전체 요약 | `outputs/furiosa_artifacts/cv/resnet50_split_i128/artifact.json` |
| component EDF | `outputs/furiosa_artifacts/cv/resnet50_split_i128/<component>/<component>.edf` |
| component 원본 graph | `outputs/furiosa_artifacts/cv/resnet50_split_i128/<component>/torch_export_graph_before.txt` |
| component rewrite 후 graph | `outputs/furiosa_artifacts/cv/resnet50_split_i128/<component>/torch_export_graph_after_decompose.txt` |

현재 `image_size=128` 관찰 결과:

| component | compile | 입력 shape | 비고 |
|---|---:|---|---|
| `stem` | OK | `[1,3,128,128]` | `ConvMaxPool2d` 적용 |
| `layer1_0` ~ `layer1_2` | OK | `[1,64/256,32,32]` | EDF 생성 |
| `layer2_0` ~ `layer2_3` | OK | `[1,256/512,32/16,32/16]` | EDF 생성 |
| `layer3_0` ~ `layer3_5` | OK | `[1,512,16,16]` 또는 `[1,1024,8,8]` | 3x3 conv output-channel split 적용 |
| `layer4_0` ~ `layer4_2` | OK | `[1,1024,8,8]` 또는 `[1,2048,4,4]` | 3x3 conv output-channel split 적용 |
| `head` | OK | `[1,2048,4,4]` | EDF 생성 |

`image_size=32` 관찰 결과:

| component | compile | 입력 shape | 비고 |
|---|---:|---|---|
| `stem` | OK | `[1,3,32,32]` | `ConvMaxPool2d` 적용 |
| `layer1_0` ~ `layer1_2` | OK | `[1,64/256,8,8]` | EDF 생성 |
| `layer2_0` ~ `layer2_3` | OK | `[1,256/512,8/4,8/4]` | EDF 생성 |
| `layer3_0` ~ `layer3_5` | OK | `[1,512,4,4]` 또는 `[1,1024,2,2]` | 3x3 conv output-channel split 적용 후 성공 |
| `layer4_0` ~ `layer4_2` | FAIL | `[1,1024,2,2]` 또는 `[1,2048,1,1]` | feature map이 너무 작아 backend tile lowering 실패 |
| `head` | OK | `[1,2048,1,1]` | EDF 생성 |

왜 실패하는가:

| 구분 | 설명 |
|---|---|
| frontend unsupported op 문제 | `aten::conv2d`, batch norm tuple, maxpool tuple 같은 PyTorch graph 문제. 이 단계는 local rewrite로 대부분 제거했다. |
| backend lower/codegen 문제 | PyTorch graph가 import된 뒤 compiler 내부 IR을 NPU tile command로 낮추는 단계에서 실패한다. `O858`, `O626`, `Cpu(... Lower ...)`는 원래 ATen op 이름이 아니라 compiler 내부에서 만들어진 operator/node다. |
| 현재 ResNet50 실패 지점 | `image_size=32/64`에서는 `layer4_*`가 실패한다. `image_size=128`에서는 뒤쪽 feature map이 `[1,2048,4,4]`까지 유지되어 component split compile이 모두 통과한다. |
| 작은 입력의 주의점 | `image_size`를 너무 줄이면 뒤쪽 stage가 `[1,1024,2,2]`, `[1,2048,1,1]`처럼 작아진다. NPU backend는 작은 tensor가 항상 쉬운 것이 아니며, tile로 나눌 수 없는 geometry가 되면 오히려 실패할 수 있다. |

성공/실패 graph 비교:

| component | ATen op 종류 | 결과 | 해석 |
|---|---|---:|---|
| `layer2_3` | `convolution`, `add`, `mul`, `sub`, `rsqrt`, `view`, `relu` | OK | 같은 ResNet bottleneck 패턴이 compile됨 |
| `layer3_1` | `convolution`, `add`, `mul`, `sub`, `rsqrt`, `view`, `relu` | FAIL | op 종류는 같지만 tensor shape가 달라 backend lower 실패 |
| `layer4_1` | `convolution`, `add`, `mul`, `sub`, `rsqrt`, `view`, `relu` | FAIL | `[1,2048,1,1]` 계열에서 `TensorOperation must not have non-tile operations` |

## Rewrites

### `aten::conv2d.default`

Where it appears:

- ResNet50
- ResNet101
- EfficientNet-B7
- MobileNetV3-Large
- ViT-B/16 patch embedding

Why it fails:

The installed SDK reports `aten::conv2d` as not supported/importable, while
`aten::convolution` is supported/importable.

Rewrite:

Use Furiosa's built-in decomposition pass:

```python
from furiosa.torch.export.passes import decompose

exported = decompose(exported)
```

Result:

```text
aten::conv2d.default
-> aten::convolution.default
```

Accuracy risk:

Low. This is the same convolution expressed with the lower-level ATen primitive.

### `aten::_native_batch_norm_legit_no_training.default`

Where it appears:

- ResNet50: 53 rewrites
- ResNet101: 104 rewrites
- EfficientNet-B7: 163 rewrites
- MobileNetV3-Large: 46 rewrites

Why it fails:

The op returns a tuple. Only output index `0` is used by the models, but the RNGD
importer fails on tuple-output access.

Rewrite:

Inference BatchNorm is expanded as:

```text
inv_std = rsqrt(running_var + eps)
scale = weight * inv_std
offset = bias - running_mean * scale
output = input * view(scale) + view(offset)
```

Supported/importable ops used:

```text
aten::add.Tensor
aten::rsqrt
aten::mul.Tensor
aten::sub.Tensor
aten::view
```

Accuracy risk:

Low for eval/inference BatchNorm. CPU verification currently reports exact or
near-exact output equivalence.

### `aten::var_mean.correction`

Where it appears:

- ViT-B/16 LayerNorm: 25 rewrites

Why it fails:

The op returns `(variance, mean)`. The RNGD importer fails on tuple-output access:

```text
Failed to get tensor uid: PyTorch { node: "var_mean", index: 0 }
```

Rewrite:

Only `correction=0` is rewritten:

```text
mean = mean(input, dim, keepdim=True)
diff = input - mean
variance = mean(diff * diff, dim, keepdim=True)
```

Supported/importable ops used:

```text
aten::mean.dim
aten::sub.Tensor
aten::mul.Tensor
```

Accuracy risk:

Low, but floating-point reduction order can differ in other shapes/dtypes.
CPU verification is mandatory.

### `aten::_scaled_dot_product_flash_attention_for_cpu.default`

Where it appears:

- ViT-B/16 self-attention: 12 rewrites

Why it fails:

The op is not supported/importable and returns a tuple. The importer fails on
tuple-output access:

```text
Failed to get tensor uid: PyTorch { node: "_scaled_dot_product_flash_attention_for_cpu", index: 0 }
```

Rewrite:

For the observed ViT eval graph with no mask/dropout:

```text
scores = bmm(q, transpose(k)) * (1 / sqrt(head_dim))
probs = softmax(scores, dim=-1)
context = bmm(probs, v)
```

The pass also rewrites the following layout pattern as one unit:

```text
flash_attention -> getitem(0) -> permute([2,0,1,3]) -> view([seq, hidden])
```

This avoids stride/layout differences from replacing a fused attention output
with a newly materialized tensor.

Supported/importable ops used:

```text
aten::clone
aten::view
aten::permute
aten::bmm
aten::mul.Tensor
aten::_softmax
```

Accuracy risk:

Medium. Mathematically equivalent for the observed no-mask/no-dropout ViT graph,
but fused attention can differ in precision/layout details. CPU verification is
mandatory. Current ViT-B/16 verification reports:

```text
max_abs_diff=0.0
max_rel_diff=0.0
allclose=True
```

### `aten::max_pool2d_with_indices.default`

Where it appears:

- ResNet50: 1 rewrite
- ResNet101: 1 rewrite

Why it fails:

The op returns `(values, indices)`. The models only use output index `0`, but the
RNGD importer fails on tuple-output access:

```text
Failed to get tensor uid: PyTorch { node: "max_pool2d_with_indices", index: 0 }
```

Rewrite:

For the observed ResNet pattern:

```text
kernel=3x3
stride=2x2
padding=1x1
dilation=1x1
ceil_mode=False
```

The model is patched before export. `nn.MaxPool2d` is replaced with
`ConvMaxPool2d`, which collects the 3x3 window using 9 depthwise convolutions and
reduces the values with:

```text
max(a, b) = relu(a - b) + b
```

This is used because slice/window/maximum graph rewrites still triggered RNGD
backend kernelize failures in this environment. `0` padding is valid for the
observed ResNet stem because the max-pool input is after ReLU, so values are
non-negative. CPU verification protects this assumption.

Supported/importable ops used:

```text
aten::convolution
aten::sub.Tensor
aten::relu
aten::add.Tensor
```

Accuracy risk:

Medium outside the observed ResNet pattern. If max-pool input can be negative,
zero padding is not equivalent to mathematical `-inf` padding. It also expands a
single maxpool into several conv/elementwise ops, so stem latency can be worse
than a native maxpool implementation. CPU verification will fail when the
rewrite is not equivalent for the tested input.

## Current Model Status

These are the latest observed results in this environment.

| model | rewrites verified | current compile result |
|---|---:|---|
| ResNet50 | yes | split compile at `image_size=128` succeeds for all 18 components; `image_size=32/64` still fails in `layer4_*` |
| ResNet101 | yes | fails in backend kernelize: `TensorOperation must not have non-tile operations` |
| EfficientNet-B7 | yes | native compile timed out at 300s after rewrites |
| MobileNetV3-Large | yes | native compile timed out at 300s after rewrites |
| ViT-B/16 | yes | verification passes; full native compile can be very long and previously timed out |

Important distinction:

```text
rewrite verified
```

means the Python graph transformation preserved CPU model output for the tested
input. It does not guarantee the native RNGD backend can codegen the rewritten
graph.

## LLM Models

The LLM entries use Furiosa-LLM `ArtifactBuilder` and are not rewritten by this
CV compatibility layer:

- `openai-community/gpt2`
- `Qwen/Qwen3-0.6B`
- `meta-llama/Llama-2-7b-hf`
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- `microsoft/phi-2`

For LLMs, the model artifact builder owns the graph partitioning and compiler
lowering path. The CV rewrite layer is not applied to these models.

| model/error | Furiosa-LLM status | notes |
|---|---|---|
| `openai-community/gpt2` | Not a direct Furiosa-LLM target | GPT-2 config uses GPT-2 field names and there is no matching optimized Furiosa model class/preset path. |
| `microsoft/phi-2` / `PhiForCausalLM` | Not a direct Furiosa-LLM target | The installed SDK has `Phi3ForCausalLM`, not `PhiForCausalLM`. |
| `meta-llama/Llama-2-7b-hf` | Supported family, needs dtype consistency | The wrapper sets `torch_dtype=bfloat16` by default so KV cache and activations both trace as BF16. |
| `Ray OutOfMemoryError` while building 59 buckets | Host-memory pressure from the full Furiosa bucket preset | The wrapper defaults to `--bucket-mode small` and injects minimal `prefill/decode/append/tokenwise` buckets. Use `--bucket-mode preset` only for a full preset build. |
| `No extend buckets ... Hang detected` | Missing extend bucket for runtime scheduling | Use an append bucket with `input_ids_size > 1`, for example `--append-bucket 1,128,64`. The default small bucket mode now does this. |
| `Hang detected` but no `No extend buckets` warning | Attention bucket q_len and tokenwise bucket q_len do not match | Rebuild with tokenwise buckets for every attention q_len. For the default small Llama smoke artifact that means `--tokenwise-seq-len 1 --tokenwise-seq-len 64 --tokenwise-seq-len 128`. |
| `bitsandbytes ... libnvJitLink.so.13` | Environment warning | Usually non-fatal unless a bitsandbytes quantized path is required. |
