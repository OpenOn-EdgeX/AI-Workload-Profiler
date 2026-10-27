# Furiosa Integration

This directory groups the repository's RNGD/Furiosa-specific code into three
entrypoints.

| path | role |
|---|---|
| `src/furiosa/build_artifact.py` | LLM: FXB via `fxb build` (SDK 2026.4). CV: EDF via `torch.export -> decompose -> rewrite -> compile` |
| `src/furiosa/profile.py` | Static profile without executing on RNGD (LLM part reads SDK ≤2026.3 legacy artifacts only) |
| `src/furiosa/trace.py` | Execute an artifact on RNGD and export trace/summary output (SDK ≤2026.3 legacy artifacts) |

Generated files live under:

| path | contents |
|---|---|
| `outputs/furiosa_artifacts/` | Built/materialized artifacts |
| `src/furiosa/profile_outputs/` | Runtime trace summaries and profiler output |

Examples:

```bash
python src/furiosa/build_artifact.py --type llm --model llama-3.2-1b --output outputs/furiosa_artifacts/llm/llama-3.2-1b --max-model-len 2048
python src/furiosa/build_artifact.py --type llm --model <furiosa FXB repo> --mode download    # fxb download -> FXB cache
python src/furiosa/build_artifact.py --type cv --model resnet50 --output outputs/furiosa_artifacts/cv/resnet50
python src/furiosa/build_artifact.py --type cv --model resnet50 --split --image-size 128 --output outputs/furiosa_artifacts/cv/resnet50_split_i128
```

For CV split builds, each compiled component gets its own EDF under
`<artifact>/<component>/<component>.edf`, and `<artifact>/artifact.json`
records which components compiled or failed.

LLM builds (SDK 2026.4): `build_artifact.py --type llm` makes `<output>/source/` (the HF checkout as
symlinks, plus the config / `lm_head` fixes from `fxb_compat.py`), runs `fxb build <output>/source
<output>/model.fxb` through `fxb_compat.py`, and records the checkpoint and chip count in
`fxb_source.json`. The FXB holds only kernels; `furiosa_llm.LLM(<output>/source, fxb=...)` reads
the weights from `source/`. The registry (`furiosa/kernels/<arch>/common/*.json`) has no entry for
the README sizes, so fxb falls back to the nearest entry and overlays part of our config on it;
`fxb_compat.py`'s header lists what breaks in that overlay and the fix for each. The legacy artifact
format (`artifact.json` + `binary_bundle.zip`) and its troubleshooting notes were for SDK ≤2026.3
and are in git history.

