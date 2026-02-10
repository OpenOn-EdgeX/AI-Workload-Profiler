# ONNX C CLI (main.py Port)

`src/onnx/main.py`의 CLI 흐름과 HW 추천 로직을 C로 옮긴 버전입니다.

## 구성

- `main.c`
  - `main.py`와 유사한 인자 파싱/출력
  - diffusion 기본값 처리 로직 포함
  - HW 추천 출력 포함
- `hw_recommend.c`, `hw_recommend.h`
  - `src/onnx/hw_recommend.py` 계산식 C 이식
- `analysis_bridge.py`
  - ONNX 분석(`onnx_analyzer.py`) 호출 브리지
  - C에서 파싱 가능한 `key=value` 출력

## 빌드

```bash
cd /home/seungwon/EdgeAI/OnEdgeX-Yonsei/src/onnx_c
make
```

## 실행

```bash
./onnx_main_c -model_type cv -model_name resnet50
./onnx_main_c -model_type llm -model_name Qwen/Qwen3-0.6B -seq_len 512
./onnx_main_c -model_type diffusion -model_name ./path/to/unet.onnx -latent_height 128 -latent_width 128 -seq_len 77
./onnx_main_c -model_type llm -model_name Qwen/Qwen3-0.6B -seq_len 512 --dtype fp16
```

`analysis_bridge.py` 경로를 바꾸려면:

```bash
ONNXC_BRIDGE_PATH=/path/to/analysis_bridge.py ./onnx_main_c ...
```

기본 `python3` 대신 다른 Python(예: conda env)을 쓰려면:

```bash
ONNXC_PYTHON_BIN=/path/to/python ./onnx_main_c ...
```

## ONNX 저장 위치

Python/C 공통으로 ONNX 출력은 프로젝트 루트에 저장됩니다.

- 기본: `/home/seungwon/EdgeAI/OnEdgeX-Yonsei/onnx_models`
- 변경: `ONEDGEX_ONNX_MODELS_DIR=/custom/path`

## 참고

현재 속도 병목은 `onnx_analyzer.py` 분석/내보내기 단계입니다.
이 폴더는 우선 C 진입점/추천 로직을 이식한 것이고, 분석 코어는 브리지로 연결되어 있습니다.
