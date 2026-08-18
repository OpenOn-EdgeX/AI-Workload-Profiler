# kuber_test

Llama2-7B를 GPU에서 돌리고, CV 10장 추론과 perf 측정을 같이 하는 실습 프로젝트입니다.

## 핵심 변경점

- LLM: `meta-llama/Llama-2-7b-chat-hf` (Hugging Face)
- 기본 배포: GPU 1개 요청, `replicas: 1`
- LLM 출력: `generated_words`, `generated_text` 중심
- perf: 파드 내부 gunicorn 프로세스들에 `perf stat` 측정

## 파일

- `app.py`: `/generate-llm`, `/infer-cv10`, `/perf`
- `k8s.yaml`: GPU 리소스 요청 + HF token env
- `k8s-rngd.yaml`: Furiosa RNGD 리소스 요청 + Furiosa-LLM artifact mount
- `Makefile`: 초기화/빌드/푸시/배포/요청/perf 자동화
- `scripts/pod_request.sh`: 파드 내부 요청 실행
- `scripts/pod_perf_request.sh`: 파드 내부 요청 + perf 측정

## 사전 조건

1. 노드에 NVIDIA GPU 및 k8s GPU 리소스(`nvidia.com/gpu`)가 잡혀 있어야 함
2. Hugging Face에서 Llama2 권한 승인 완료 계정 필요
3. HF 토큰 준비

GPU 리소스가 안 보이면 먼저:

```bash
make gpu-plugin-install
make gpu-plugin-status
```

## 0) kubeconfig

```bash
export KUBECONFIG=$HOME/.kube/config
echo 'export KUBECONFIG=$HOME/.kube/config' >> ~/.bashrc
source ~/.bashrc
```

## 1) HF 토큰 시크릿 생성

```bash
cd ~/EdgeAI/OnEdgeX-Yonsei/kuber_test
make hf-secret HF_TOKEN=hf_xxx
```

## 2) 완전 초기화 + 재배포

기본 이미지 태그: `seungwon12/k8s-demo:0.5`

```bash
make from-scratch
```

## 3) LLM 128 토큰 생성 (단어 출력)

```bash
make llm-128
```

확인 포인트:
- `generated_token_count: 128`
- `generated_words`
- `generated_text`

## 4) CV 이미지 10개 추론

```bash
make cv-10
```

파드 내부에서 샘플 이미지(`sample_00.png`...)를 생성/사용합니다.

## 5) perf 측정

호스트 커널 설정:

```bash
make perf-host-setup
```

LLM/CV 요청 구간 perf:

```bash
make perf-llm
make perf-cv
```

출력:
- `=== request_output ===` : 요청 결과(JSON)
- `=== perf_stat ===` : cycles/instructions/cache-misses/branch-misses

## 6) 상태 확인

```bash
make status
make logs
kubectl get pods -l app=k8s-demo -w
```

## 7) Furiosa-LLM/RNGD backend

기존 GPU backend는 그대로 두고, LLM만 Furiosa-LLM artifact로 바꿀 수 있습니다.

로컬 실행:

```bash
python -m pip install -r requirements-furiosa.txt

LLM_BACKEND=furiosa \
FURIOSA_LLM_ARTIFACT_PATH=/home/seungwon/furiosa_artifacts/llama31_8b_W4A16KV16 \
FURIOSA_LLM_DEVICES=npu:0 \
python app.py
```

Kubernetes 배포는 `k8s-rngd.yaml`을 사용합니다. 먼저 artifact가 hostPath에 있어야 합니다.

```bash
cd ~/Edge/OnEdgeX-Yonsei
conda activate rngd
python src/furiosa/build_artifact.py \
  --model furiosa-ai/Qwen2.5-0.5B-Instruct \
  --output outputs/furiosa_artifacts/llm/qwen2.5-0.5b-instruct

cd kuber_test
make build-furiosa
make push-furiosa
make deploy-furiosa
```

## 트러블슈팅

### Llama2 로드 실패

- 증상: `/generate-llm` 500
- 확인: 응답의 `error`, `hint`
- 조치:
  1. `make hf-secret HF_TOKEN=...`
  2. `kubectl rollout restart deployment/k8s-demo`

### Docker push 거절

```bash
sudo docker login -u seungwon12
make push
```

### GPU 스케줄링 실패

`Pending` + `Insufficient nvidia.com/gpu`면 GPU 여유가 부족합니다.
기본이 `replicas: 1`인 이유가 이 부분입니다.

만약 노드 capacity에 GPU가 아예 비어 있으면:
1. `make gpu-plugin-install`
2. `make gpu-plugin-status`
3. `make gpu-capacity` 결과가 `2`(또는 실제 GPU 개수)인지 확인
4. `kubectl rollout restart deployment/k8s-demo`
