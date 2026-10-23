# resnet50-train

Food-101 로 resnet50 을 학습하는 워크로드 이미지. 정해진 step 수만큼 학습하고 종료한다.
진행 상황은 stdout 에 JSON 한 줄씩 출력한다.

- 이미지: `onedgex/resnet50-train:0.1`
- 베이스: `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime`
- 데이터: Food-101 학습 세트 (101 클래스, 75,750장). 이미지 안 `/data/food-101` 에 포함

## 요구 사항

- NVIDIA GPU 1개, 드라이버 570 이상
- Docker, NVIDIA Container Toolkit

## 빌드 및 전달 파일 만들기

빌드 중 Food-101 (약 5 GB) 을 내려받는다.

```bash
docker build -t onedgex/resnet50-train:0.1 .
docker save onedgex/resnet50-train:0.1 | gzip > resnet50-train_0.1.tar.gz
sha256sum resnet50-train_0.1.tar.gz > resnet50-train_0.1.tar.gz.sha256
```

## 이미지 불러오기

```bash
sha256sum -c resnet50-train_0.1.tar.gz.sha256
docker load -i resnet50-train_0.1.tar.gz
```

## 실행

```bash
docker run --rm --gpus all --shm-size=4g onedgex/resnet50-train:0.1 --max-steps 200
```

인자를 주지 않으면 `--max-steps 1000` 으로 실행한다. 마지막 줄이 `result` 이고 종료 코드가 0 이면 정상이다.

## 인자

| 인자 | 기본값 | 설명 |
|---|---|---|
| `--max-steps` | 1000 | 이 step 에 도달하면 종료 |
| `--batch-size` | 32 | 배치 크기 |
| `--precision` | fp16 | fp32, fp16, bf16 |
| `--ckpt-dir` | 없음 | 체크포인트 폴더. 지정하면 사용 |

환경변수 `WORKLOAD_ID` 를 주면 `start`, `result` 로그에 들어간다.

고정값: 입력 224×224, SGD (lr 0.1, momentum 0.9, weight decay 1e-4, cosine), 로그 20 step 마다,
체크포인트 200 step 마다, 데이터 로딩 프로세스 `min(8, CPU 수)`.

## 출력

| event | 필드 |
|---|---|
| `resume` | step |
| `start` | workloadId, device, dataset, trainSamples, numClasses, batchSize, imageSize, precision, maxSteps, startStep, workers, torch |
| `progress` | step, samples, loss, stepPerSec, samplesPerSec, gpuMemAllocatedMiB, gpuMemPeakMiB, elapsedSec |
| `checkpoint` | step, path |
| `preempted` | step |
| `result` | workloadId, steps, finalStep, elapsedSec, avgStepPerSec, avgSamplesPerSec, finalLoss, gpuMemPeakMiB, gpuMemReservedPeakMiB |
| `error` | message |

모든 줄에 `event`, `t` (UTC 시각) 가 있다.
`stepPerSec` 은 직전 `progress` 이후 구간 값이고, 첫 구간은 준비 과정 때문에 낮게 나올 수 있다.

## 체크포인트

`--ckpt-dir` 을 주면 200 step 마다, 그리고 종료 시 `last.pt` 를 저장한다.
같은 폴더로 다시 실행하면 저장된 step 부터 이어서 학습한다.

```bash
docker run --rm --gpus all --shm-size=4g -v "$PWD/ckpt:/ckpt" onedgex/resnet50-train:0.1 --ckpt-dir /ckpt
```

## 종료 코드

| 코드 | 의미 |
|---|---|
| 0 | `--max-steps` 도달 |
| 1 | GPU 없음, 또는 `/data` 에 Food-101 없음 |
| 143 | SIGTERM 을 받아 중단. `--ckpt-dir` 이 있으면 저장 후 종료 |

## 쿠버네티스

레지스트리 없이 쓰므로 GPU 노드마다 이미지를 넣는다.

```bash
gunzip -c resnet50-train_0.1.tar.gz | sudo ctr -n k8s.io images import -
kubectl apply -f job.yaml
kubectl logs -f job/train-resnet50
```

`job.yaml` 은 `imagePullPolicy: Never`, GPU 1개, `/dev/shm` 4 GiB, 체크포인트 `emptyDir` 이다.
파드가 바뀌어도 이어서 학습하려면 체크포인트 볼륨을 PVC 나 hostPath 로 바꾼다.

## 데이터셋 출처

Food-101: Bossard et al., ECCV 2014. https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/
