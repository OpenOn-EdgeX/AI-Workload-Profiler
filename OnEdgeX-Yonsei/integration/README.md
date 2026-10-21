# integration

연세대 OnEdge와 성균관대 SliceWise를 잇는 코드와 데이터.

## 구성

| 경로 | 내용 |
|---|---|
| `schema/profile.schema.json` | 연세대 프로파일 형식 (JSON Schema) |
| `schema/FIELDS.md` | 필드 표, SliceWise 카탈로그 변환 규칙, 확정이 필요한 항목 |
| `model_map.yaml` | OnEdge 모델 이름 <-> SliceWise 워크로드 이름 |
| `common.py` | 경로, YAML/JSON 입출력, OnEdge 분석 호출 |
| `devices/a100-40gb.yaml` | GPU 정의: SliceWise MIG 규칙 참조 |
| `onedge_profile.py` | OnEdge 분석 + 파티션별 실측 -> 연세대 프로파일 |
| `profile_to_catalog.py` | 연세대 프로파일 -> SliceWise 카탈로그 YAML |
| `plan_scenario.py` | SliceWise planner 실행 + 계획안 요약 |
| `samples/infer1/` | 추론1 샘플: 시나리오 2개 + `run.sh` |

## 실행 (추론1 샘플)

```bash
pip install -r mig-gpu-provisioning/k8s-extension-go/planner-engine/requirements.txt
bash integration/samples/infer1/run.sh
```

`run.sh` 순서:

1. `onedge_profile.py`: resnet50 을 batch 1/4/16/32/64 로 분석 -> `profile_b*.json`
   - 메모리 · 연산량: OnEdge
   - 파티션별 지연 · 처리량: SliceWise A100 실측 카탈로그 (`resnet50_image.yaml`)
2. `profile_to_catalog.py`: -> `resnet50_image.catalog.yaml`
3. `plan_scenario.py`: 재구성한 카탈로그 / SliceWise 원본 카탈로그로 각각 계획안을 만든다.
   성능 값이 같으므로 두 계획안이 같아야 변환이 맞다.

파티션별 실측은 기존 SliceWise 가 저장소에 넣어 둔 A100 데이터 사용.
SliceWise 런타임이 fp32 로 측정했으므로 OnEdge 분석도 fp32 로 측정함.