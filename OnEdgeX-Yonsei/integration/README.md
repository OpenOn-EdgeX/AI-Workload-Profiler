# integration

연세대 OnEdge와 성균관대 SliceWise를 잇는 코드와 데이터.
연세대 몫 = 자원 요구량(그래프 분석) + 민감도(파티션별 성능), 성균관대 몫 = 파티셔닝 + 매핑.
둘 사이에 오가는 것은 명세 v5 의 **성균관대 1-1 계획안 요청**이다.

## 구성

| 경로 | 내용 |
|---|---|
| `schema/FIELDS.md` | 명세 v5 ↔ SliceWise 카탈로그 필드 대응, 확정이 필요한 항목 |
| `NAMING.md` | 이름 통일 기록 (변경 전 → 후) |
| `model_map.yaml` | OnEdge 모델 이름 <-> SliceWise 워크로드 이름 |
| `common.py` | 경로, YAML/JSON 입출력, 장치 정의 · model_map 읽기 |
| `devices/a100-40gb.yaml` | GPU 정의: SliceWise MIG 규칙 참조 |
| `profile_to_catalog.py` | 성균관대 1-1 요청 -> SliceWise 카탈로그 YAML |
| `check_catalog.py` | 변환 확인: 성능 필드가 SliceWise 원본 카탈로그와 같은지 |
| `plan_scenario.py` | SliceWise planner 실행 + 계획안 요약 (성균관대 기법, gurobipy 필요) |
| `samples/infer1/` | 추론1 샘플: 시나리오 2개 + `run.sh` |

성균관대 1-1 요청을 만드는 코드는 `src/profile_service/skku_request.py`
(그래프 분석 `graph_profile.py`, 파티션별 예측 `partition_predictions.py`).

## 실행 (추론1 샘플)

```bash
conda activate edge
bash integration/samples/infer1/run.sh
```

`run.sh` 순서:

1. `skku_request.py`: KETI 1-1 요청(resnet50 infer1) -> 성균관대 1-1 요청 `plan_request.json`
   - 배치마다 메모리: 연세대 그래프 분석 -> `required_memory_mb`, `fit_mem`
   - 파티션별 지연 · 처리량: SliceWise A100 실측 카탈로그 (`resnet50_image.yaml`)
2. `profile_to_catalog.py`: -> `resnet50_image.catalog.yaml`
3. `check_catalog.py`: 성능 필드(`mu`, `latencyMsP95`, `ttftMsP95`, `tpotMsP95`)가 원본과 같은지.
   메모리(`peakMemMb`, `fitMem`)만 연세대 값으로 바뀌어야 맞다.
4. `plan_scenario.py`: 재구성한 카탈로그 / SliceWise 원본 카탈로그로 각각 계획안 (성균관대 기법, gurobipy 필요).

파티션별 실측은 기존 SliceWise 가 저장소에 넣어 둔 A100 데이터 사용 (fp32).
