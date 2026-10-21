# integration

연세대 OnEdge와 성균관대 SliceWise를 잇는 코드와 데이터.

## 구성

| 경로 | 내용 | 단계 |
|---|---|---|
| `schema/profile.schema.json` | 연세대 프로파일 형식 (JSON Schema) | 1 |
| `schema/FIELDS.md` | 필드 표, SliceWise 카탈로그 변환 규칙, 확정이 필요한 항목 | 1 |
| `model_map.yaml` | OnEdge 모델 이름 <-> SliceWise 워크로드 이름 | 1 |
| `onedge_profile.py` | OnEdge 분석 -> 연세대 프로파일 | 2 (예정) |
| `profile_to_catalog.py` | 연세대 프로파일 -> SliceWise 카탈로그 YAML | 2 (예정) |
| `samples/` | 기관별 샘플 제출용 (추론1) | 2 (예정) |

## 진행 상황

- [x] 0단계: SliceWise 를 `mig-gpu-provisioning/` 으로 가져옴
- [x] 1단계: 데이터 형식 초안 (`schema/`, `model_map.yaml`)
- [ ] 2단계: 추론1 샘플 1건 (프로파일 생성 + SliceWise 계획안 확인)
- [ ] 3단계: 공간 크기별 성능 예측 (RTX PRO 6000 MIG 실측 + 예측)
- [ ] 4단계: 학습 워크로드 · 간섭 분석 · 실측 보정
