# 기준 실험: R3 학습량 확대 결과

추가 개선안의 비교와 해석은 [전체 영역·계면 보정 보고서](GLOBAL_INTERFACE_KO.md)에 있습니다. 이 문서는 그 이전 기준 실험을 보존합니다.

## 실행 완료 및 검증

실험은 2026-12-03T15:33:59+09:00에 시작하여 2026-12-03T16:52:02+09:00에 학습·평가를 모두 완료했습니다. 전체 경과 시간은 78.0분, 기록된 순수 학습 단계 합계는 75.2분입니다.

6개 가중치, 유한한 loss 140,000개, 사례·모델 조합 64개, 그룹 요약 8개와 FEM 격자 비교 16개를 확인했습니다. 요약 평균과 표준편차는 사례별 CSV에서 재계산하여 일치 여부를 검증합니다. 실행 명령은 `python scripts/validate_results.py`입니다.

## 최종 FEM 대비 오차

아래 표는 각각 8사례의 상대 오차 산술평균입니다. 모든 열의 단위는 %이며, 낮을수록 FEM 결과와 가깝습니다. 표준편차와 8개 출력 성분의 상세 지표는 원본 CSV에 보존했습니다.

### ID

| Field / region | Low (%) | High (%) | Lift (%) | Proposed (%) |
|---|---:|---:|---:|---:|
| Global T | 0.768 | 0.421 | 0.781 | 0.774 |
| Global q | 6.596 | 5.622 | 4.122 | 3.246 |
| Interface q | 16.603 | 14.294 | 8.038 | 4.215 |
| Global u | 6.004 | 3.206 | 5.963 | 6.029 |
| Global stress | 4.809 | 4.603 | 3.977 | 3.523 |
| Interface stress | 11.955 | 12.454 | 8.402 | 5.845 |

### OOD15

| Field / region | Low (%) | High (%) | Lift (%) | Proposed (%) |
|---|---:|---:|---:|---:|
| Global T | 3.885 | 2.046 | 3.823 | 3.915 |
| Global q | 14.296 | 14.599 | 13.704 | 8.589 |
| Interface q | 30.908 | 30.374 | 29.938 | 12.380 |
| Global u | 16.475 | 9.120 | 16.256 | 16.419 |
| Global stress | 8.872 | 9.646 | 9.586 | 7.843 |
| Interface stress | 19.393 | 23.741 | 22.701 | 13.869 |

## 기존 학습량 대비 변화

비교 대상은 두 실험의 Proposed 모델입니다. 기존 결과는 CPU 3,000/1,000회, 현재 결과는 GPU 30,000/10,000회입니다. **증가한 오차도 그대로 기재합니다.** 변화율의 음수는 감소, 양수는 증가이며 차이는 %p입니다.

| Group | Metric | Previous (%) | Current (%) | Change (%) | Difference (%p) |
|---|---|---:|---:|---:|---:|
| ID | Global T | 0.795 | 0.774 | -2.6 | -0.021 |
| ID | Global q | 3.376 | 3.246 | -3.8 | -0.130 |
| ID | Interface q | 4.608 | 4.215 | -8.5 | -0.394 |
| ID | Global u | 5.663 | 6.029 | +6.5 | +0.366 |
| ID | Global stress | 3.634 | 3.523 | -3.1 | -0.111 |
| ID | Interface stress | 6.460 | 5.845 | -9.5 | -0.615 |
| OOD15 | Global T | 4.265 | 3.915 | -8.2 | -0.349 |
| OOD15 | Global q | 8.956 | 8.589 | -4.1 | -0.367 |
| OOD15 | Interface q | 13.603 | 12.380 | -9.0 | -1.223 |
| OOD15 | Global u | 16.271 | 16.419 | +0.9 | +0.148 |
| OOD15 | Global stress | 4.511 | 7.843 | +73.9 | +3.332 |
| OOD15 | Interface stress | 6.714 | 13.869 | +106.6 | +7.155 |

두 CSV의 사례별 형상·물성 입력을 대조한 최대 절대 차이는 0입니다. 비교는 같은 사례 ID와 같은 지표로 수행합니다.

**오차가 감소한 항목:** ID Global T (-2.6%), ID Global q (-3.8%), ID Interface q (-8.5%), ID Global stress (-3.1%), ID Interface stress (-9.5%), OOD15 Global T (-8.2%), OOD15 Global q (-4.1%), OOD15 Interface q (-9.0%).

**오차가 증가한 항목:** ID Global u (+6.5%), OOD15 Global u (+0.9%), OOD15 Global stress (+73.9%), OOD15 Interface stress (+106.6%).

학습량과 장치·소프트웨어 환경이 동시에 바뀌었습니다. 따라서 위 차이를 학습량 증가만의 효과로 단정할 수 없습니다. 장시간 학습 자체가 모든 장의 FEM 오차 감소를 보장하지 않습니다.

![학습량 비교](figures/budget_comparison.png)

## 계면 보정의 효과

| Group | Metric | Low (%) | Proposed (%) | Reduction from Low (%) |
|---|---|---:|---:|---:|
| ID | Interface q | 16.603 | 4.215 | 74.6 |
| ID | Interface stress | 11.955 | 5.845 | 51.1 |
| OOD15 | Interface q | 30.908 | 12.380 | 59.9 |
| OOD15 | Interface stress | 19.393 | 13.869 | 28.5 |

## FEM reference의 해상도 민감도

이번 FEM은 사례당 111,356개 요소를 사용했습니다. 모델 오차와 별도로, 반해상도 FEM과 현재 FEM의 차이도 저장했습니다.

| Metric | Maximum over 16 cases (%) |
|---|---:|
| Global T | 0.003 |
| Global q | 0.733 |
| Interface q | 1.530 |
| Global u | 0.058 |
| Global stress | 0.656 |
| Interface stress | 1.443 |

이 차이는 수치 reference의 해상도 민감도이며, PINO 오차의 보장된 하한·상한 또는 통계적 신뢰구간은 아닙니다.

## 학습 이력과 비용

| Network | Iterations | Training (s) | Final recorded loss |
|---|---:|---:|---:|
| thermal_low | 30,000 | 299.31 | 0.0261842 |
| thermal_high | 30,000 | 328.81 | 0.0128323 |
| thermal_basis | 10,000 | 1076.10 | 0.0046099 |
| mech_low | 30,000 | 433.95 | 0.0295778 |
| mech_high | 30,000 | 439.04 | 0.0148563 |
| mech_basis | 10,000 | 1937.00 | 0.00236726 |

![실제 학습 loss](figures/training_curves.png)

색은 보정 방식과 기본모델에 공통으로 대응합니다. 흐린 선은 저장된 loss, 진한 선은 250회 이동평균입니다.

미니배치와 collocation 점이 달라지므로 loss는 단조 감소하지 않습니다. 마지막 iteration 값 하나를 최적 모델 선정 기준이나 FEM 오차의 대용 지표로 사용하지 않습니다. 이번 실행에는 validation 기반 best checkpoint 선택이 없으며 stage 마지막 가중치를 평가했습니다.

## 실제 물리장과 차이 그림

저장된 가중치와 원래 계수 추정 점으로 각 그룹 첫 사례를 다시 계산하고, 기존 CSV와 수치가 일치하는지 확인한 뒤 공통 색상으로 그렸습니다. 생성 코드는 `scripts/restyle_baseline_figures.py`이며, 원래 결과 파일은 보존했습니다. 물리장은 FEM의 범위, 차이는 0 중심의 공통 대칭 범위를 사용하며 백분위수 절단은 하지 않습니다. 전체 사례의 평가는 CSV에 있습니다.

### ID

![ID thermal fields](figures/baseline_fields_ID_thermal.png)

![ID mechanical fields](figures/baseline_fields_ID_mech.png)

![ID thermal differences](figures/baseline_error_ID_thermal.png)

![ID mechanical differences](figures/baseline_error_ID_mech.png)

### OOD15

![OOD15 thermal fields](figures/baseline_fields_OOD15_thermal.png)

![OOD15 mechanical fields](figures/baseline_fields_OOD15_mech.png)

![OOD15 thermal differences](figures/baseline_error_OOD15_thermal.png)

![OOD15 mechanical differences](figures/baseline_error_OOD15_mech.png)

## 해석 범위

본 결과는 단일 seed, ID/OOD15 각 8사례, 고정 rank 4 및 level 0 설정에 한정됩니다. 여러 seed에 대한 평균 성능, 형상 OOD 일반화, rank·loss 가중치 최적화, 원 논문 전 사례의 재현 성공을 입증하는 결과는 아닙니다. 다음 실험은 악화된 지표의 사례별 분포와 열/역학 residual 균형을 먼저 확인하고, seed 반복과 rank·sampling 민감도 분석으로 진행하는 것이 적합합니다.
