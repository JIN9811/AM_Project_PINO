# R3: Mixed thermoelastic learned-basis PINO (3-output 열, 8-output 열탄성)

작성일은 2026-12-02입니다. 이 문서는 로드맵 R3(기존 Phase 7)에서 새로 만든 코드와 실제로 실행한 결과를 정리합니다. 기존 scalar 코드(`interface_basis_pino.py`, `benchmark_interface_pino.py`)는 수정하지 않았고, 새 코드는 두 파일을 import해서 씁니다.

## 1. 한눈에 보는 결론

- 3-output mixed thermal `[T, qx, qy]`와 8-output mixed thermoelastic `[T, qx, qy, ux, uy, sxx, syy, sxy]`를 모두 구현했고, 학습 없이 확인하는 단위 검증 74개를 통과했습니다.
- 독립 P1 FEM과 비교하면, 제안 방법(Low + learned basis, 고정 rank 4)은 계면 근방의 열유속 오차와 응력 오차를 ID와 OOD15의 모든 사례(각 8개)에서 Low와 High보다 줄였습니다. 평균으로는 계면 근방 열유속 오차가 ID에서 16.7%에서 4.6%로, 계면 근방 응력 오차가 12.8%에서 6.5%로 줄었습니다.
- 온도와 변위의 전역 오차는 보정으로 줄지 않았습니다. 이 오차는 base operator가 결정하며, High-mode base가 Low-mode base보다 정확합니다.
- 인수인계 문서가 열어 둔 질문인 "mixed 형식에서 lifting이 필요한가"에 대해서는, 이번 실험 범위에서는 필요하지 않다는 결과를 얻었습니다. 그래서 기본 설정을 lifting 없는 level 0으로 정했습니다(4절).
- seed가 하나이고 사례가 그룹마다 8개뿐이므로, 통계적으로 확정된 우수성은 아닙니다.

## 2. 파일

| 파일 | 역할 |
|---|---|
| `mixed_thermoelastic_pino.py` | mixed base operator, 계면 정합 lifting, hard-constrained learned basis, 1차 residual, bilevel 학습, online 계수 계산 |
| `benchmark_mixed_thermoelastic.py` | 독립 열탄성 FEM reference, Low/High/Lift/Proposed 비교, CSV와 그림 출력 |
| `test_mixed_thermoelastic.py` | 학습 없이 실행하는 단위 검증 (해석해, 미분, 계면 trace, 외부 BC, gradient) |
| `replot.py`, `paired.py` | 저장된 `per_case.csv`로 요약 그림을 다시 그리거나 사례별 짝 비교를 출력 |
| `results/` | 이번에 실행한 결과 (5절 표의 근거) |

설치는 기존과 같습니다: `pip install torch numpy scipy 'matplotlib>=3.9'`. 네 개의 `.py` 파일과 기존 scalar 코드 두 개를 같은 폴더에 두고 실행합니다.

## 3. 정식화

### 3.1 무차원화와 물성

길이는 L, 온도는 좌우 온도차, 열전도도는 k_m, 탄성계수는 E_m, 변위는 αΔT·L, 응력은 E_m·αΔT로 나눕니다. 그래서 무차원 문제에서는 k_m = E_m = 1, α = 1, T_ref = 0이 됩니다. 입력은 `a = [cx, cy, R, k_i/k_m, E_i/E_m]`이고 ν는 두 재료 모두 0.3입니다. 학습 범위는 기존과 같은 형상 범위에 k비와 E비를 각각 1~10에서 독립으로 log-uniform하게 뽑은 것입니다.

원 논문(arXiv:2302.04954v2)을 다시 확인한 결과는 다음과 같습니다.

- 논문의 구성식은 σ = C_plane-strain (ε − α(T−T₀) I)이고, 열변형에 2D 단위 텐서를 씁니다(Eq. 2~5). 이 관례를 `--convention paper2d`(기본값)로 구현했습니다. 이때 열응력 계수는 β = 2(λ+μ)α입니다.
- 물리적인 3D plane strain(ε_zz = 0)에서는 β = (3λ+2μ)α이고, `--convention 3d`로 고를 수 있습니다. ν가 균일하면 두 관례는 α를 (1+ν)배 한 것과 같으므로 면내 해는 α만 바꾸면 서로 일치합니다.
- 경계조건은 좌우에서 u_x = 0과 T = 1, 0이고, 상하에서 u_y = 0과 q_y = 0이며, 외부 traction은 0입니다. 따라서 네 변 모두에서 σ_xy = 0입니다.
- 논문 본문에는 α와 T₀의 수치, 그리고 원형 개재물의 중심과 반지름이 나오지 않습니다. 그래서 α = 1(두 재료 동일)과 T_ref = 0은 제가 정한 가정입니다. 선형 문제이므로 역학장은 α에 비례합니다.

### 3.2 1차 residual과 base

residual은 1차 미분만 씁니다. 열은 `[div q, (q + k∇T)/√k]`이고, 역학은 `[div σ, (σ − C:(ε − T I))/√E]`입니다(전단 성분에는 √2를 곱합니다). 구성식 행을 √k와 √E로 나눈 이유는 에너지 노름에 맞춘 first-order least squares(FOSLS) 형태로 만들기 위해서입니다.

base(`MixedPINO`)는 기존과 같은 FNO encoder와 연속 cosine decoder를 채널마다 씁니다. 외부 경계조건은 모든 모델에서 hard constraint입니다: T = 1−x + 4x(1−x)S, q_y = 4y(1−y)S, u_x = 4x(1−x)S, u_y = 4y(1−y)S, σ_xy = 16x(1−x)y(1−y)S. base는 FEM 데이터 없이 위 FOSLS residual만으로 학습합니다. 역학 base는 열 base를 고정한 뒤에 학습합니다(순차 학습, 일방향 연성).

### 3.3 Learned basis와 online 계산

열 basis와 역학 basis는 각각 고정 rank 4이며, 신경망 입력은 기존과 같이 계면 좌표 (n, z)뿐입니다. online에서는 열 계수 4개를 먼저 구하고, 보정된 온도를 넣어 역학 계수 4개를 구합니다. 계수 계산은 기존 `solve_coeff`(열 정규화, ridge 1e-4, float64 QR)를 그대로 씁니다. bilevel 학습도 기존과 같이 fit 점에서 계수를 구하고 독립된 query 점의 residual을 QR을 거쳐 역전파합니다. 미분은 forward-mode 자동미분으로 계산하며, 계면을 넘어서 미분하지 않습니다.

## 4. 계면 정합 수준 (`--level`)

mixed 형식에서는 매끄러운 base가 이미 [T] = 0, [q·n] = 0, [u] = 0, [σn] = 0을 만족합니다. 그러나 k와 E가 불연속이므로 계면에서 구성식을 양쪽 모두 만족할 수는 없습니다. 이 차이를 어디까지 구조로 강제할지를 네 단계로 구현해서 비교했습니다.

| level | 구조로 보장하는 것 | lifting |
|---|---|---|
| 0 (기본) | 공유 trace로 [T], [q·n], [u], [σn] = 0. q_t와 σ_tt는 양쪽이 독립 (인수인계 6.2절 template) | 없음 |
| 1 | level 0에 더해, 계면 양쪽에서 Fourier 법칙과 Hooke 법칙이 정확히 성립 | 구성식에 맞춘 lifting |
| 2 | level 1에 더해, 계면 양쪽에서 div q = 0과 div σ = 0도 성립 | 위와 같고 보존식 항 추가 |
| 3 | level 1과 같은 계면 조건. lifting이 발산을 전혀 만들지 않음 (열은 stream function, 응력은 Airy 함수). 열 basis도 발산이 0 | potential 기반 lifting |

같은 base를 쓰고 basis만 바꿔서 얻은 Proposed의 평균값입니다(8사례, 상대 L2 %).

| 지표 | level 0 | level 1 | level 2 | level 3 |
|---|---:|---:|---:|---:|
| ID 계면 근방 q (%) | 4.61 | 4.33 | 4.28 | 3.84 |
| OOD15 계면 근방 q (%) | 13.60 | 16.06 | 19.17 | 24.90 |
| ID 열 residual RMS | 0.085 | 0.268 | 0.293 | 0.078 |
| OOD15 열 residual RMS | 0.35 | 1.95 | 2.53 | 0.364 |
| 계면에서 Fourier 행의 최댓값 (ID) | 0.30 | 6e-7 | 5e-7 | 7e-7 |
| 열 basis 학습 시간 (s) | 118 | 193 | 509 | 1262 |
| ID 계면 근방 σ (%) | 6.46 | 6.41 | 실행 안 함 | 실행 안 함 |
| OOD15 계면 근방 σ (%) | 6.71 | 16.75 | 실행 안 함 | 실행 안 함 |

이 표에서 읽을 수 있는 내용은 다음과 같습니다.

- lifting은 계면에서 구성식을 정확히 맞추지만, 계면 주변 띠 안에서 큰 발산 residual을 만듭니다. level 1에서 Lift만 적용하면 열 residual이 0.226에서 1.26으로 커지고, basis 4개는 그 residual을 줄이는 데 대부분 쓰입니다.
- level 2는 level 1보다 나아지지 않았고 비용만 늘었습니다.
- level 3은 lifting이 만드는 발산을 없애서 residual이 level 0만큼 작아졌고 ID 열유속 오차가 가장 작았습니다. 그러나 OOD15에서는 가장 나빴고 학습 시간이 level 0의 약 11배였습니다. 역학 basis는 한 step에 약 7초가 걸려서 이번에는 학습하지 않았습니다.
- level 0은 가장 단순하고 빠르며 OOD15에서 가장 정확했습니다. 대신 계면에서 구성식이 hard constraint로 성립하지는 않습니다.

그래서 기본값을 level 0으로 정했습니다. 계면에서 구성식까지 정확히 맞춰야 하는 경우에는 `--level 1`을 쓰면 됩니다. 이 판단은 seed 하나의 결과에 근거하므로 R5의 ablation에서 다시 확인해야 합니다.

## 5. 실행한 결과 (level 0, seed 7)

설정은 base 3000 step, basis 1000 step, batch 8, 점 512개, modes 6/12, CPU 2 thread입니다. 시험 사례는 ID 8개와, 같은 형상에 k비와 E비를 모두 15로 둔 OOD15 8개입니다. 오차는 FEM 요소 중심에서 면적으로 가중한 상대 L2(%)이고, "계면 근방"은 |d| < 0.04입니다. Lift 열은 level 1 lifting만 적용한 값입니다.

### ID (학습 범위 안)

| 지표 | Low | High | Lift | Proposed |
|---|---:|---:|---:|---:|
| 전역 T (%) | 0.80 | 0.54 | 0.81 | 0.80 |
| 전역 q (%) | 6.70 | 5.77 | 4.31 | 3.38 |
| 계면 근방 q (%) | 16.73 | 14.40 | 8.46 | 4.61 |
| 전역 u (%) | 5.58 | 3.31 | 5.52 | 5.66 |
| 전역 σ (%) | 5.09 | 4.11 | 4.53 | 3.63 |
| 계면 근방 σ (%) | 12.77 | 11.19 | 10.35 | 6.46 |
| 열 residual RMS | 0.226 | 0.158 | 1.26 | 0.085 |
| 역학 residual RMS | 0.325 | 0.235 | 1.94 | 0.143 |
| 실수 환산 파라미터 수 | 501,728 | 1,994,720 | 501,728 | 509,832 |

### OOD15 (k비 = E비 = 15)

| 지표 | Low | High | Lift | Proposed |
|---|---:|---:|---:|---:|
| 전역 T (%) | 4.23 | 2.06 | 4.16 | 4.26 |
| 전역 q (%) | 14.30 | 13.78 | 13.08 | 8.96 |
| 계면 근방 q (%) | 30.74 | 28.05 | 27.51 | 13.60 |
| 전역 u (%) | 16.33 | 8.02 | 16.05 | 16.27 |
| 전역 σ (%) | 6.58 | 6.39 | 10.29 | 4.51 |
| 계면 근방 σ (%) | 16.37 | 14.78 | 29.32 | 6.71 |
| 열 residual RMS | 0.572 | 0.411 | 6.17 | 0.350 |
| 역학 residual RMS | 0.585 | 0.465 | 6.25 | 0.440 |

- 계면 근방 q와 계면 근방 σ에서 Proposed는 ID 8사례와 OOD15 8사례 모두에서 Low와 High보다 오차가 작았습니다. 평균 감소율은 계면 근방 q가 Low 대비 72%(ID)와 56%(OOD15)이고, 계면 근방 σ가 Low 대비 49%(ID)와 59%(OOD15)입니다.
- 계면 jump는 모든 모델에서 1e-6 이하이고, 외부 경계조건 오차는 0입니다. 다만 mixed 형식의 매끄러운 base도 jump 조건은 이미 만족하므로, 이 값만으로 정확도를 주장할 수는 없습니다.
- 전역 T와 전역 u는 Proposed가 Low와 사실상 같고 High보다 나쁩니다. OOD15의 전역 u 16%는 여전히 큽니다.
- 추가한 basis 파라미터는 8,104개로 Low의 1.6%이고, Proposed 전체는 High보다 74% 적습니다.

### 같은 학습량의 scalar 방법과 비교

기존 scalar 코드를 같은 학습량과 같은 사례(형상과 k비가 동일함을 확인)로 실행했습니다. 계면 근방 q 오차(%)는 다음과 같습니다.

| | Low | High | Lift | Proposed |
|---|---:|---:|---:|---:|
| scalar, ID | 40.23 | 29.65 | 34.26 | 6.83 |
| mixed, ID | 16.73 | 14.40 | 8.46 | 4.61 |
| scalar, OOD15 | 167.0 | 123.5 | 126.9 | 39.9 |
| mixed, OOD15 | 30.74 | 28.05 | 27.51 | 13.60 |

두 방법은 base의 학습 손실(에너지와 FOSLS)과 출력 수가 다르므로, 같은 조건의 엄밀한 비교는 아닙니다. 기존 60-step pilot 결과도 수정 없이 재현됨을 확인했습니다(`results/scalar_pilot_repro`).

## 6. 검증 내용

- **단위 검증**: `python test_mixed_thermoelastic.py`가 74개 항목을 측정값과 함께 출력합니다. 해석적 gradient와 forward-mode 미분이 autograd와 일치하는지, 균질 해석해(T = 1−x, q = (1,0), u_x = βx(1−x)/(2(λ+2μ)), σ_xx = −β/2)의 residual이 0인지, level별 계면 조건이 양쪽 trace에서 성립하는지, 외부 경계조건, residual의 affine 구조, bilevel gradient의 유한성을 확인합니다. 결과는 `results/unit_checks.txt`에 있습니다.
- **FEM reference**: 기존 열전도 FEM의 mesh를 그대로 쓰고 plane-strain 열탄성을 순차로 풉니다. 균질 해석해와 비교하면 가장 고운 mesh(약 11만 요소)에서 u 오차는 0.012%, σ 오차는 0.18%이고, mesh 간격을 반으로 줄일 때마다 u 오차는 4배, σ 오차는 2배씩 줄어서 P1 요소의 이론 차수와 맞습니다.
- **reference의 불확실성**: 시험 사례에서 반해상도 mesh와의 차이는 계면 근방 q가 최대 1.5%, 계면 근방 σ가 최대 1.4%입니다. 그러므로 오차 1~2% 수준의 차이는 reference로 구분할 수 없습니다. ID에서 k비가 1에 가까운 사례의 q 오차(약 1%)가 여기에 해당합니다.
- **재현성**: 최종 코드로 저장된 가중치를 다시 불러와 평가했을 때 `summary.csv`의 값이 같은지 확인했습니다(`results/full_L0`).

## 7. 실행 방법

```bash
# 단위 검증 (학습 없음, 약 1분)
python test_mixed_thermoelastic.py

# 3-output mixed thermal만
python benchmark_mixed_thermoelastic.py --stage thermal --base-steps 3000 --basis-steps 1000 --batch 8 --points 512 \
  --test-cases 8 --test-points 2048 --check-convergence --ood --output runs/thermal

# 8-output thermoelastic (이번 결과의 설정, CPU 2 thread에서 학습 약 12분과 평가 약 5분)
python benchmark_mixed_thermoelastic.py --stage full --base-steps 3000 --basis-steps 1000 --batch 8 --points 512 \
  --test-cases 8 --test-points 2048 --check-convergence --ood --verify-fem --output runs/full

# 저장된 가중치로 평가만 다시 실행
python benchmark_mixed_thermoelastic.py --stage full --load results/full_L0 --test-cases 8 --ood --output runs/retest
```

`--level 0|1|2|3`으로 계면 정합 수준을, `--convention paper2d|3d`로 열응력 관례를, `--seed`로 seed를 바꿉니다. `--train-only thermal_low,thermal_high`처럼 쓰면 지정한 네트워크만 학습하고 끝나므로 긴 학습을 나눠서 실행할 수 있습니다. 가중치는 architecture와 level이 같아야 불러올 수 있습니다.

출력은 `per_case.csv`(사례별 전체 지표), `summary.csv`(그룹별 평균과 표준편차), `reference_mesh.csv`, `reference_convergence.csv`, `metadata.json`, `training_history.png`, `fields_*.png`(FEM 색 범위로 그린 물리장), `error_*.png`(모델과 FEM의 차이), `summary_*.png`입니다. 성분별 오차 `*_sc`는 0에 가까운 성분(q_y, u_y, σ_xy)에서도 값이 안정되도록 해당 벡터나 텐서의 노름으로 나눈 값입니다.

## 8. 한계와 주의점

- 학습 seed가 하나이고 사례가 그룹마다 8개입니다. 사례 간 표준편차가 큽니다(예: ID 계면 근방 q의 Proposed 표준편차는 3.6%p).
- base의 FOSLS 손실은 3000 step에서 아직 흔들립니다. 전역 T와 u의 오차는 base 학습을 늘려야 줄어듭니다.
- residual이 작다고 해서 FEM 대비 오차가 작은 것은 아닙니다. level 1은 residual이 Low보다 크지만 열유속 오차는 Low보다 작았고, level 3은 OOD15에서 residual이 작지만 오차가 컸습니다.
- level 3의 역학 부분은 단위 검증만 통과했고 학습과 FEM 비교는 하지 않았습니다.
- 열과 역학의 계수는 순차로 각각 rank 4를 풉니다. 8개 장을 하나의 계수로 묶는 joint 방식은 시험하지 않았습니다.
- online 시간은 최적화하지 않은 1회 측정값이며, 시간 비교는 사용자 결정에 따라 뒤로 미뤘습니다. adaptive rank도 쓰지 않았습니다.
- FEM은 ADINA가 아니며, ADINA 원본 데이터와는 비교하지 않았습니다. 원 논문의 Geometry 1과 직접 비교하려면 개재물의 치수와 α, T₀를 확인해야 합니다.

## 9. 다음 단계 제안 (R4, R5)

1. seed를 3개 이상으로 늘리고 사례를 20개로 늘려서 level 0과 level 1의 차이가 유지되는지 확인합니다.
2. base 학습을 늘리거나 학습률 일정을 조정해서 전역 T와 u의 오차를 줄인 뒤에 보정 효과를 다시 측정합니다.
3. rank(2, 4, 8)와 near-band 폭, residual 행 가중치의 민감도를 조사합니다.
4. 원 논문 Geometry 1의 물성비(k비 = E비 = 1/0.3)와 팀의 ADINA 결과를 같은 형상에서 비교합니다.
5. 형상 OOD(반지름, 위치)와 E비만 바꾼 OOD를 추가합니다.
