# AM Project · Mixed Thermoelastic PINO

**계면 불연속을 갖는 열탄성 문제를 FNO 기반 mixed PINO, 전역·계면 보정, 변분 에너지 보정으로 해석합니다.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![GPU](https://img.shields.io/badge/Training-RTX%203090-76B900)
![Checks](https://github.com/JIN9811/AM_Project_PINO/actions/workflows/verify.yml/badge.svg)

기존 PINN 재현 프로젝트에서 출발한 별도 실험으로, 사용자가 제공한 R3 구현을 기준으로 기본 모델 학습과 추가 보정 구조를 검증합니다. FEM은 독립 SciPy P1 해석기이며 평가에 사용합니다. 코드·자료의 출처와 원 논문과의 관계는 [출처 문서](docs/PROVENANCE.md)에 명시했습니다.

## 과제 제출 자료

초록·서론·고찰·결론을 갖춘 **한·영 논문형 보고서 각 21쪽**, **학회 발표용 PPT 각 21장**, **비전공자용 발표 원고 각 21쪽**을 제공합니다. **PPT의 모든 슬라이드 발표자 노트에 전체 원고를 넣었습니다.** 본문은 이전 No.3 보고서처럼 계산 조건·비교 지표·그림·수치표·해석의 흐름을 유지하면서, 연구 질문 → 대응 실험 → 관찰 → 다음 개선의 논리를 연결합니다. 학습 연장 전후, A·B·C, 새 입력 24개, 확장 입력 11개, 계면 함수 제거 및 기저 민감도를 실제 데이터로 비교합니다.

| 자료 | 한국어 | English |
|---|---|---|
| 보고서 | [Word](deliverables/reports/MAS560_Report_KO.docx) · [PDF](deliverables/reports/MAS560_Report_KO.pdf) | [Word](deliverables/reports/MAS560_Report_EN.docx) · [PDF](deliverables/reports/MAS560_Report_EN.pdf) |
| 발표자료 | [PowerPoint](deliverables/slides/MAS560_Conference_KO.pptx) | [PowerPoint](deliverables/slides/MAS560_Conference_EN.pptx) |
| 상세 발표 원고 | [Word](deliverables/scripts/MAS560_Speaker_Script_KO.docx) · [PDF](deliverables/scripts/MAS560_Speaker_Script_KO.pdf) | [Word](deliverables/scripts/MAS560_Speaker_Script_EN.docx) · [PDF](deliverables/scripts/MAS560_Speaker_Script_EN.pdf) |

수식은 LaTeX에서 생성한 편집 가능한 Office 수식입니다. PPT 차트·표와 Word 수식을 직접 편집할 수 있으며 머리말·꼬리말은 없습니다. [LaTeX·SVG·원자료·생성 코드](deliverables/README.md)를 함께 제공합니다.

<!-- VARIATIONAL_RITZ_START -->
## 두 번째 개선 · Chapter 4 변분법

**추가 학습 없이, 예측값에 에너지 정류조건을 적용하는 보정 D를 추가했습니다.** MAS560 실라버스의 10–11주차 변분법을 기존 무차원화와 연결하고, 직접 유도한 선형계로 온도·변위를 보정합니다. 열유속·응력은 구성식에서 계산합니다. 기존 B와 동일 입력·참조 FEM으로 비교한 결과입니다.

| 지표 | 범위 안 B (%) | 범위 안 D (%) | 물성비 15 B (%) | 물성비 15 D (%) |
|---|---:|---:|---:|---:|
| 온도 | 0.649 | 0.033 | 2.092 | 0.078 |
| 열유속 | 5.026 | 0.871 | 13.451 | 2.836 |
| 변위 | 2.156 | 0.205 | 5.387 | 0.443 |
| 응력 | 3.899 | 0.744 | 10.649 | 1.992 |
| 계면 주변 열유속 | 10.218 | 0.962 | 25.148 | 2.713 |
| 계면 주변 응력 | 9.146 | 1.197 | 24.593 | 3.355 |

새 입력은 범위 안 12개와 같은 형상의 물성비 15인 12개이며, B와 D는 보정기 seed 7·17·27의 평균입니다. 기존·확장 입력까지 합치면 **51개 입력, 351개 평가, 14,040개 직접 대입 성분값**입니다. 앞선 실험과 새 입력 난수 설정이 다르므로 보고서 간 평균을 직접 연결하지 않습니다.

**개선의 해석.** 기존 가중치는 고정되어 있습니다. 신경망 없는 변분해도 높은 정확도를 보여, 큰 개선의 상당 부분은 추가 물리 계산에서 옵니다. 신경망 기여 진폭, 대조군과의 차이, 실패했던 설정까지 보고서에 공개했습니다. 입력마다 선형계를 푸는 비용이 늘고, 법선 열유속·표면력 연속은 약형으로만 만족하므로 점별 계면 점프가 남습니다.

![Chapter 4 comparison](deliverables/figures/fresh_OOD15_KO.png)

[수학적 도출과 결과 해석](docs/VARIATIONAL_RITZ_KO.md) · [실행 결과를 포함한 노트북](notebooks/Variational_Ritz_PINO.ipynb) · [전체 비교값](results/variational_ritz/per_case.csv)

최신 제출 자료에서는 B는 청회색, D는 청록, 신경망 없는 변분해는 연갈색으로 구분합니다. 두 방법 모두 추론 단계의 에너지 계산이며 새 GPU 학습 결과가 아닙니다.
<!-- VARIATIONAL_RITZ_END -->

## 첫 개선 실험 · 전역·계면 보정

**첫 개선안은 계면에만 적용하던 보정을 영역 전체로 넓히는 것입니다.** 기존 모델은 두 재료가 만나는 경계 주변을 주로 수정했습니다. 더 많은 공간 성분을 쓰는 기본모델(High, 12모드)을 공통으로 사용하고, 경계에서 떨어진 곳의 온도·변위 오차도 수정하도록 확장했습니다.

A는 계면 보정만 적용한 비교 기준, B는 전체 영역 보정을 추가한 모델, C는 형상과 물성에 맞게 보정 모양도 바꾸는 모델입니다.

**온도·변위 오차는 줄었지만, 계면 열유속·응력 오차는 커졌습니다.** 새 제안을 실제로 학습한 뒤 기존 Proposed와 동일한 FEM·평가점에서 다시 비교했습니다.

| 구성 | A | B | C |
|---|---|---|---|
| 공통 기본모델 | 고정된 High | 고정된 High | 고정된 High |
| 보정 구조 | 계면 보정함수 4개 | 계면 4개 + 전체 영역 4개 | B와 같은 개수, 형상·물성 맞춤 |

보정 seed **7·17·27**, 각 모델·seed마다 열 3,000회 + 역학 3,000회로 **54,000개 학습 기록**을 저장했습니다. 기본 High는 공통이므로 전체 모델을 세 번 독립 재학습한 결과로 해석하지 않습니다. 검증 잔차로 체크포인트를 선택했으며 FEM 정답은 학습·선택에 사용하지 않았습니다.

아래는 새 시험 입력 **학습 범위 안(ID) 12개 + 범위 밖 물성(OOD15) 12개**의 결과입니다. OOD15는 물성비를 학습 상한 10보다 큰 15로 바꾼 경우입니다. C의 ±는 세 학습 초기값(seed)에서 얻은 사례 평균의 표준편차입니다. 전체 평가에는 기존·확장 사례도 포함되어 **51개 입력, 612개 사례·모델·seed 조합**이 있습니다.

| 지표 | 범위 안: 기존 (%) | 범위 안: 맞춤 보정 C (%) | 범위 밖: 기존 (%) | 범위 밖: 맞춤 보정 C (%) |
|---|---:|---:|---:|---:|
| 온도 | 0.90 | 0.48 ± 0.05 | 3.54 | 1.66 ± 0.23 |
| 열유속 | 4.23 | 4.42 ± 0.12 | 8.91 | 12.82 ± 0.33 |
| 변위 | 4.81 | 1.67 ± 0.08 | 15.15 | 6.15 ± 1.17 |
| 응력 | 2.90 | 3.47 ± 0.01 | 7.62 | 10.23 ± 0.28 |
| 계면 열유속 | 6.20 | 8.89 ± 0.08 | 13.74 | 24.43 ± 0.10 |
| 계면 응력 | 4.73 | 8.43 ± 0.07 | 13.16 | 24.09 ± 0.56 |

추가 보정 전 High와 비교하면 변위 오차는 ID 2.58% → 1.67%, OOD15 8.43% → 6.15%입니다. 같은 반복 횟수로 비교했으며, 모델 크기·시간까지 같은 실험은 아닙니다.

**결과의 해석.** A에서 B로 전체 영역 보정을 추가했을 때 변위 오차는 학습 범위 안에서 **31.3%**, 범위 밖에서 **23.0%** 줄었습니다. 경계에서 떨어진 곳까지 수정하는 방향이 변위 예측에 도움이 될 수 있음을 보여줍니다. 다만 보정함수 수도 늘었으므로 두 효과를 분리해 입증한 결과는 아닙니다.

C가 B에 더한 평균 변위 개선은 각각 **1.5%, 2.4%**로 작고, 범위 밖에서는 초기값에 따른 변동이 더 컸습니다. 이번 결과는 형상·물성 맞춤을 더 복잡하게 만드는 것보다, **전체 영역 보정의 이점을 유지하면서 계면 열유속·응력을 개선하는 것**이 다음 과제임을 시사합니다. 물리식의 어긋남(loss)을 줄이는 목표와 FEM 장 오차가 서로 다르다는 점이 가능한 설명이며, 원인을 분리하는 추가 실험이 필요합니다.

그림에서는 기존 계면 보정=회색, 기본모델=파랑, A=초록, B=주황, C=보라를 공통으로 사용합니다. 물리장에는 같은 연속 색상표를, FEM과의 차이에는 파랑(음수)–흰색(0)–빨강(양수)을 사용합니다.

![New holdout comparison](results/global_interface/figures/accuracy_new_OOD15.png)

[한국어 비교 보고서](docs/GLOBAL_INTERFACE_KO.md) · [실행 결과가 포함된 Jupyter 노트북](notebooks/Global_Interface_PINO.ipynb) · [전체 원자료](results/global_interface/evaluation/per_case.csv)

보고서에는 A·B·C 전체 결과, 8개 출력장, 공통 색 범위의 차이 그림, 학습 과정, 실제 좌표 대입값과 개선·악화 원인에 대한 해석 범위를 포함했습니다. 기존 원본 코드와 이전 결과는 보존했습니다.

## 기준 실험 · R3 학습량 확대

| 항목 | 값 |
|---|---|
| 예측장 | $T,q_x,q_y,u_x,u_y,\sigma_{xx},\sigma_{yy},\sigma_{xy}$ |
| Base operator | FNO encoder + continuous cosine decoder |
| 비교 모델 | Low / High / Lift / Proposed |
| 학습량 | Base 30,000회 × 4개 + basis 10,000회 × 2개 |
| 실행 | CUDA 학습 → CPU FEM 평가 |
| 평가 범위 | ID 8사례 + OOD15 8사례, seed 7 |
| 계면 기저 | 열·역학 각각 rank 4, level 0 |
| 보존 사항 | 원본 Python 소스 11개 SHA-256 일치 |

![Actual GPU training loss curves](docs/figures/training_curves.png)

실제 저장된 전체 loss와 최근 250회 이동평균입니다. Loss 감소는 FEM 오차 감소와 동의어가 아닙니다. 최종 수치와 개선·악화 항목은 [실험 결과](docs/RESULTS_KO.md)에 함께 기록했습니다.

![Baseline and extended-training comparison](docs/figures/budget_comparison.png)

이번 Proposed 결과에서 계면 열유속 오차는 ID **4.61% → 4.21%**, OOD15 **13.60% → 12.38%**로 감소했습니다. 반면 OOD15 계면 응력 오차는 **6.71% → 13.87%**로 증가했습니다. 장시간 학습의 효과가 모든 지표에서 동일하지 않았으며, 두 실험은 학습 장치·환경도 다릅니다.

## 빠른 시작

추가로 **새 위치·반지름·물성비 11조합**을 직접 입력해 세 모델을 33회 평가했습니다. 균질 해석해에 수치를 대입한 8개 장의 비교, 각 조합의 FEM 오차, 1,320개 성분값·차이를 [새 입력 검증 보고서](docs/EXTENSION_CHECK_KO.md)에 기록했습니다. 가중치를 재학습하지 않고 입력을 바꿔 계산할 수 있지만, 범위 밖 정확도는 입력에 따라 달라집니다.

Python 3.11 환경에서 저장소 루트를 작업 폴더로 사용합니다.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

GPU 재학습에는 CUDA 지원 PyTorch가 필요합니다. 이번 실험은 `torch 2.11.0+cu128`을 사용했습니다.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**추가 실험 확인 및 재현**

```bash
python scripts/validate_variational_ritz.py
python experiments/variational_ritz/evaluate.py --output runs/my_ritz
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/Variational_Ritz_PINO.ipynb

# 앞선 전역·계면 보정 실험
python scripts/validate_global_interface.py
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/Global_Interface_PINO.ipynb

# 새 폴더에 보정기를 재학습하고 FEM 비교
python experiments/global_interface/run.py --output runs/my_global_interface
python experiments/global_interface/evaluate.py --run runs/my_global_interface --output runs/my_global_interface/evaluation
```

**배포 결과 검증** — 재학습 없이, 표준 라이브러리만으로 확인합니다.

```bash
python scripts/validate_results.py
python scripts/validate_extension.py
python -m unittest discover -s monitor -p test_monitor.py
```

**저장된 6개 모델로 FEM 재평가** — CPU에서도 실행됩니다.

```bash
python scripts/run_experiment.py --mode evaluate --output runs/reevaluation
```

**동일 설정으로 GPU 재학습 및 평가** — 기존 결과를 덮어쓰지 않는 새 출력 폴더를 사용합니다.

```bash
python scripts/run_experiment.py --output runs/gpu_10x
```

명령만 확인하려면 `--dry-run`을 추가합니다. 수치 결과는 하드웨어·PyTorch 버전·난수 생성 장치에 따라 달라질 수 있습니다. 자세한 절차는 [재현 가이드](docs/REPRODUCING.md)를 참고하세요.

## 기준 실험 실행 흐름

```mermaid
flowchart LR
    A[Geometry and material ratios] --> B[Thermal base: Low / High]
    B --> C[Thermal learned basis]
    C --> D[Mechanical base: Low / High]
    D --> E[Mechanical learned basis]
    E --> F[CPU P1 FEM comparison]
    F --> G[Per-case CSV / field maps / summary]
```

## 저장소 구성

```text
src/                       원본 R3 수치해석·학습 코드 11개
configs/gpu_10x.json        기준 실험의 공통 설정
configs/global_interface.json  추가 보정 실험 설정
experiments/global_interface/  모델·학습·평가·보고서 생성
experiments/variational_ritz/   Chapter 4 에너지 보정·평가·민감도·보고서
results/variational_ritz/       계수·51개 입력 평가·출처 해시·그림
results/global_interface/     새 가중치·중간 checkpoint·원자료·그림
notebooks/                    실행 결과가 포함된 재현 노트북
scripts/                   실행·검증·결과 그림 생성
results/gpu_10x/           최종 모델 6개, loss, CSV, FEM 비교 그림
results/baseline_cpu/      이전 3,000/1,000회 CPU 기준 결과
docs/                      한국어 방법·결과·재현 문서
docs/archive/              공급된 R3 설명 원문
monitor/                   로컬 진행률·loss 대시보드
```

실시간 모니터는 `python monitor/server.py --run runs/gpu_10x --port 8765`로 시작하고 [localhost:8765](http://127.0.0.1:8765)를 엽니다. 기본 실행은 배포된 완료 결과를 보여줍니다. 다른 모니터가 이미 해당 포트를 사용하면 `--port 8766`처럼 바꾸세요.

## 읽을거리

- [Chapter 4 변분 보정 보고서](docs/VARIATIONAL_RITZ_KO.md)
- [변분 보정 실행 노트북](notebooks/Variational_Ritz_PINO.ipynb)
- [전역·계면 보정 비교 보고서](docs/GLOBAL_INTERFACE_KO.md)
- [Jupyter 재현 노트북](notebooks/Global_Interface_PINO.ipynb)
- [해석 방법과 지표 정의](docs/METHODS_KO.md)
- [최종 결과와 이전 학습량 비교](docs/RESULTS_KO.md)
- [실제 값 대입 및 새 위치·물성 검증](docs/EXTENSION_CHECK_KO.md)
- [환경·재현·검증 절차](docs/REPRODUCING.md)
- [코드·데이터 출처](docs/PROVENANCE.md)

기준 R3 실험은 단일 seed·각 그룹 8사례이며, 추가 보정 실험은 공통 High에 대한 보정 seed 3개·총 51개 입력입니다. 학습량뿐 아니라 CPU→CUDA 및 실행 환경이 바뀌었으므로, 이전 결과와의 차이를 학습량 하나의 인과 효과로 해석하지 않습니다. 독립 FEM도 유한한 격자 해상도를 가지며 수학적 참해와 동일하지 않습니다.
