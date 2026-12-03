# AM Project · Mixed Thermoelastic PINO

**계면 불연속을 갖는 열탄성 문제를 FNO 기반 mixed PINO와 학습된 계면 기저로 해석합니다.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![GPU](https://img.shields.io/badge/Training-RTX%203090-76B900)
![Checks](https://github.com/JIN9811/AM_Project_PINO/actions/workflows/verify.yml/badge.svg)

기존 PINN 재현 프로젝트에서 출발한 별도 실험입니다. 원 논문의 수치를 그대로 재현했다는 주장이 아니라, **공급된 R3 코드의 구조를 유지하고 학습량을 10배 늘린 실제 GPU 실험**을 기록합니다. FEM은 이 프로젝트에 구현된 SciPy 기반 독립 P1 해석기이며, 학습 목표값으로 사용하지 않고 평가에만 사용합니다.

## 이번 실험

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

## 실행 흐름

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
configs/gpu_10x.json        이번 실험의 공통 설정
scripts/                   실행·검증·결과 그림 생성
results/gpu_10x/           최종 모델 6개, loss, CSV, FEM 비교 그림
results/baseline_cpu/      이전 3,000/1,000회 CPU 기준 결과
docs/                      한국어 방법·결과·재현 문서
docs/archive/              공급된 R3 설명 원문
monitor/                   로컬 진행률·loss 대시보드
```

실시간 모니터는 `python monitor/server.py --run runs/gpu_10x --port 8765`로 시작하고 [localhost:8765](http://127.0.0.1:8765)를 엽니다. 기본 실행은 배포된 완료 결과를 보여줍니다. 다른 모니터가 이미 해당 포트를 사용하면 `--port 8766`처럼 바꾸세요.

## 읽을거리

- [해석 방법과 지표 정의](docs/METHODS_KO.md)
- [최종 결과와 이전 학습량 비교](docs/RESULTS_KO.md)
- [실제 값 대입 및 새 위치·물성 검증](docs/EXTENSION_CHECK_KO.md)
- [환경·재현·검증 절차](docs/REPRODUCING.md)
- [코드·데이터 출처](docs/PROVENANCE.md)

단일 seed·각 그룹 8사례의 결과입니다. 학습량뿐 아니라 CPU→CUDA 및 실행 환경이 바뀌었으므로, 이전 결과와의 차이를 학습량 하나의 인과 효과로 해석하지 않습니다. 독립 FEM도 유한한 격자 해상도를 가지며 수학적 참해와 동일하지 않습니다.
