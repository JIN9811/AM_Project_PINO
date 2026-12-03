# 실행 및 재현 가이드

## 검증한 환경

Python 3.11.9, PyTorch 2.11.0+cu128, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2, RTX 3090(24 GB), Windows에서 실행했습니다. 학습만 CUDA를 사용하며 FEM 비교 평가는 CPU 2 threads로 수행합니다. `requirements.txt`는 실험 환경의 핵심 패키지 버전을 고정합니다.

## Chapter 4 변분 보정: 최신 추가 실험

[변분법 보고서](VARIATIONAL_RITZ_KO.md)와 [실행 노트북](../notebooks/Variational_Ritz_PINO.ipynb)은 고정된 B 예측에 에너지 정류조건을 적용합니다. 추가 신경망 학습은 없으며, 입력마다 CPU에서 선형계를 풉니다. 새 24개 입력에서는 B와 D를 보정기 seed 7·17·27로 짝지어 비교합니다. 신경망 없는 변분해도 포함합니다.

```bash
python scripts/validate_variational_ritz.py
python experiments/variational_ritz/evaluate.py --output runs/my_ritz
python scripts/validate_variational_ritz.py runs/my_ritz
python experiments/variational_ritz/report.py
python -m pip install -r requirements-notebook.txt
python -m jupyterlab notebooks/Variational_Ritz_PINO.ipynb
```

평가 실행은 `runs/global_interface_fem_cache`에 FEM 참조 해를 생성·재사용합니다. 중단 후에는 `python experiments/variational_ritz/evaluate.py --output runs/my_ritz --resume`으로 완료된 사례를 검증하고 이어갑니다. 고정된 소스·가중치·설정이 달라지면 재개를 거부하므로 새 폴더를 사용하십시오. 게시 자료는 덮어쓰지 않습니다. 노트북은 게시 수치 검사와 별도의 새 입력에 대한 FEM 계산을 실제로 수행합니다.

적분·시험공간 민감도는 전체 평가 후 `python experiments/variational_ritz/sensitivity.py`로 다시 계산합니다. 이전에 쓰지 않은 입력의 적합성을 직접 확인하려면 노트북의 형상·물성과 좌표를 바꿔 실행할 수 있습니다.

## High 기반 전역·계면 보정 실험

첫 개선안의 비교는 [GLOBAL_INTERFACE_KO.md](GLOBAL_INTERFACE_KO.md)와 [Jupyter 노트북](../notebooks/Global_Interface_PINO.ipynb)에 있습니다. 기존 High 기본 가중치를 고정하고 A(국소), B(국소+전역), C(국소+전역+조건화)를 학습합니다. 보정기 seed 7, 17, 27마다 열·역학 각각 3,000 steps이며, 합계 54,000 steps입니다. 이 seed 반복은 기본 FNO 모델의 재학습을 포함하지 않습니다.

```bash
# 경계·계면 조건, 미분, QR gradient, 저장·복구 검증
python -m unittest discover -s tests -v

# 이미 게시된 전체 실험 수치의 무결성 검증
python scripts/validate_global_interface.py

# 새 보정기 학습과 독립 FEM 평가: 기존 결과는 덮어쓰지 않음
python experiments/global_interface/run.py --output runs/my_global_interface
python experiments/global_interface/evaluate.py --run runs/my_global_interface --output runs/my_global_interface/evaluation
python scripts/validate_global_interface.py runs/my_global_interface

# 이 실험 전용 진행률·loss 모니터
python experiments/global_interface/live.py --run runs/my_global_interface --port 8766

# 게시된 수치에서 보고서·그림 재생성
python experiments/global_interface/report.py

# 공통 색상·명칭으로 이전 기준 실험의 그림 재생성
python scripts/restyle_baseline_figures.py
python scripts/make_results.py

# 선택 사항: 노트북 실행 환경
python -m pip install -r requirements-notebook.txt
python -m jupyterlab notebooks/Global_Interface_PINO.ipynb
```

현재 그림의 모델 색과 명칭은 `scripts/plot_style.py`에서 관리합니다. `restyle_baseline_figures.py`는 기존 가중치와 원래 계수 추정 점으로 각 그룹 첫 사례를 다시 계산하고, 모든 장 지표가 원래 CSV와 일치하는지 검사한 뒤 `docs/figures/`에 그림을 저장합니다. 원래 수치와 보관 이미지는 변경하지 않습니다. 보고서 생성은 저장된 수치에서 수행되며 추가 학습을 실행하지 않습니다.

500 steps마다 가중치와 optimizer/RNG 상태를 저장하고, 고정된 독립 물리 검증 잔차가 가장 작은 가중치를 선택합니다. 시험 FEM 오차를 checkpoint 선택에 사용하지 않습니다. 게시된 결과에는 선택 가중치와 500-step 가중치가 모두 포함되며, 학습 재개용 optimizer 파일은 로컬 `runs/`에만 보관합니다. 새 학습을 재개하려면 같은 명령에 `--resume`을 추가하십시오. 설정·기본 가중치·모델 소스·실행 환경이 달라지면 재개를 거부합니다.

학습 상태가 `training_completed`여도 FEM 평가는 별도입니다. `evaluation/status.json`의 `completed`까지 확인해야 전체 비교가 끝난 것입니다. FEM 비교에는 기존 16개, 명시적 확장 11개, 새 ID/OOD 24개로 총 51개 입력이 포함됩니다. 전체 612개 사례·모델·seed 조합과 24,480개 성분별 직접 대입값을 보존합니다.

재현된 수치는 CUDA·패키지·하드웨어에 따라 조금 달라질 수 있습니다. 게시된 수치를 그대로 검증하는 작업과 새로 가중치를 학습하는 작업은 구분합니다. 수치 구현의 원래 실행 revision과 이후 저장·복구 강화 사항은 `results/global_interface/execution_revision.json`에 기록했습니다.

## 기존 R3 10배 학습 실험 설정

`configs/gpu_10x.json`을 기준으로 `scripts/run_experiment.py`가 원본 학습기를 호출합니다. Base 30,000회, basis 10,000회 외에 modes 6/12, width 24, layers 3, rank 4, batch 8, collocation 512, 학습률 0.001, ridge 0.0001, diversity 0.001, level 0과 seed 7을 사용합니다. 학습률 일정과 optimizer는 원본 코드를 유지합니다.

학습은 초기화부터 시작했습니다. 이전 3,000/1,000회 모델에서 이어 학습한 결과가 아닙니다. Stage 끝에 네트워크별 가중치를 저장하며 중간 iteration checkpoint는 없습니다.

## 기존 R3 실험 실행 명령

저장소 루트에서 실행합니다.

```bash
# 해석해·미분·계면·경계조건·기저 gradient 검증
python src/test_mixed_thermoelastic.py

# 저장된 가중치로 16개 FEM 사례 재평가
python scripts/run_experiment.py --mode evaluate --output runs/reevaluation

# CUDA로 새 학습 및 자동 CPU 평가
python scripts/run_experiment.py --output runs/new_gpu_run

# 모니터: 이미 8765를 사용하는 서비스가 있으면 다른 포트 지정
python monitor/server.py --run runs/new_gpu_run --port 8766

# 게시된 CSV·history·원본 소스 검증
python scripts/validate_results.py

# 문서의 loss 및 기준 실험 비교 그림 재생성
python scripts/make_results.py
```

`--output`은 존재하지 않는 폴더여야 합니다. 평가 모드는 6개 가중치가 없으면 중단하여 원본 코드의 자동 재학습 경로를 방지합니다. 새 실행 결과는 `runs/`에 생성되며 `.gitignore`에 의해 자동 업로드되지 않습니다. 게시된 완료 결과는 `results/gpu_10x/`에 따로 보존합니다.

## 기존 R3 실험 결과 확인

- `status.json`: 학습과 FEM 평가를 모두 마치면 `completed`.
- `training_history.json`: 140,000개 실제 iteration loss.
- `per_case.csv`: 16사례 × 4모델 = 64행.
- `summary.csv`: ID/OOD15 × 4모델 = 8행.
- `reference_convergence.csv`: 16사례의 반해상도 FEM 차이.
- `*.pt`: 6개 네트워크의 PyTorch state dictionary.
- `fields_*.png`, `error_*.png`: 현재 실험에서 직접 계산한 FEM/PINO 장과 차이.

저장된 모델의 재평가와 초기화부터의 재학습을 구분해야 합니다. 전자는 같은 가중치를 사용하지만 후자는 CUDA 난수·연산 구현·드라이버에 영향을 받으므로 비트 단위 동일 결과를 보장하지 않습니다. 단일 실행의 timing은 하드웨어 성능을 엄밀하게 비교하는 벤치마크가 아닙니다.

원본 `src/report_figures.py`는 과거 보고서 생성 코드이며 `results/full_L0` 등 과거 경로를 사용합니다. 이번 결과를 다시 그릴 때는 `scripts/make_results.py`와 `src/replot.py results/gpu_10x`를 사용합니다. 과거 보조 스크립트는 출처 보존을 위해 원문 그대로 둡니다.

## 새 입력과 위치의 검증

```bash
python scripts/check_extension.py --cases configs/extension_cases.json --output runs/my_extension_check
python scripts/validate_extension.py
python scripts/make_extension_report.py
```

첫 번째 명령은 최종 가중치를 고정하고 11개 명시적 입력에서 FEM을 다시 풉니다. 두 번째·세 번째 명령은 게시된 `results/extension_check/`를 검증하고 문서화합니다. 새 실행의 결과는 지정한 `runs/` 폴더에 별도로 저장됩니다. 원형 개재물은 단위 정사각형 안에 완전히 포함되어야 하고, 반지름과 물성은 양수여야 합니다.
