# 실행 및 재현 가이드

## 검증한 환경

Python 3.11.9, PyTorch 2.11.0+cu128, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2, RTX 3090(24 GB), Windows에서 실행했습니다. 학습만 CUDA를 사용하며 FEM 비교 평가는 CPU 2 threads로 수행합니다. `requirements.txt`는 실험 환경의 핵심 패키지 버전을 고정합니다.

## 실험 설정

`configs/gpu_10x.json`을 기준으로 `scripts/run_experiment.py`가 원본 학습기를 호출합니다. Base 30,000회, basis 10,000회 외에 modes 6/12, width 24, layers 3, rank 4, batch 8, collocation 512, 학습률 0.001, ridge 0.0001, diversity 0.001, level 0과 seed 7을 사용합니다. 학습률 일정과 optimizer는 원본 코드를 유지합니다.

학습은 초기화부터 시작했습니다. 이전 3,000/1,000회 모델에서 이어 학습한 결과가 아닙니다. Stage 끝에 네트워크별 가중치를 저장하며 중간 iteration checkpoint는 없습니다.

## 실행 명령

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

## 결과 확인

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
