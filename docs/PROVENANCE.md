# 코드와 자료 출처

- 수치해석·학습 코드는 사용자가 제공한 `mixed_thermoelastic_R3.zip`에서 가져왔습니다. `src/`의 Python 파일 11개는 공급된 원문과 바이트 단위로 일치합니다. 해시는 [source_provenance.json](source_provenance.json)에 있습니다.
- 이 코드를 논문 원저자의 공식 GitHub 구현이라고 표기하지 않습니다. 원 논문 관련 정식화는 공급된 R3 코드·설명에 반영된 연구 배경이며, 현재 실험의 직접적인 재현 대상은 그 R3 구현입니다.
- `results/baseline_cpu/`는 공급된 아카이브의 `results/full_L0/`에서 가져온 이전 3,000/1,000회 결과입니다. 현재 실행에서 다시 학습한 기준 모델은 아닙니다.
- `results/gpu_10x/`는 2026-12-03 이 컴퓨터에서 초기화부터 수행한 30,000/10,000회 학습과 CPU FEM 평가 결과입니다. 실행 메타데이터의 개인 PC 경로는 저장소 상대 경로로 정리했으며 수치 배열·CSV·가중치를 수정하지 않았습니다.
- 결과 그림은 저장된 실험 데이터에서 생성했습니다. 논문 그림을 복사한 이미지가 아닙니다. 기준 실험의 학습·비교 그림은 `scripts/make_results.py`, 공통 색상의 물리장 그림은 `scripts/restyle_baseline_figures.py`가 생성합니다.
- `docs/archive/README_R3.md`는 공급된 이전 설명의 원문입니다. R3 10배 학습 결과는 `docs/RESULTS_KO.md`, 이후 전역·계면 보정 실험은 `docs/GLOBAL_INTERFACE_KO.md`에 구분합니다.
- 진행률 모니터는 로컬 로그를 읽는 별도 코드이며 화면은 Data dashboard starter의 공개 컴포넌트로 작성했습니다. 복사된 공용 runtime과 authoring guide를 보존합니다.

원 논문 PDF, 개인 연구 메모 PDF, 원본 ZIP, 가상환경과 로컬 임시 파일은 이 저장소에 포함하지 않습니다.

## High 기반 전역·계면 보정 실험

최신 추가 결과는 [Chapter 4 변분 보정 보고서](VARIATIONAL_RITZ_KO.md)에 분리했습니다. 아래는 그 전에 수행한 첫 개선 실험입니다.

- `experiments/global_interface/`는 이 프로젝트에서 추가한 구현입니다. 기존 `src/`와 이전 `results/`의 수치 파일은 수정하지 않았습니다. 실제 학습에 사용한 최초 revision은 새 결과 폴더의 `execution_revision.json`과 `implementation_sha256.json`에 기록합니다. 후속 runner 변경은 원자적 저장·재개 검증을 강화하며, 진행 중인 수치 학습 구현을 바꾸지 않았습니다.
- `results/global_interface/`에는 이 컴퓨터에서 학습한 18개 선택 가중치, 500-step 가중치, 54,000개 loss, 독립 검증 기록과 51개 입력의 FEM 비교가 있습니다. 세 seed는 보정기 초기화·샘플링의 반복이며 기본 High 가중치는 공통입니다. 원 논문 공식 구현이나 원 논문의 정량 결과라고 표기하지 않습니다.
- `evaluation/provenance.json`은 평가 소스·설정·가중치의 해시를 고정합니다. `packaged_evidence_sha256.json`은 로컬 실행에서 게시 폴더로 복사한 자료의 해시입니다. FEM 캐시와 optimizer/RNG 재개 파일은 게시하지 않습니다.
- 새 보고서의 그림은 `experiments/global_interface/report.py`가 실제 CSV·loss·장 배열에서 생성합니다. 논문 그림을 복사하지 않으며, 성능이 악화된 항목도 포함합니다. 이전 Proposed도 동일 평가점에서 다시 계산했으므로, 온라인 QR 계수의 차이로 이전 보고서의 평균과 소폭 다를 수 있습니다.
- `exploratory_fusion/`은 기존 개발 사례 16개에서만 시행한 추가 학습 없는 기저 조합 탐색입니다. `invariance_probe/`는 탄성계수 변화에 대한 열장 독립성 진단으로, FEM 오차와 다른 지표입니다. 둘 다 본 A/B/C 비교와 구분하며 새 홀드아웃으로 모델을 선택하지 않습니다.

## Chapter 4 변분 보정 실험

- 실라버스는 사용자가 제공한 MAS560 v10의 3·4·6쪽을 확인했습니다. Part I–II와 Part III 연결 및 자체 수학적 분석 요구에 맞춰 Chapter 4 변분법을 추가했습니다. 수업 자료 PDF는 게시하지 않습니다.
- 구현은 `experiments/variational_ritz/`에 있으며, 기존 B 가중치에 에너지 정류조건을 적용합니다. 원 논문 저자의 공식 코드나 새 FNO 학습 결과가 아닙니다. 이론적 연결과 참고 문헌은 [변분법 보고서](VARIATIONAL_RITZ_KO.md)에 명시했습니다.
- `results/variational_ritz/`는 실제 로컬 계산으로 얻은 계수·오차·좌표 대입값·장 배열입니다. `provenance.json`은 평가 코드·설정·기존 가중치·입력을 고정하고 `packaged_evidence_sha256.json`은 게시 원자료를 검증합니다. 새 가중치 파일은 만들지 않습니다.
- 새 24개 입력의 난수 설정은 202612032입니다. B와 D는 seed 7·17·27로 짝지어 비교하고, 기존 Proposed와 C는 seed 7, 신경망 없는 대조군은 결정론적 계산입니다. 개발 중 실패한 설정, 계면 점프 및 자연 경계조건 잔차도 보존합니다.
- 새 그림은 `experiments/variational_ritz/report.py`가 해당 원자료에서 생성하며, 논문 그림을 가져오지 않았습니다. FEM은 기존 독립 SciPy P1 해석기로 계산한 평가 기준입니다. 보정 계수 계산에는 FEM 값이 사용되지 않습니다.
- 전체 계산의 고정 revision은 bcdcad5입니다. 이후 한쪽 계면 미분의 분기 일치를 수정하고 계면 진단만 갱신했습니다. `diagnostic_refresh/`는 수정 전 소스·CSV, 정확한 소스 변경, 전후 진단, 변하지 않은 수치 자료의 해시를 보존합니다. 검증기는 이 제한된 변경만 인정하며, 전체 FEM 오차를 새 소스로 다시 계산했다고 표시하지 않습니다. 민감도 계산은 수정 후 코드로 다시 수행했습니다.
- 이어서 중심점의 극좌표 미분 예외를 수정했습니다. `center_correction/`는 이전 소스·정확한 변경과 모든 기존 평가 위치가 수정 영역 밖이라는 검사를 보존합니다. 기존 계수·장·오차·시간 기록은 유지하며, 새 노트북에서는 수정된 코드로 중심점을 포함한 별도 형상·물성을 실제 계산했습니다.

## 그림의 표현 통일

현재 문서·노트북·추가 실험 화면은 `scripts/plot_style.py`의 모델별 색과 명칭을 공유합니다. 물리장 색상표는 turbo, 부호가 있는 차이는 RdBu_r로 통일하며, 한 그림의 같은 물리량은 공통 범위를 사용합니다. 원래 `results/gpu_10x/` 이미지는 보존하고, 현재 기준 보고서에는 `scripts/restyle_baseline_figures.py`로 다시 그린 `docs/figures/baseline_*`를 사용합니다. 원래 가중치·계수 추정 점으로 다시 계산한 장 지표와 기존 CSV의 일치를 검증했으며, `docs/figures/style_provenance.json`에 차이를 기록합니다. 차이 그림은 새 보고서와 같이 전체 대칭 범위를 사용하므로, 기존 이미지의 99백분위수 절단에 비해 큰 차이도 그대로 표시됩니다.
