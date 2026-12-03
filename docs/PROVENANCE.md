# 코드와 자료 출처

- 수치해석·학습 코드는 사용자가 제공한 `mixed_thermoelastic_R3.zip`에서 가져왔습니다. `src/`의 Python 파일 11개는 공급된 원문과 바이트 단위로 일치합니다. 해시는 [source_provenance.json](source_provenance.json)에 있습니다.
- 이 코드를 논문 원저자의 공식 GitHub 구현이라고 표기하지 않습니다. 원 논문 관련 정식화는 공급된 R3 코드·설명에 반영된 연구 배경이며, 현재 실험의 직접적인 재현 대상은 그 R3 구현입니다.
- `results/baseline_cpu/`는 공급된 아카이브의 `results/full_L0/`에서 가져온 이전 3,000/1,000회 결과입니다. 현재 실행에서 다시 학습한 기준 모델은 아닙니다.
- `results/gpu_10x/`는 2026-12-03 이 컴퓨터에서 초기화부터 수행한 30,000/10,000회 학습과 CPU FEM 평가 결과입니다. 실행 메타데이터의 개인 PC 경로는 저장소 상대 경로로 정리했으며 수치 배열·CSV·가중치를 수정하지 않았습니다.
- 결과 그림은 저장된 실험 데이터에서 생성했습니다. 논문 그림을 복사한 이미지가 아닙니다. `docs/figures/`의 생성 코드는 `scripts/make_results.py`입니다.
- `docs/archive/README_R3.md`는 공급된 이전 설명의 원문입니다. 최신 실행 결과는 `docs/RESULTS_KO.md`가 기준입니다.
- 진행률 모니터는 로컬 로그를 읽는 별도 코드이며 화면은 Data dashboard starter의 공개 컴포넌트로 작성했습니다. 복사된 공용 runtime과 authoring guide를 보존합니다.

원 논문 PDF, 개인 연구 메모 PDF, 원본 ZIP, 가상환경과 로컬 임시 파일은 이 저장소에 포함하지 않습니다.
