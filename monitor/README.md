# PINO 학습 모니터

주소: http://127.0.0.1:8765

저장소 루트에서 `python monitor/server.py`로 실행하면 게시된 완료 결과를 보여줍니다. 새 실행을 관찰하려면 `python monitor/server.py --run runs/new_gpu_run --port 8766`처럼 실행하고 해당 포트의 주소를 엽니다. 이 모니터는 학습을 시작하거나 재시작하지 않습니다.

## 표시 기준

- 3초마다 현재 실행의 로컬 출력만 읽습니다. GPU 학습 코드를 수정하거나 모델을 추가로 실행하지 않습니다.
- 진행률 = 각 단계에서 확인된 반복 수의 합 / 140,000 × 100. Base 4개 × 30,000회 + basis 2개 × 10,000회입니다. 시간 진행률이나 수렴도는 아닙니다.
- 원본 코드가 20% 간격으로 로그를 출력하므로 진행 중에는 base 6,000회, basis 2,000회마다 수치와 loss 점이 추가됩니다. 첫 iteration도 기록됩니다. 로그의 빈 구간을 추정값으로 채우지 않습니다.
- 각 모델이 완료되면 `training_history.json`의 전체 iteration 이력을 읽습니다. 그래프는 최대 1,000개 실제 점을 구간별 극값 보존 방식으로 골라 표시하며 첫 점과 마지막 점을 보존합니다.
- 이동평균은 표시용 표본이 아니라 전체 원본 이력의 최근 250회 평균입니다. 최초 249회에는 그때까지의 기록을 사용합니다.
- Base 곡선은 FOSLS, basis 곡선은 query residual MSE입니다. Basis의 diversity 정규화 항은 이 query MSE 기록에 포함되지 않습니다. Loss는 FEM 상대오차와 다른 값입니다.
- log₁₀ 모드에서는 세로축 값이 1 낮아지면 loss가 10분의 1입니다. 선형 축으로 전환하거나 원 로스를 숨기고 이동평균만 볼 수 있습니다.
- 학습 예상 잔여 시간은 측정된 단계 속도를 외삽한 참고 범위(0.65–1.7배)입니다. 통계적 신뢰구간이 아니며 FEM 평가 시간은 제외합니다.
- 학습 100% 이후 CPU FEM 평가가 별도로 진행됩니다. 완료 표시는 기존 실행기의 `status.json`이 `completed`일 때만 사용합니다.
- 실행기 heartbeat가 90초 이상 지연되거나 프로세스가 사라지면 정상 실행으로 표시하지 않습니다. JSON 저장 도중에는 마지막 정상 기록을 보존합니다.

## 파일과 실행

`server.py`는 Python 표준 라이브러리만 사용합니다. `app/src/content/dashboard/`는 화면 소스이며 Data dashboard starter의 공개 컴포넌트를 사용합니다. 서버는 127.0.0.1에만 바인딩합니다.

```powershell
python -X utf8 monitor/server.py --port 8765
```

동일 포트에 이미 서버가 있으면 다른 포트를 사용합니다. 학습 코드와 학습 프로세스에는 영향을 주지 않습니다. 서버를 실행한 터미널을 닫으면 모니터가 종료됩니다.

테스트:

```powershell
python -X utf8 -m unittest discover -s monitor -p test_monitor.py -v
```

데이터 출처는 선택한 run 폴더의 `status.json`, `run_manifest.json`, `training_cuda.log`, `training_history.json`, `training_seconds.json`, 평가 단계의 `evaluation_cpu.log`입니다. 게시된 실행의 원본 로그는 `docs/logs/`에 텍스트로 보관합니다. 각 카드의 View data source에서 출처와 실제 표시 행을 확인할 수 있습니다. 페이지의 전체 loss 다운로드는 저장된 원본 JSON을 제공합니다.

내장 shell의 Updated 시각은 화면 빌드에 포함된 초기 스냅숏 시각입니다. 실제 모니터의 갱신 시각과 실행기 heartbeat는 본문 상단의 마지막 응답 / 학습 신호를 기준으로 확인합니다.
