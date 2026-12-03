# 해석 방법과 평가 지표

## 문제와 모델

단위 정사각형 내부의 원형 개재물을 대상으로 정상 열전도와 일방향 연성 열탄성을 계산합니다. 입력은 개재물 중심 $(c_x,c_y)$, 반지름 $R$, 열전도도비 $k_i/k_m$, 탄성계수비 $E_i/E_m$입니다. 출력 순서는 다음과 같습니다.

$$
\mathbf y=[T,q_x,q_y,u_x,u_y,\sigma_{xx},\sigma_{yy},\sigma_{xy}].
$$

이 저장소의 장은 무차원 값입니다. $k_m=E_m=1$, $\alpha=1$, $T_{\mathrm{ref}}=0$, $\nu=0.3$을 사용합니다. `paper2d` 관례는 평면변형률 탄성행렬에 2차원 등방 열변형률을 적용합니다. $\beta=2(\lambda+\mu)\alpha$이며, 3차원 평면변형률의 $\beta=(3\lambda+2\mu)\alpha$와 구분합니다.

좌우에서 $T=1,0$과 $u_x=0$, 상하에서 $q_y=0$과 $u_y=0$, 외곽에서 $\sigma_{xy}=0$을 만족하도록 출력에 hard constraint를 적용합니다. 모든 외곽의 법선 응력을 0으로 두는 조건은 아닙니다.

## 학습과 계면 보정

Base 모델은 FNO encoder와 연속 cosine decoder를 사용합니다. 열 base를 먼저 학습한 뒤 고정하고, 그 온도를 이용해 역학 base를 학습합니다. Base의 목적함수는 1차 미분으로 구성한 FOSLS residual입니다.

$$
\mathbf r_T=\left[\nabla\cdot\mathbf q,\;\frac{\mathbf q+k\nabla T}{\sqrt{k}}\right],\qquad
\mathbf r_u=\left[\nabla\cdot\boldsymbol\sigma,\;\frac{\boldsymbol\sigma-\mathsf C:(\boldsymbol\varepsilon-T\mathbf I)}{\sqrt{E}}\right].
$$

역학 residual의 전단 구성식 행에는 원본 코드의 $\sqrt{2}$ 가중이 적용됩니다. 이 residual 가중과 아래 평가용 응력 벡터 노름을 혼동하지 않습니다.

열·역학 보정 기저는 각각 rank 4입니다. Fit 점에서 ridge가 포함된 선형 최소제곱 문제를 QR로 풀고, 독립 query 점에서 residual을 평가하여 기저를 학습합니다. Basis 학습의 총 목적함수는 query MSE에 diversity 항을 더한 값입니다. 저장된 basis loss 곡선에는 query MSE가 기록되며 diversity 항은 포함되지 않습니다.

Level 0은 온도·변위와 법선 열유속·traction의 계면 연속성을 유지하고, 접선 열유속과 접선 응력의 불연속 표현을 허용합니다. 계면의 모든 구성식을 hard constraint로 만족시키는 설정은 아닙니다.

| 모델 | 구성 |
|---|---|
| Low | modes 6 base |
| High | modes 12 base |
| Lift | Low + level 1 구성식 lifting, 학습된 기저 없음 |
| Proposed | Low + level 0 학습 기저, 물리별 rank 4 |

추가 실험은 위 기본 모델을 다시 학습하지 않고, 저장된 High를 공통 기준으로 사용합니다. A는 local rank 4, B와 C는 local rank 4 + global rank 4입니다. C의 기저에는 중심·반지름·로그 물성비를 추가로 입력합니다. 매끄러운 전역 보정은 외부 경계조건과 계면 연속성을 유지하도록 구성합니다. A→B 비교에는 표현 범위와 기저 차원 증가가 함께 포함되므로, 전역 보정만의 독립적인 인과 효과로 해석하지 않습니다. 식·설정·실측 결과는 [전역·계면 보정 보고서](GLOBAL_INTERFACE_KO.md)에 분리했습니다.

## 평가와 FEM

최신 추가 실험 D는 Chapter 4 변분법으로 B의 온도·변위를 보정합니다. 에너지 정류조건에서 두 선형계를 구하고 구성식으로 열유속 2성분과 응력 3성분을 회복합니다. 신경망 가중치는 고정되며, 214개 온도 계수와 427개 역학 계수를 입력마다 계산합니다. 본질 경계조건과 온도·변위 연속성은 유지하지만 법선 열유속·표면력 연속성은 약형 조건입니다. 유도, 선택 근거, 신경망 없는 대조군과 전달조건의 잔여 점프는 [변분법 보고서](VARIATIONAL_RITZ_KO.md)에 기록합니다.

학습은 FEM 정답 없이 수행합니다. 평가에서는 독립 SciPy P1 FEM을 열전도 → 열탄성 순서로 풀고, FEM 요소 중심에서 장을 비교합니다. 이 프로젝트는 FEniCS 또는 ADINA 실행 결과를 사용하지 않습니다. FEM 설정은 각도 384, 내부 반경 48, 외부 반경 96 분할이며, Cartesian $100\times100$ 또는 $200\times200$ 격자와 다릅니다. 실제 요소·절점 수는 `reference_mesh.csv`에 기록됩니다.

기존 실험의 ID는 학습 물성비 범위 1–10의 8사례입니다. OOD15는 같은 형상 8개에 열전도도비와 탄성계수비를 모두 15로 설정합니다. 추가 보정 실험은 이 16사례 외에 11개 명시적 확장 사례와 새 ID 12개·새 OOD15 12개를 평가합니다. `near`는 원형 계면까지의 부호 거리 $d$에 대해 $|d|<0.04$인 영역입니다. 다각형 FEM의 재료 분류가 원형의 분류와 다른 요소는 평가에서 제외하며 제외 면적을 기록합니다. 기존 실험의 격자 정보는 `reference_mesh.csv`, 새 보정 실험의 요소 수와 반해상도 비교 정보는 해당 `evaluation/reference_convergence.csv`에 있습니다.

## 상대 오차

평가 영역 $\mathcal S$에서 FEM 요소 면적 $A_e$를 가중치로 사용합니다.

$$
e_g(\%)=100\sqrt{\frac{\sum_{e\in\mathcal S}A_e\lVert\widehat{\mathbf y}_{g,e}-\mathbf y^{\mathrm{FEM}}_{g,e}\rVert_2^2}{\sum_{e\in\mathcal S}A_e\lVert\mathbf y^{\mathrm{FEM}}_{g,e}\rVert_2^2}}.
$$

그룹은 $T$, $(q_x,q_y)$, $(u_x,u_y)$, $(\sigma_{xx},\sigma_{yy},\sigma_{xy})$입니다. 응력 평가는 마지막 3성분의 유클리드 노름이며 전단을 두 번 세는 텐서 Frobenius 노름이 아닙니다. `*_sc` 성분별 지표는 분자에 해당 성분만, 분모에는 소속 그룹의 노름을 사용합니다. 작은 $q_y,u_y,\sigma_{xy}$에 자기 성분의 거의 0인 분모를 쓰는 상대오차와 다릅니다.

CSV의 오차는 비율로 저장되며 문서·비교 그림에서는 100을 곱해 %로 표시합니다. 비율이 1을 넘는 경우도 그대로 보존합니다. 기존 실험의 그룹 요약은 8사례 오차의 산술평균이고 표준편차는 `ddof=1`입니다. 새 보정 실험은 각 집합의 사례 평균을 먼저 계산한 뒤 보정 seed 간 평균·표준편차를 구합니다. 사례 표준편차와 seed 평균의 표준편차는 별도 컬럼에 기록합니다. 서로 다른 모든 요소를 한꺼번에 합산한 pooled 오차가 아닙니다.

기준 실험 대비 변화는 $100(e_{\mathrm{new}}/e_{\mathrm{base}}-1)$로 계산합니다. 음수는 오차 감소, 양수는 오차 증가입니다. 오차의 차이 $100(e_{\mathrm{new}}-e_{\mathrm{base}})$는 퍼센트포인트(%p)로 따로 표시합니다. 높은 오차나 악화된 항목도 제외하지 않습니다.

반해상도 FEM과의 차이는 reference 민감도를 보여줍니다. 이를 PINO 오차의 엄밀한 신뢰구간 또는 참해 오차의 상한으로 해석하지 않습니다.

변분 보정 보고서의 **오차 감소율**은 $100(1-e_D/e_B)$로 정의하므로 양수일 때 개선입니다. 이는 위의 오차 변화율과 부호가 반대입니다. 새 시험집합은 앞선 보고서와 다른 난수 설정 202612032로 생성했고, 각 보고서 내부에서 동일 입력·참조 FEM으로 비교합니다. 서로 다른 보고서의 집합 평균을 직접 연결해 개선율을 계산하지 않습니다.
