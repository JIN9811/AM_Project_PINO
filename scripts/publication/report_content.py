"""Parallel Korean and English academic manuscripts; tables use evidence.json."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
E=json.loads((ROOT/'deliverables/data/evidence.json').read_text(encoding='utf-8'))

TITLE={'KO':'이종 열탄성 문제를 위한\n물리 정보 신경 연산자와 변분 보정',
       'EN':'Physics Informed Neural Operators with Variational Correction for Heterogeneous Thermoelasticity'}
SUB={'KO':'MAS560 종합 프로젝트 보고서', 'EN':'MAS560 Course Project Report'}
NAMES={'KO':['온도','열유속','변위','응력','계면 열유속','계면 응력'],
       'EN':['Temperature','Heat flux','Displacement','Stress','Near flux','Near stress']}
REFERENCES=[
 '[1] Harandi, A., Moeineddin, A., Kaliske, M., Reese, S., and Rezaei, S. Mixed formulation of physics-informed neural networks for thermo-mechanically coupled systems and heterogeneous domains. International Journal for Numerical Methods in Engineering, online 2023. https://doi.org/10.1002/nme.7388',
 '[2] Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., and Anandkumar, A. Fourier Neural Operator for Parametric Partial Differential Equations. ICLR, 2021. https://openreview.net/forum?id=c8P9NQVtmnO',
 '[3] Li, Z., et al. Physics-Informed Neural Operator for Learning Partial Differential Equations. arXiv:2111.03794, 2021. https://arxiv.org/abs/2111.03794',
 '[4] E, W., and Yu, B. The Deep Ritz Method. arXiv:1710.00211, 2017. https://arxiv.org/abs/1710.00211',
 '[5] MAS560. Course syllabus, 2026 Fall, version 10, pp. 3–4 and 6. Course handout supplied for this project.',
 '[6] AM_Project_PINO. Implementation and experimental records, evidence revision 2ebb0b9. https://github.com/JIN9811/AM_Project_PINO/tree/2ebb0b994ea0d8f168766963ad2e43c10ff87b52',
]

def pick(ko,en,lang): return ko if lang=='KO' else en
def p(ko,en,lang): return {'type':'p','text':pick(ko,en,lang)}
def h(ko,en,lang): return {'type':'h','text':pick(ko,en,lang)}
def eq(latex): return {'type':'eq','latex':latex}
def fig(name,ko,en,lang,width=6.3): return {'type':'fig','name':name,'caption':pick(ko,en,lang),'width':width}
def table(caption,headers,rows,widths=None): return {'type':'table','caption':caption,'headers':headers,'rows':rows,'widths':widths}

def result_table(lang,group,number):
    ms=['proposed','global_local','conditioned','ritz','ritz_only']
    rows=[]
    for k,label in zip(E['keys'],NAMES[lang]):
        vals=[]
        for m in ms:
            s=E['groups'][group][m][k]
            vals.append(f"{s['mean']:.3f}"+(f" ± {s['sd']:.3f}" if s['seeds']>1 else ''))
        rows.append([label]+vals)
    return table(pick(f'표 {number}. 동일 입력에서의 FEM 대비 상대 L2 오차',f'Table {number}. Relative L2 error against FEM on identical inputs',lang),
                 [pick('물리량','Field',lang),pick('기존 (%)','Previous (%)',lang),'B (%)','C (%)','D (%)',pick('순수 변분 (%)','Ritz only (%)',lang)],rows,[1.1,1,1.1,1,1.1,1])

def pages(lang):
    ko=lang=='KO'; g=E['groups']; body=[]
    # Page 1
    body.append([
        {'type':'title','text':TITLE[lang]}, {'type':'subtitle','text':SUB[lang]+'  |  2026.12.04'},
        h('초록','Abstract',lang),
        p('본 연구에서는 원형 개재물을 포함한 이종 열탄성 문제에 대하여 물리 정보 신경 연산자(PINO)의 재구현과 두 단계의 개선을 수행하였다. 온도, 열유속, 변위 및 응력의 8개 성분을 독립적인 유한요소해와 비교하였다. 첫 단계에서는 계면에 국한된 저차원 보정을 전체 영역으로 확장하였으며, 두 번째 단계에서는 고정된 신경망 예측을 Rayleigh–Ritz 시험공간에 포함하여 열전도 및 탄성 에너지의 정류조건을 풀었다. 새 물성비 15 시험집합에서 열유속과 응력의 평균 상대 L2 오차는 각각 13.451%에서 2.836%, 10.649%에서 1.992%로 감소하였다. 다만 신경망 없는 변분해도 유사한 정확도를 보였으며 추가 계산 비용과 점별 계면 전달조건의 잔여 점프가 확인되었다. 따라서 본 결과는 신경망 자체의 성능 향상보다는 물리 기반 추론 보정의 효과로 해석한다.',
          'This study examines a physics-informed neural operator (PINO) for heterogeneous thermoelasticity with a circular inclusion and evaluates two successive modifications. Eight temperature, heat-flux, displacement, and stress components are compared with an independent finite element solution. The first modification extends a local low-rank correction to the entire domain. The second places a frozen neural prediction in a Rayleigh–Ritz trial space and solves the stationarity conditions of thermal and elastic energies. On fresh cases with both material ratios equal to 15, mean relative L2 errors decrease from 13.451% to 2.836% for heat flux and from 10.649% to 1.992% for stress. A variational solver without the neural direction achieves similar accuracy, while additional computational cost and nonzero pointwise interface jumps remain. The results therefore support physics-based inference correction, with a limited and separately assessed contribution from the frozen neural prior.',lang),
        p('주요어: 물리 정보 신경 연산자, 열탄성, 재료 계면, 변분법, Rayleigh–Ritz 방법',
          'Keywords: physics-informed neural operator; thermoelasticity; material interface; calculus of variations; Rayleigh–Ritz method',lang),
        h('1 서론','1 Introduction',lang),
        p('이종 재료에서는 일차장인 온도와 변위가 연속이어도 그 미분과 물성의 곱으로 결정되는 열유속 및 응력에 급격한 변화가 발생한다. 따라서 장의 전체적인 경향이 일치한다는 사실만으로 국부 전달 특성의 정확성을 판단하기 어렵다. 혼합 PINN의 열역학 문제 적용 [1]을 배경으로, 본 프로젝트는 여러 형상과 물성 입력에 대응하는 신경 연산자 [2,3]를 검토한다.',
          'In heterogeneous materials, temperature and displacement may remain continuous while their derivatives and material-weighted fluxes change sharply. Agreement in the overall field trend is consequently insufficient to establish accurate local transfer. Motivated by mixed PINNs for thermo-mechanical systems [1], this project considers a neural operator that accepts multiple geometric and material inputs [2,3].',lang),
        p('직접적인 출발점은 사용자 제공 R3 코드이며, 원논문의 공식 구현 또는 모든 예제의 완전 재현으로 간주하지 않는다. 본 저장소의 참조해는 SciPy 기반 P1 FEM으로 계산하였다. 이전 Harandi 재현 프로젝트의 FEniCS 결과와는 구분한다. 수업 내용에서는 Chapter 1의 무차원화와 Chapter 4의 변분법을 연결하여, 예측 오차의 원인과 개선의 수학적 근거를 함께 검토한다 [5].',
          'The direct implementation baseline is the user-supplied R3 code; it is not the official implementation of [1] or a reproduction of every example in that paper. The reference solver in this repository is a SciPy-based P1 FEM, distinct from FEniCS results in the earlier Harandi reproduction project. The course connection combines nondimensionalization from Chapter 1 with calculus of variations from Chapter 4, linking numerical observations to a mathematical correction mechanism [5].',lang)
    ])
    # Page 2
    body.append([
        h('2 지배방정식과 무차원화','2 Governing equations and nondimensionalization',lang),
        p('해석 영역은 단위 정사각형이며 원형 개재물의 중심과 반지름, 열전도도비 및 탄성계수비를 입력으로 사용한다. 체적 열원과 체적력은 없으며, 정상 열전도 해석 후 온도를 열변형률에 전달하는 일방향 연성을 가정한다. 각 재료 내부의 지배방정식은 다음과 같다.',
          'The domain is a unit square containing one circular inclusion. Inputs are its center and radius, the conductivity ratio, and the elastic-modulus ratio. No volumetric heat source or body force is applied. Steady heat conduction is solved first, and the resulting temperature drives one-way thermoelasticity. Within each material phase,',lang),
        eq(r'\nabla\cdot\mathbf q=0,\quad \mathbf q=-k\nabla T,\qquad \nabla\cdot\boldsymbol\sigma=0'),
        eq(r'\boldsymbol\sigma=\mathsf C:\boldsymbol\varepsilon(\mathbf u)-\beta T\mathbf I,\quad \boldsymbol\varepsilon(\mathbf u)=\frac{\nabla\mathbf u+(\nabla\mathbf u)^{\mathsf T}}{2}'),
        eq(r'\lambda=\frac{E\nu}{(1+\nu)(1-2\nu)},\quad\mu=\frac{E}{2(1+\nu)},\quad\beta=2(\lambda+\mu)\alpha'),
        p('열응력에는 R3의 paper2d 규약을 유지하였다. 이는 평면변형률 탄성행렬에 2차원 등방 열변형률을 적용하는 규약이며, 3차원 평면변형률의 열응력 계수와 다르다. 재료 계면에서는 온도·변위의 연속성과 법선 열유속·표면력의 연속성이 요구된다.',
          'The R3 paper2d convention is retained: a plane-strain elastic matrix acts on a two-dimensional isotropic thermal strain. Its thermal-stress coefficient differs from the three-dimensional plane-strain convention. Across the material interface, temperature and displacement are continuous, and normal heat flux and traction must be transmitted continuously.',lang),
        fig('domain_'+lang,'그림 1. 영역과 외부 경계조건. 외곽의 모든 법선응력을 영으로 지정하는 조건은 아니다.',
            'Figure 1. Domain and external boundary conditions. Normal stress is not prescribed to vanish on every outer edge.',lang,5.8),
        eq(r'\bar x=\frac{x}{L},\quad\bar T=\frac{T-T_0}{\Delta T},\quad\bar q=\frac{qL}{k_m\Delta T},\quad\bar u=\frac{u}{\alpha\Delta TL},\quad\bar\sigma=\frac{\sigma}{E_m\alpha\Delta T}'),
        p('이후 식에서는 무차원 기호의 윗줄을 생략한다. 모든 장과 직접 차이값은 무차원 값이며, 물성은 kₘ = Eₘ = α = 1, Tref = 0, ν = 0.3으로 설정하였다. 따라서 본 보고서의 직접 차이값에 임의로 mm, GPa 또는 K를 붙이지 않는다.',
          'Overbars are omitted below. All fields and direct differences are dimensionless, with kₘ = Eₘ = α = 1, Tref = 0, and ν = 0.3. Dimensional units such as mm, GPa, or K cannot be assigned to these differences without restoring the corresponding physical scales.',lang)
    ])
    # Page 3
    body.append([
        h('3 신경 연산자와 기준 학습','3 Neural operator and baseline training',lang),
        p('기본 모델은 FNO 인코더와 연속 코사인 디코더로 구성된다. 코사인 기저는 장의 표현에 사용되며 문제의 해를 특정 코사인 함수로 제한하는 별도 물리 가정은 아니다. 열 모델을 먼저 학습하고 고정한 뒤 역학 모델을 학습하였다. FEM 라벨은 학습에 사용하지 않았다.',
          'The base model combines an FNO encoder with a continuous cosine decoder. The cosine basis represents the output field; it is not an additional physical assumption that the solution must equal a prescribed cosine function. The thermal model is trained first and frozen before mechanical training. No FEM labels are used for training.',lang),
        eq(r'\mathbf r_T=\left[\nabla\cdot\mathbf q,\ \frac{\mathbf q+k\nabla T}{\sqrt{k}}\right],\quad \mathbf r_u=\left[\nabla\cdot\boldsymbol\sigma,\ \frac{\boldsymbol\sigma-\mathsf C:(\boldsymbol\varepsilon-T\mathbf I)}{\sqrt E}\right]'),
        p('손실은 1차 미분으로 구성한 FOSLS 잔차의 제곱평균이다. 전단 구성식 잔차에는 √2의 가중이 적용된다. 저차원 기저의 계수는 fit 점의 ridge 최소제곱 문제를 QR로 풀어 구하고, 별도 query 점에서 기저를 학습한다. 기본 혼합 출력의 외부 조건과 계면 전달조건에는 hard constraint가 적용된다.',
          'Training minimizes first-order-system least-squares (FOSLS) residuals, with a √2 weight on the shear constitutive residual. Low-rank coefficients are obtained by QR-based ridge least squares on fit points; basis learning uses separate query points. The mixed-output construction imposes external conditions and interface transfer constraints explicitly.',lang),
        table(pick('표 1. 기준 코드와 본 프로젝트의 계산 조건','Table 1. Baseline and project configurations',lang),
          [pick('항목','Item',lang),'Given*',pick('본 프로젝트','Selected',lang)],
          [['Grid / width / layers','32 / 24 / 3','32 / 24 / 3'],['Low / High modes','6 / 12','6 / 12'],
           [pick('기본 모델 반복 수','Base iterations',lang),'3,000','30,000'],[pick('기저 반복 수','Basis iterations',lang),'1,000','10,000'],
           ['Batch / points / learning rate','8 / 512 / 0.001','8 / 512 / 0.001'],['Ridge / diversity','10⁻⁴ / 10⁻³','10⁻⁴ / 10⁻³'],
           ['cₓ, cᵧ / R','[0.33, 0.67] / [0.10, 0.20]','[0.33, 0.67] / [0.10, 0.20]'],['kᵢ/kₘ, Eᵢ/Eₘ','[1, 10]','[1, 10]']], [2.2,2.05,2.05]),
        p('* Given은 사용자 제공 R3 기준 설정을 뜻한다. 중심과 반지름은 균등, 물성비는 로그 균등 분포에서 표본화한다. 학습 부족 가능성을 확인하기 위해 반복 수를 10배로 증가시키고 나머지 주요 설정은 유지하였다. GPU 전환과 학습량 증가가 동시에 이루어졌으므로 CPU 대 GPU 또는 반복 수만의 통제 실험으로 해석할 수 없다.',
          '* Given denotes the supplied R3 baseline configuration. Centers and radii are sampled uniformly, and material ratios are sampled log-uniformly. Iterations were increased tenfold to examine possible undertraining while retaining the main architecture and optimizer settings. Hardware and budget changed together; this is neither a controlled CPU–GPU comparison nor an isolated training-budget experiment.',lang),
        fig('training_'+lang,'그림 2. 저장된 학습 이력의 100회 구간 중앙값. 기저 곡선은 diversity 항을 제외한 query 잔차이다.',
            'Figure 2. Nonoverlapping 100-iteration medians of recorded losses. Basis curves report query residuals without the diversity term.',lang),
        p('총 140,000회 손실 기록과 약 75.2분의 학습 시간이 저장되었다. 장시간 학습만으로 일반화가 개선되지는 않았다. 기존 계면 모델의 OOD 계면 응력 오차는 이전 실행의 6.714%에서 13.869%로 증가하여 구조적 개선의 필요성을 보였다.',
          'The run records 140,000 loss entries and approximately 75.2 minutes of training. Longer training did not ensure better generalization: the previous interface model’s OOD near-interface stress error increased from 6.714% in the earlier run to 13.869%, motivating structural changes.',lang)
    ])
    # Page 4
    body.append([
        h('4 전체 영역 보정의 도입','4 Extending correction to the entire domain',lang),
        p('첫 개선에서는 저장된 High 모델을 공통 기반으로 사용하였다. A는 계면의 local rank 4 보정, B는 local rank 4와 global rank 4 보정, C는 B에 형상과 물성의 명시적 조건화를 추가한 모델이다. B의 전역 함수는 계면에서 멀리 떨어진 변위 편향을 표현하기 위한 것이다. C는 보정 방향이 중심·반지름·로그 물성비에 따라 달라지도록 설계하였다.',
          'The first study uses the saved High model as a common base. A adds a local rank-4 interface correction; B combines local rank 4 with global rank 4; C additionally conditions the basis on geometry and material inputs. The global directions in B address displacement bias away from the interface. C allows these directions to depend explicitly on the center, radius, and logarithmic material ratios.',lang),
        table(pick('표 2. 첫 개선 실험의 학습 조건','Table 2. Training conditions for the first modification',lang),
          [pick('항목','Item',lang),pick('설정값','Value',lang)],
          [[pick('보정기 난수 설정','Correction seeds',lang),'7, 17, 27'],[pick('각 물리별 반복 수','Iterations per physics',lang),'3,000'],
           [pick('체크포인트 간격','Checkpoint interval',lang),'500'],[pick('검증 사례 및 점','Validation cases and points',lang),'4 × 512'],
           [pick('새 시험집합 난수 설정','Fresh test seed',lang),'202612031'],[pick('평가 입력 수','Evaluation inputs',lang),'51']], [3.6,2.7]),
        fig('first_improvement_'+lang,'그림 3. 첫 개선 실험에서 A, B, C의 오차 비교. 각 모델의 보정 seed별 사례 평균을 다시 평균하였다.',
            'Figure 3. A, B, and C in the first study. Bars average the case means across correction seeds.',lang),
        p('A에서 B로 변경했을 때 변위 오차는 새 ID와 OOD 집합에서 각각 약 31.3%, 23.0% 감소하였다. 그러나 B에서 C로의 추가 감소는 약 1.5%, 2.4%로 제한적이었다. A→B에는 보정 범위 확대와 기저 수 증가가 함께 포함되므로 전역 함수만의 독립 효과라고 단정하지 않는다.',
          'From A to B, displacement error decreased by approximately 31.3% on fresh in-range cases and 23.0% on fresh out-of-range cases. Additional reductions from B to C were only about 1.5% and 2.4%. Because A→B changes both spatial support and basis dimension, this comparison does not isolate the effect of global support alone.',lang),
        p('한편 C는 기존 계면 모델보다 새 ID의 변위 오차를 4.81%에서 1.67%로 줄였지만 계면 응력 오차는 4.73%에서 8.43%로 증가하였다. OOD에서는 계면 열유속 오차가 13.74%에서 24.43%로 증가하였다. 이는 변위 개선만으로 미분장 및 구성식의 일관성이 확보되지 않음을 보여준다. 다음 단계에서는 온도·변위의 에너지와 미분장 회복을 함께 다룬다.',
          'Relative to the previous interface model, C reduced fresh-ID displacement error from 4.81% to 1.67%, but increased near-interface stress error from 4.73% to 8.43%. On OOD cases, near-interface heat-flux error increased from 13.74% to 24.43%. Improved displacement alone therefore did not establish accurate derivative fields or constitutive consistency. The next modification jointly addresses primal-field energy and constitutive recovery.',lang),
        p('이 절의 새 시험집합은 이후 변분 실험의 새 시험집합과 다르다. 서로 다른 집합의 평균을 연결하여 개선율을 계산하지 않으며, 이후 표에서는 동일 입력으로 다시 평가한 결과를 사용한다.',
          'The fresh set in this section differs from the fresh set used in the variational study. Improvements are not computed by linking averages across these sets. Subsequent comparisons use predictions reevaluated on identical inputs.',lang)
    ])
    # Page 5
    body.append([
        h('5 변분 원리를 이용한 추론 보정','5 Variational correction at inference',lang),
        p('두 번째 개선 D에서는 B의 가중치를 고정하고 온도와 변위의 에너지를 순차적으로 정류시킨다. 이는 신경망 가중치를 에너지로 재학습하는 Deep Ritz [4]와 구분되는 선형 Rayleigh–Ritz 보정이다. 열전도 및 고정된 온도에서의 역학 에너지는 다음과 같다.',
          'Modification D freezes B and sequentially enforces stationarity of the thermal and displacement energies. It is a linear Rayleigh–Ritz correction, distinct from retraining neural weights through a Deep Ritz objective [4]. The thermal energy and the elastic energy at fixed temperature are',lang),
        eq(r'J_T(T)=\frac12\int_\Omega k|\nabla T|^2\,d\Omega'),
        eq(r'J_u(\mathbf u;T)=\frac12\int_\Omega\boldsymbol\varepsilon:\mathsf C:\boldsymbol\varepsilon\,d\Omega-\int_\Omega\beta T\nabla\cdot\mathbf u\,d\Omega'),
        eq(r'T_h=(1-x)+\alpha_T[T_B-(1-x)]+\sum_jc_j\phi_j,\quad \mathbf u_h=\alpha_u\mathbf u_B+\sum_jd_j\mathbf v_j'),
        p('허용 시험함수는 외부 본질 경계조건을 만족하고 온도·변위의 계면 연속성을 유지한다. 전역 Legendre 함수 64개, 계면 함수 125개, 원형 조화함수 24개와 신경망 방향을 사용하여 온도 계수 214개, 역학 계수 427개를 구한다. 진폭 αT와 αu 역시 FEM 정답 없이 에너지로 결정한다.',
          'Admissible trial functions satisfy the essential boundary conditions and preserve continuity of temperature and displacement. The space contains 64 global Legendre functions, 125 interface functions, and 24 circular harmonic functions, together with neural directions: 214 thermal and 427 mechanical coefficients. The amplitudes αT and αu are also determined from energy, without FEM targets.',lang),
        eq(r'J(\mathbf c)=J_0+\mathbf c^{\mathsf T}\mathbf g+\frac12\mathbf c^{\mathsf T}\mathbf K\mathbf c,\qquad \frac{\partial J}{\partial\mathbf c}=0\ \Longrightarrow\ \mathbf K\mathbf c=-\mathbf g'),
        eq(r'K^T_{ij}=\int_\Omega k\nabla\Phi_i\cdot\nabla\Phi_j\,d\Omega,\quad g^T_i=\int_\Omega k\nabla T_B\cdot\nabla\Phi_i\,d\Omega'),
        p('위 계수식은 B에 대한 증분 표현이며 신경망 방향의 최종 진폭은 1 + cneural이다. 역학에는 공학 전단변형률 e = (εxx, εyy, 2εxy)를 사용한다. 탄성행렬의 전단 대각성분은 μ이므로 전단을 중복 계산하지 않는다. 행렬을 대각 스케일링한 후 상대 고유값 10⁻¹¹ 미만의 방향을 제거한다.',
          'The coefficient equation uses increments about B, so the final neural amplitude is 1 + cneural. Mechanical assembly uses engineering strain e = (εxx, εyy, 2εxy); the shear diagonal of the constitutive matrix is μ. After diagonal scaling, directions with relative eigenvalues below 10⁻¹¹ are removed.',lang),
        eq(r'\mathbf q_h=-k\nabla T_h,\qquad\boldsymbol\sigma_h=\mathsf C:\boldsymbol\varepsilon(\mathbf u_h)-\beta T_h\mathbf I'),
        p('열유속과 응력을 위 구성식으로 회복하므로 일차장과 미분장이 직접 연결된다. 정확한 적분과 선형계 풀이하에서 온도 에너지 차이는 에너지 노름 오차 제곱의 절반이며 Galerkin 직교성이 성립한다. 그러나 비가중 열유속 오차나 점별 계면 점프의 단조 감소를 보장하지 않으며, 역학에는 온도 근사 오차도 전달된다.',
          'Constitutive recovery directly connects primal and derivative fields. Under exact integration and linear solution, the thermal energy difference equals half the squared energy-norm error, with Galerkin orthogonality in the trial space. This does not guarantee monotonic improvement in unweighted flux error or pointwise interface jumps; temperature approximation error also propagates into mechanics.',lang)
        ,eq(r'\mathsf D=\begin{bmatrix}\lambda+2\mu&\lambda&0\\\lambda&\lambda+2\mu&0\\0&0&\mu\end{bmatrix}')
        ,eq(r'K^u_{ij}=\int_\Omega\mathbf e_i^{\mathsf T}\mathsf D\mathbf e_j\,d\Omega,\quad g^u_i=\int_\Omega\mathbf e_i^{\mathsf T}(\mathsf D\mathbf e_B-\beta T_h[1,1,0]^{\mathsf T})\,d\Omega')
        ,eq(r'J_T(T_h)-J_T(T_*)=\frac12\int_\Omega k|\nabla(T_h-T_*)|^2\,d\Omega')
        ,p('마지막 항등식은 에너지 전개 후 정확해 T*의 약형 평형에 의해 교차항이 소거되어 얻어진다. 허용 변분 v에 대한 ∫ k∇T*·∇v = 0이 핵심이며, 보정 공간에 대해서도 같은 정류조건을 적용한다. 수치 적분과 고유값 절단을 사용하는 실제 계산에서는 이 성질을 근사적으로 적용한다.',
          'The last identity follows by expanding the energy: the cross term vanishes through weak equilibrium of the exact solution T*, namely ∫ k∇T*·∇v = 0 for admissible variations. Applying the same stationarity condition to the correction space yields Galerkin orthogonality. Numerical quadrature and spectral truncation make this property approximate in the implementation.',lang)
    ])
    # Page 6
    body.append([
        h('6 평가 방법과 학습 범위 내 결과','6 Evaluation protocol and in-range results',lang),
        p('독립 P1 FEM은 각도·내부 반경·외부 반경 분할 384·48·96을 사용하며 111,356개 삼각형 요소로 구성된다. 반해상도 192·24·48 계산으로 격자 민감도를 확인하였다. 이는 Cartesian 100 × 100 격자가 아니다. 장 그림의 100 × 100 표본 격자와 FEM 오차 계산 격자를 구분한다.',
          'The independent P1 FEM uses 384 angular, 48 inner-radial, and 96 outer-radial divisions, giving 111,356 triangular elements. A 192·24·48 calculation assesses mesh sensitivity. This is not a Cartesian 100 × 100 mesh. The 100 × 100 visualization grid is separate from the FEM comparison grid.',lang),
        eq(r'e_g(\%)=100\sqrt{\frac{\sum_{e\in S}A_e\|\widehat{\mathbf y}_{g,e}-\mathbf y^{FEM}_{g,e}\|_2^2}{\sum_{e\in S}A_e\|\mathbf y^{FEM}_{g,e}\|_2^2}}'),
        p('비교는 동일 FEM 요소 중심에서 면적 가중 상대 L2로 수행한다. 응력 그룹은 (σxx, σyy, σxy)의 Euclidean 노름이며, 계면 영역은 |d| < 0.04이다. 원과 다각형 계면의 재료 분류가 다른 요소는 제외한다. 51개 입력 중 새 형상 12개와 같은 형상의 물성비 15 사례 12개를 별도 홀드아웃으로 생성하였다(seed 202612032). 총 351회 평가와 14,040개 직접 대입 성분값을 기록하였다.',
          'Area-weighted relative L2 errors are evaluated at identical FEM element centroids. The stress group uses the Euclidean norm of (σxx, σyy, σxy); the near-interface region is |d| < 0.04. Elements with inconsistent circular/polygonal phase assignment are excluded. Among 51 inputs, 12 fresh shapes and the same shapes with both material ratios set to 15 form a separate holdout (seed 202612032). The record contains 351 evaluations and 14,040 direct pointwise component comparisons.',lang),
        result_table(lang,'fresh_ID',3),
        p('B와 D의 ±는 보정 seed 7·17·27의 사례 평균 간 표준편차이다. 기존 모델과 C는 seed 7, 순수 변분해는 결정론적 계산이다. 세 번의 독립 FNO 기본 모델 재학습 또는 신뢰구간을 의미하지 않는다.',
          'For B and D, ± denotes the standard deviation of case means across correction seeds 7, 17, and 27. Previous and C use seed 7; Ritz only is deterministic. These are not three independent FNO base-model trainings or confidence intervals.',lang),
        fig('fresh_ID_'+lang,'그림 4. 새 ID 입력의 평균 오차. 오차 막대는 보정 seed 간 표준편차이다.',
            'Figure 4. Mean errors on fresh in-range inputs. Error bars denote variation across correction seeds.',lang),
        p('D의 열유속·변위·응력 오차는 B 대비 각각 82.7%, 90.5%, 80.9% 감소하였다. 이는 일차장 에너지 최적화와 구성식 회복을 함께 적용한 결과이며, 단일 변경만의 인과 효과로 분해한 결과는 아니다.',
          'D reduces heat-flux, displacement, and stress errors relative to B by 82.7%, 90.5%, and 80.9%, respectively. The comparison evaluates energy optimization and constitutive recovery together, rather than isolating a single causal change.',lang)
    ])
    # Page 7
    body.append([
        h('7 물성 외삽과 출력 성분별 비교','7 Material extrapolation and component comparisons',lang),
        p('OOD15에서는 열전도도비와 탄성계수비를 모두 15로 지정한다. 형상은 새 ID 사례와 같으므로 물성비 변화의 영향을 같은 형상에서 비교할 수 있다. 다음 표는 최신 시험집합에서 모든 비교 모델을 다시 계산한 결과이다.',
          'OOD15 sets both conductivity and elastic-modulus ratios to 15 while retaining the fresh-ID shapes. This permits material extrapolation to be assessed on matched geometries. All models in the following table are reevaluated on this latest common test set.',lang),
        result_table(lang,'fresh_OOD15',4),
        p('B 대비 D의 열유속·응력 오차 감소율은 78.9%, 81.3%이며 계면 열유속·응력은 89.2%, 86.4% 감소하였다. 감소율은 100(1 − eD/eB)로 정의한다. 양의 값이 개선을 나타내며, 상대 오차 자체와 구분한다.',
          'Relative to B, D reduces heat-flux and stress errors by 78.9% and 81.3%, and near-interface heat-flux and stress errors by 89.2% and 86.4%. Reduction is defined as 100(1 − eD/eB), so positive values indicate improvement; this quantity differs from the relative error itself.',lang),
        table(pick('표 5. 8개 출력 성분의 그룹 정규화 오차','Table 5. Group-normalized errors of all eight output components',lang),
          [pick('성분','Component',lang),'ID B (%)','ID D (%)','OOD B (%)','OOD D (%)'],
          [[f]+[f"{g[gr][m]['components'][f]['mean']:.3f}" for gr,m in [('fresh_ID','global_local'),('fresh_ID','ritz'),('fresh_OOD15','global_local'),('fresh_OOD15','ritz')]] for f in E['fields']], [1.3,1.25,1.25,1.25,1.25]),
        p('성분별 지표는 분자에 해당 성분만, 분모에는 소속 그룹의 노름을 사용한다. 예를 들어 qx와 qy는 모두 열유속 벡터 노름으로 정규화한다. 따라서 크기가 작은 횡방향 성분으로 직접 나누어 오차가 과장되는 현상을 피하면서, 동일 정의로 8개 성분을 모두 보고한다.',
          'Each component metric uses only that component in the numerator and the norm of its field group in the denominator. For example, both qx and qy are normalized by the heat-flux vector norm. This avoids division by a nearly vanishing transverse component while reporting all eight outputs under a fixed definition.',lang),
        p('평균 오차 감소는 미평가 형상에 대한 일반적인 보장을 의미하지 않는다. 이번 검증은 하나의 원형 개재물, 지정된 위치·크기 범위 및 일부 명시적 확장 사례에 한정된다. 다수 개재물, 비원형 계면 및 다른 경계조건의 일반화는 별도 검증이 필요하다.',
          'Reduced mean error does not establish a general guarantee for unevaluated geometries. The evidence is limited to one circular inclusion, the stated position and radius ranges, and selected explicit extensions. Multiple inclusions, noncircular interfaces, and alternative boundary conditions require separate validation.',lang)
    ])
    # Pages 8–9
    case=json.loads((ROOT/'deliverables/data/field_case.json').read_text())
    a=case['parameters']; par=', '.join(f'{v:.4f}' for v in a)
    for n,block,ko_title,en_title in [(8,'part1','8 온도 열유속 및 수평 변위의 장 비교','8 Temperature heat flux and horizontal displacement'),(9,'part2','9 수직 변위와 응력의 장 비교','9 Vertical displacement and stress fields')]:
        body.append([
            h(ko_title,en_title,lang),
            p(f'장 비교 사례는 새 OOD 집합의 첫 사례인 fresh_OOD15_000으로 미리 지정하였다. 입력 (cx, cy, R, kᵢ/kₘ, Eᵢ/Eₘ) = ({par})이며 B와 D는 seed 7이다. 동일 성분의 모든 행에 FEM 기준 색 범위를 적용하였다.',
              f'The field example is the prespecified first fresh OOD case, fresh_OOD15_000, with (cx, cy, R, kᵢ/kₘ, Eᵢ/Eₘ) = ({par}). B and D use seed 7. Every row for a given component shares the FEM color limits.',lang),
            fig('fields_'+block,f'그림 {5 if n==8 else 6}. FEM, B, D의 장 비교. 모든 값은 무차원이며 컬러바의 끝 표시는 표시 범위를 벗어난 값이 있음을 나타낸다.',
                f'Figure {5 if n==8 else 6}. Fields from FEM, B, and D. Values are dimensionless; colorbar extensions indicate values outside the displayed range.',lang,6.45),
            p('D는 B에서 나타난 계면 부근의 과도한 열유속 변화와 전역 변위 편향을 완화하였다. 온도장의 시각적 차이가 작아도 미분을 포함하는 열유속에는 차이가 크게 나타날 수 있으므로 장의 색상 일치와 정량 지표를 함께 해석해야 한다.' if n==8 else '응력의 주요 공간 분포는 D에서 FEM과 더 가까워졌으나 계면의 국부 전달이 점별로 정확히 일치하는 것은 아니다. 특히 σxy는 정상응력보다 크기가 작으므로 공통 그룹 정규화 지표와 직접 차이 그림을 함께 확인한다.',
              'D alleviates the excessive near-interface heat-flux variation and global displacement bias visible in B. Small visual temperature differences can produce larger differences in heat flux because differentiation is involved; field appearance must therefore be interpreted together with quantitative metrics.' if n==8 else 'The principal stress patterns of D are closer to FEM, but local interface transfer is not pointwise exact. Since σxy is smaller than the normal stresses, its group-normalized metric should be considered together with signed field differences.',lang),
            p('이 그림은 본 프로젝트에 저장된 예측 및 FEM 배열에서 새로 그렸다. 논문 그림을 가져온 것이 아니다. 원자료 CSV, 편집 가능한 SVG 및 생성 코드를 함께 제공하며, 정확한 값 비교는 표 3–5와 저장된 요소 중심 평가 결과를 기준으로 한다.',
              'These figures are redrawn from this project’s saved predictions and FEM arrays, rather than copied from the paper. CSV data, editable SVG files, and generation code accompany the report. Tables 3–5 and the saved centroid evaluations provide the quantitative comparison.',lang)
        ])
    # Direct differences complement normalized metrics.
    point=E['point_example']
    body.append([
        h('10 직접 차이와 수치 대입 검증','10 Direct differences and pointwise substitution',lang),
        p('차이 그림은 예측값에서 FEM 값을 뺀 무차원 직접 차이를 나타낸다. B와 D에 동일한 대칭 색 범위를 적용하고 표시된 모든 값의 최대 절댓값을 사용하였다. 백분위수 절단은 적용하지 않았다.',
          'The maps show dimensionless prediction-minus-FEM differences. B and D share a symmetric range determined by the maximum absolute difference over all displayed values. No percentile clipping is applied.',lang),
        fig('signed_differences','그림 7. 열유속 qx와 응력 σxx의 부호가 있는 차이. 색 범위는 성분별로 동일하다.',
            'Figure 7. Signed differences in qx and σxx. Color limits are shared within each component.',lang,4.7),
        table(pick(f"표 6. 같은 사례의 (x, y) = ({point['x']:.2f}, {point['y']:.2f})에서 수치 대입",
                   f"Table 6. Substitution at (x, y) = ({point['x']:.2f}, {point['y']:.2f}) in the same case",lang),
              [pick('성분','Component',lang),'FEM','B','D','D − FEM'],
              [[r['field']]+[f"{r[k]:.5f}" for k in ['FEM','B','D','difference']] for r in point['rows']], [1.1,1.3,1.3,1.3,1.3]),
        p('이 표는 하나의 위치에서 실제 값과 차이의 크기를 확인하기 위한 예시이며 전체 영역 지표를 대체하지 않는다. 모든 위치·모델·성분의 14,040개 대입 결과는 point_values.csv에 보존하였다.',
          'This single-location example exposes the actual field values and difference magnitudes; it does not replace whole-domain metrics. All 14,040 point–model–component comparisons remain available in point_values.csv.',lang)
    ])
    # Cost
    body.append([
        h('11 신경망의 기여와 추가 계산 비용','11 Neural contribution and additional computational cost',lang),
        p('신경망 없는 대조군은 같은 해석 시험함수를 사용하되 신경망 방향만 제거한다. 온도·역학 계수 수는 213·426이다. 새 OOD 집합에서 순수 변분해 대비 D의 열유속 및 응력 오차는 각각 12.6%, 19.1% 작았지만 계면 열유속은 2.693%에서 2.713%로 약 0.8% 증가하였다. 신경망 방향의 순이득은 항목별로 다르다.',
          'The no-neural control uses the same analytic trial functions while removing only the neural directions, leaving 213 thermal and 426 mechanical coefficients. On fresh OOD inputs, D lowers heat-flux and stress errors relative to this control by 12.6% and 19.1%, but raises near-interface heat-flux error from 2.693% to 2.713%, approximately 0.8%. The incremental neural benefit is therefore metric-dependent.',lang),
        table(pick('표 7. 입력당 추가 계산 시간','Table 7. Additional time per input',lang),
          [pick('모델','Model',lang),pick('준비 시간 (s)','Setup (s)',lang),pick('전장 평가 (s)','Field evaluation (s)',lang)],
          [[label,f"{E['cost'][m]['setup_seconds']:.3f}",f"{E['cost'][m]['field_seconds']:.3f}"] for label,m in [('B','global_local'),('D','ritz'),(pick('순수 변분','Ritz only',lang),'ritz_only')]], [2.7,1.8,1.8]),
        p('시간은 CPU 2스레드에서 기록한 새 24개 입력의 평균이며, 최초 가중치 로딩과 평가용 FEM 해석은 제외한다. D의 준비 시간에는 B의 계수 계산도 포함된다. 전장 평가는 동일 FEM 요소 중심에 8개 성분을 계산한 시간이다. 저장된 실행의 실측 기록이며 반복 벤치마크 또는 최근 점검 후 재측정값은 아니다.',
          'Times are recorded means over the 24 fresh inputs on a CPU with two threads, excluding initial weight loading and the reference FEM solve. D setup includes B coefficient fitting. Field evaluation computes eight components at the same FEM centroids. These are measurements from the saved run, not repeated benchmarks or a new timing campaign after the subsequent audit.',lang),
        table(pick('표 8. 새 입력에서의 최대 전달 및 경계조건 잔차','Table 8. Maximum transfer and boundary residuals on fresh inputs',lang),
          [pick('모델','Model',lang),'|jump qₙ|','|jump traction|','|qᵧ outer|','|σxy outer|'],
          [[lab]+[f"{E['jumps'][m][k]:.4g}" for k in ['jump_qn','jump_tn','bc_qy','bc_sxy']] for lab,m in [('B','global_local'),('D','ritz'),(pick('순수 변분','Ritz only',lang),'ritz_only')]], [1.5,1.2,1.2,1.2,1.2]),
        p('표 7은 백분율이 아닌 무차원 절댓값이다. 기존 혼합 모델 B는 법선 전달조건을 강제로 만족하지만, D는 온도·변위 연속성과 본질 경계조건만 강제로 유지하고 나머지를 약형으로 처리한다. 따라서 평균 FEM 오차가 감소해도 계면의 점별 법선 열유속 및 표면력 점프가 남는다. 이 차이는 방법의 교환관계이며 숨겨서는 안 되는 한계이다.',
          'Table 7 reports dimensionless absolute values, not percentages. B explicitly enforces normal transfer conditions, whereas D strongly retains primal continuity and essential boundary conditions and treats the remaining conditions weakly. Pointwise normal-flux and traction jumps can therefore remain despite lower mean FEM errors. This is a substantive trade-off of the method.',lang),
        p('최종 신경망 진폭은 대체로 0.05–0.15 수준이며 변분 계산이 기존 예측의 비중을 낮춘다. 큰 개선의 상당 부분은 명시적 변분 공간과 구성식 회복에 기인한다. 추가 신경망 학습은 없지만 기존 학습 비용이 사라지는 것은 아니며, 현재 결과로 추론 속도의 개선을 주장할 수 없다.',
          'Final neural amplitudes are generally around 0.05–0.15, indicating that the variational calculation downweights the prior prediction. Much of the large gain comes from the explicit trial space and constitutive recovery. No additional neural training is required, but the original training cost remains, and the present results do not demonstrate faster inference.',lang)
    ])
    # Page 11
    body.append([
        h('12 민감도 검토와 결론','12 Sensitivity assessment and conclusions',lang),
        table(pick('표 9. 반해상도 FEM과 참조 FEM의 평균 차이','Table 9. Mean differences between coarse and reference FEM solutions',lang),
          [pick('물리량','Field',lang),'ID (%)','OOD15 (%)'],
          [[name,f"{E['reference']['fresh_ID'][k]:.3f}",f"{E['reference']['fresh_OOD15'][k]:.3f}"] for k,name in zip(E['keys'],NAMES[lang])],[3.3,1.5,1.5]),
        p('두 FEM 격자 사이의 차이는 참조해의 격자 민감도이며 참해 오차의 상한이나 통계적 신뢰구간이 아니다. 특히 D와 순수 변분해 사이의 작은 차이는 이 민감도와 비슷한 규모일 수 있다. 따라서 현재 결과만으로 신경망의 미세한 순이득까지 확정하지 않는다.',
          'The coarse–fine difference measures reference sensitivity; it is neither an upper bound on the true error nor a statistical confidence interval. Small differences between D and the no-neural control may be comparable to this sensitivity. The current evidence therefore does not establish a precise incremental neural gain in every metric.',lang),
        p('적분은 원 내부·외부, 계면 보강 지지영역 및 정사각형 모서리 방향을 분리하고 각도 구간당 Gauss 32점, 반경 구간당 20점을 사용하였다. 계면 미분 변화에 맞춘 보강과 수치 안정성을 고려하여 현재 공간을 선택하였다. 기존 개발 사례 두 개에서 8개 추가 민감도 계산을 수행했으며, 적분을 세분한 경우 보고 정밀도에서 결과가 유지되었다. 계면 보강을 제거하면 성능이 악화되었고, 더 큰 시험공간이 모든 계면 지표를 개선하지는 않았다.',
          'Quadrature splits the inner and outer phases, interface-enrichment support boundaries, and square-corner directions, using 32 Gauss points per angular sector and 20 per radial segment. The trial space was selected to represent derivative changes near the interface while controlling numerical conditioning. Eight additional sensitivity calculations on two earlier development cases preserved the reported results under refined quadrature. Removing interface enrichment degraded performance, while enlarging the space did not improve every near-interface metric.',lang),
        p('본 연구의 첫 개선은 전역 변위 편향을 줄였으나 열유속·응력 개선으로 일관되게 이어지지 않았다. 변분 보정은 구성식 일관성과 전역 에너지 정류조건을 결합하여 새 입력의 평균 오차를 크게 낮추었다. 그러나 높은 정확도는 추가 물리 계산과 약형 전달조건을 대가로 얻었으며, 신경망 없는 대조군의 성능을 함께 고려해야 한다.',
          'The first modification reduced global displacement bias without consistently improving flux or stress. Variational correction combined constitutive consistency with global energy stationarity and substantially reduced mean errors on fresh inputs. This accuracy required additional physical computation and weak enforcement of transfer conditions, and must be interpreted alongside the strong no-neural control.',lang),
        p('후속 연구에서는 계면 전달조건을 제약한 변분 공간 또는 혼합 변분식을 검토할 필요가 있다. 계산 비용을 줄이기 위해 시험공간 압축과 적응적 적분을 도입할 수 있으며, 신경망의 가치는 같은 정확도와 계산 예산에서 대조군과 비교해야 한다. 다중 기본 모델 seed, 더 세밀한 FEM 검증, 비원형 계면 및 새로운 경계조건은 현재 결론의 범위를 확장하기 위한 우선 과제이다.',
          'Further work should examine constrained trial spaces or mixed variational formulations that preserve interface transfer more directly. Trial-space compression and adaptive quadrature may reduce online cost. The neural contribution should be assessed against controls at matched accuracy and computational budgets. Independent base-model seeds, finer FEM verification, noncircular interfaces, and new boundary conditions are priorities for extending the current conclusions.',lang),
        p('요약하면 본 프로젝트는 모든 장에 대해 완전한 재현을 입증한 것이 아니라, 검증된 범위에서 PINO의 한계를 정량화하고 변분 보정의 효과와 비용을 구분한 연구이다. 이러한 구분이 수업의 무차원화 및 변분 원리를 실험 결과와 연결하는 핵심이다.',
          'Overall, the project quantifies PINO limitations within a defined verification scope and distinguishes the benefits and costs of variational correction. It does not establish exact reproduction of every field or every problem in the motivating paper. This distinction connects the course principles of nondimensionalization and variation to the experimental evidence.',lang)
    ])
    # Page 12
    body.append([
        h('참고문헌','References',lang),
        *[{'type':'ref','text':r} for r in REFERENCES],
        h('부록 재현 및 그림 편집','Appendix Reproduction and figure editing',lang),
        p('모든 수치와 그림의 근거는 저장소의 결과 파일이다. 보고서용 데이터 변환은 학습이나 평가를 새로 수행하지 않는다. summary_by_seed.csv와 per_case.csv에서 표를 계산하며, 정밀한 지점 비교는 point_values.csv에 보존한다. 문서의 수식은 Word의 OMML 수식으로 저장하여 직접 수정할 수 있다.',
          'All reported values and figures originate from the repository’s saved results. Publication-data preparation does not retrain or reevaluate the models. Tables are computed from summary_by_seed.csv and per_case.csv; direct point comparisons are retained in point_values.csv. Report equations are stored as editable Word OMML equations.',lang),
        table(pick('표 A1. 제공 자료와 편집 방법','Table A1. Supplied materials and editing routes',lang),
          [pick('자료','Material',lang),pick('위치','Location',lang)],
          [[pick('실험 원자료','Experimental evidence',lang),'results/variational_ritz/'],
           [pick('보고서 및 발표 자료','Reports and slides',lang),'deliverables/reports/; deliverables/slides/'],
           [pick('벡터 그림 및 미리보기','Vector figures and previews',lang),'deliverables/figures/'],
           [pick('비교표 및 장 CSV','Comparison and field CSVs',lang),'deliverables/data/'],
           [pick('문서 및 그림 생성 코드','Publication source',lang),'scripts/publication/'],
           [pick('재현 노트북','Reproduction notebook',lang),'notebooks/Variational_Ritz_PINO.ipynb']], [2.3,4]),
        p('발표자료의 정량 비교 그래프는 PowerPoint 기본 차트와 포함된 통합문서로 구성하여 값·범례·축을 수정할 수 있다. 공간 장은 SVG 경로와 텍스트로 제공하며 색 범위 또는 해상도를 변경하려면 CSV/NPZ 원자료와 생성 스크립트를 사용한다. 범위 변경 시 모델별로 다른 색상 범위를 적용하지 않도록 주의한다.',
          'Quantitative presentation charts use native PowerPoint objects with embedded workbooks, allowing values, legends, and axes to be edited. Spatial fields are supplied as SVG paths and text. Changes to color limits or resolution can be regenerated from the CSV/NPZ data and plotting script. Common color limits must be maintained across compared models.',lang),
        p('발표용 요약과 본 보고서는 같은 evidence.json을 사용한다. 전체 재현 절차와 환경 설정은 저장소의 REPRODUCING 문서에 제시하였다. 강의 실라버스와 원논문의 PDF는 공개 저장소에 포함하지 않았다.',
          'The presentation and report share evidence.json. Full numerical reproduction and environment instructions are documented in the repository’s REPRODUCING guide. The supplied course syllabus and the original paper PDFs are not redistributed in the public repository.',lang)
    ])
    from report_layout import arrange
    return arrange(body,lang)
