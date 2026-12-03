"""Bilingual spoken explanations for a mathematically trained, non-mechanical audience."""
SCRIPTS = [
{
'slide':1,'seconds':60,
'KO':'''오늘 발표에서는 서로 다른 재료가 섞인 물체가 온도 차이를 받을 때, 내부의 온도와 변형을 신경망으로 얼마나 정확하게 계산할 수 있는지 살펴보겠습니다. 여기서 열탄성이라는 말은 온도 변화로 물체가 팽창하거나 수축하고, 그 변형이 구속되면 내부 힘이 발생하는 현상을 뜻합니다.

발표의 핵심은 모델을 더 오래 학습하면 해결되는가, 전체 영역을 보정하면 나아지는가, 그리고 물리적 에너지 원리를 추가하면 어떤 변화가 생기는가입니다. 먼저 기존 PINO를 학습하고, 전체 영역을 보정하는 방법과 변분 원리를 사용하는 방법을 차례로 검토했습니다.

여기서 개선은 실제로 저장된 계산 결과를 기준으로 판단합니다. 특히 정확도가 좋아졌다는 결과와 신경망 자체가 더 좋아졌다는 주장은 구분하겠습니다. 마지막에는 신경망을 제거해도 비슷한 결과가 나오는지, 추가 계산 시간이 얼마나 필요한지도 함께 보여드리겠습니다.

[다음 장 연결] 먼저 무엇을 입력하고 무엇을 예측하는 문제인지, 그림으로 설명하겠습니다.''',
'EN':'''This presentation asks how accurately a neural model can predict temperature and deformation in a body made of different materials. Thermoelasticity describes a familiar mechanism: heating causes expansion, and constraints on that expansion generate internal forces.

We consider three questions. Does longer training solve the problem? Does correcting the prediction over the whole domain help? And what changes when we add a correction based on physical energy? We examine these questions in that order, starting with a trained PINO, adding global correction directions, and then applying a variational formulation.

All comparisons use recorded numerical experiments. Throughout the talk, I will distinguish improved prediction accuracy from an improvement in the neural network itself. These are not automatically the same claim. We will also compare with a solver that removes the neural contribution and account for the extra computational work.

[Transition] Let us first define the inputs, outputs, and physical problem.'''
},
{
'slide':2,'seconds':150,
'KO':'''왼쪽 정사각형은 해석할 물체이고, 원은 물성이 다른 재료가 들어 있는 영역입니다. 같은 온도 차이를 주더라도 원 안쪽과 바깥쪽에서 열이 이동하는 정도와 변형에 저항하는 정도가 다릅니다. 이 두 성질을 각각 열전도도 k와 탄성계수 E로 표현합니다. k가 크면 같은 온도 기울기에서 열이 더 많이 흐르고, E가 크면 같은 변형을 만들기 위해 더 큰 응력이 필요합니다.

[왼쪽과 오른쪽 경계 지시] 왼쪽 온도를 1, 오른쪽을 0으로 유지합니다. 이 숫자는 섭씨온도가 아니라 기준 온도 차이로 나눈 무차원 값입니다. 위아래 경계에서는 열이 밖으로 빠져나가지 않습니다. 따라서 전체적으로는 왼쪽에서 오른쪽으로 열이 흐르지만, 내부 원 때문에 열의 흐름이 휘어질 수 있습니다.

역학 조건에서는 좌우 경계의 수평 변위와 상하 경계의 수직 변위를 제한합니다. 따라서 열팽창이 완전히 자유롭지 않아 내부에 응력이 생깁니다. 응력은 단위 면적당 내부 힘이며, 변위는 각 위치가 원래 위치에서 얼마나 움직였는지를 뜻합니다. 응력은 물체가 이동한 거리와는 다른 물리량입니다.

[오른쪽 식 지시] 첫 식은 내부에 열이 쌓이거나 생성되지 않는다는 열평형 조건입니다. 열유속 q는 열이 어느 방향으로 얼마나 흐르는지를 나타내는 벡터이고, 온도가 낮아지는 방향으로 흐릅니다. 두 번째 식은 외부 체적력이 없을 때 내부 힘이 균형을 이룬다는 뜻입니다. 구성식은 변형과 온도에서 응력이 어떻게 결정되는지를 연결합니다.

입력은 원의 중심 좌표 두 개, 반지름, 열전도도비, 탄성계수비로 총 다섯 개입니다. 출력은 온도 하나, 열유속 두 성분, 변위 두 성분, 응력 세 성분으로 총 여덟 개입니다. 이후에는 이 여덟 개를 같은 위치에서 FEM과 비교합니다.

[다음 장 연결] 이 관계를 여러 형상과 물성에 대해 예측하도록 만든 모델이 다음 장의 PINO입니다.''',
'EN':'''The square on the left is the computational domain. The circle is an inclusion made of another material. The inclusion and the surrounding matrix differ in two properties: thermal conductivity, k, and elastic modulus, E. A larger conductivity gives a larger heat flow for the same temperature gradient. A larger elastic modulus means that greater stress is required to produce the same strain.

[Point to the left and right edges.] The left temperature is fixed at one and the right temperature at zero. These are nondimensional values, not temperatures in degrees Celsius. No heat leaves through the upper and lower boundaries. Heat therefore moves mainly from left to right, while the inclusion can redirect its local path.

Mechanically, horizontal displacement is constrained at the left and right edges, and vertical displacement at the upper and lower edges. These constraints prevent completely free thermal expansion and generate internal stress. Displacement measures a change in position. Stress measures internal force per unit area. They describe different aspects of the response.

[Point to the equations.] The first balance equation states that heat is neither accumulated nor generated inside the body. Heat flux is a vector describing the direction and intensity of heat transport. The minus sign in Fourier's law makes heat flow toward lower temperatures. The second balance equation expresses equilibrium of internal forces. The constitutive equation connects stress to deformation and temperature.

There are five inputs: two coordinates of the circle center, its radius, and the two material ratios. There are eight outputs: temperature, two flux components, two displacement components, and three stress components. We compare all eight at matching locations.

[Transition] The next slide shows the model used to predict these fields across different inputs.'''
},
{
'slide':3,'seconds':100,
'KO':'''PINO는 physics-informed neural operator의 약자입니다. PINN이 흔히 하나의 문제에 대해 위치에서 해를 예측하는 신경망을 학습한다면, 여기서는 형상과 물성이 달라질 때 바뀌는 해까지 예측하는 연산자 모델을 사용합니다. 이 구현에서는 다섯 개의 입력 파라미터로 만들어진 문제 정보를 받아 연속적인 장을 출력합니다.

[상단 흐름도 지시] FNO 인코더는 공간 정보를 푸리에 모드로 처리하여 전체 영역의 관계를 학습합니다. 연속 디코더는 임의의 좌표에서 장을 평가하는 역할을 합니다. 코사인 기저를 사용하지만, 실제 물리적 해가 특정 코사인 함수와 같아야 한다는 가정은 아닙니다. 유한 개의 기저로 함수를 표현하는 방법이라고 이해하면 됩니다.

학습에서는 FEM 정답을 제공하지 않습니다. 대신 예측한 온도와 힘의 분포가 앞서 본 평형식과 구성식을 얼마나 위반하는지 계산하고, 그 잔차를 줄입니다. 열전도를 먼저 학습한 뒤 그 온도를 사용하여 역학을 학습합니다. 이 문제는 변형이 다시 열전도에 영향을 주는 양방향 연성으로 설정하지 않았기 때문입니다.

표의 Given은 제공된 R3 기준 설정입니다. 기본 모델은 3천 회에서 3만 회, 보정 기저는 1천 회에서 1만 회로 늘렸고 주요 구조는 유지했습니다. 전체 학습 기록은 약 75.2분입니다. 장치와 학습량이 함께 바뀌었으므로 이 표를 CPU와 GPU의 순수 속도 비교로 해석하지는 않습니다.

[다음 장 연결] 학습 손실이 실제로 줄었는지와, 그 감소가 예측 정확도로 이어졌는지를 나누어 보겠습니다.''',
'EN':'''PINO stands for physics-informed neural operator. A conventional PINN often learns a solution for a particular problem by mapping coordinates to field values. Here, the aim is to predict how the solution changes when geometry and material properties change. This implementation receives problem information generated from five parameters and produces continuous output fields.

[Follow the diagram.] The FNO encoder uses Fourier modes to represent spatial relationships over the domain. The continuous decoder evaluates the fields at requested coordinates. Its cosine basis is a finite representation of functions; it does not impose a physical assumption that the true solution must be one prescribed cosine curve.

Training uses no FEM target labels. Instead, we calculate how strongly the predicted fields violate the balance equations and constitutive relations, and minimize those residuals. The thermal model is trained first. Its temperature is then used in mechanical training. This ordering reflects the one-way coupling: deformation does not feed back into heat conduction in this benchmark.

The Given column refers to the supplied R3 configuration. We increased base training from three thousand to thirty thousand iterations and basis training from one thousand to ten thousand, while retaining the main architecture. The recorded total training time was about 75.2 minutes. Because both hardware and training budget changed, this is not an isolated CPU-versus-GPU comparison.

[Transition] We now separate convergence of the training objective from accuracy of the predicted fields.'''
},
{
'slide':4,'seconds':100,
'KO':'''두 그래프는 저장된 학습 손실입니다. 왼쪽은 기본 모델, 오른쪽은 보정 기저의 학습이며, 파란 계열은 열 문제, 갈색 계열은 역학 문제입니다. 흔들림을 읽기 쉽게 하기 위해 연속된 100회 구간의 중앙값을 사용했습니다. 세로축은 손실의 상용로그이므로 값이 한 칸 내려가면 손실이 열 배 작아진다는 뜻입니다.

초기에 손실이 빠르게 감소한 뒤 비교적 완만해집니다. 하지만 이 그림만 보고 실제 해가 정확하다고 판단할 수는 없습니다. 손실은 학습 중 선택한 점과 잔차의 조합을 얼마나 잘 만족하는지를 나타냅니다. 최종 비교에서는 새로운 형상이나 물성, 그리고 학습에 쓰지 않은 평가 위치를 사용합니다.

아래 숫자가 그 차이를 보여줍니다. 기존 계면 모델의 학습 범위 밖 사례에서 계면 응력 오차는 이전 실행의 6.71%에서 이번 실행의 13.87%로 오히려 증가했습니다. 따라서 학습을 오래 했다는 사실이나 손실이 내려갔다는 사실만으로 일반화 성능의 향상을 주장할 수 없습니다.

가능한 설명은 표현 공간의 제한, 잔차 항 사이의 균형, 새로운 입력에서의 근사 편향 등입니다. 다만 이 실험은 각 원인을 독립적으로 분리한 실험이 아닙니다. 여기서 확실히 말할 수 있는 것은 장시간 학습만으로 문제가 해소되지 않았다는 점입니다.

[다음 장 연결] 그래서 첫 개선에서는 학습 시간 대신 보정이 작용하는 공간을 바꾸었습니다.''',
'EN':'''These plots show the recorded training losses. The left panel is for the base models and the right panel for the correction bases. Blue represents the thermal problem and brown the mechanical problem. To make the histories readable, we use medians over nonoverlapping blocks of one hundred iterations. The vertical axis is the base-ten logarithm of loss: a decrease of one corresponds to a tenfold reduction.

The loss initially falls rapidly and then changes more slowly. This does not, by itself, establish accurate solutions. The training objective measures selected residuals at sampled training points. Evaluation instead examines new inputs and locations that are not the training samples.

The numbers below illustrate this distinction. For the previous interface model, near-interface stress error on out-of-range cases rose from 6.71 percent in the earlier run to 13.87 percent in the extended run. Lower loss and more updates therefore did not guarantee better generalization.

Possible influences include limited representation capacity, imbalance among residual terms, and approximation bias on new inputs. However, these causes were not independently controlled in this experiment. The supported observation is narrower: longer training alone did not remove the problem.

[Transition] The first modification therefore changes where the correction can act, rather than simply extending training again.'''
},
{
'slide':5,'seconds':110,
'KO':'''이 장의 A, B, C는 서로 다른 보정 구조입니다. A는 재료가 바뀌는 계면 주변만 보정하고, B는 그 보정에 전체 영역에서 작용하는 함수를 추가합니다. C는 원의 위치와 크기, 물성비에 따라 보정 방향이 달라지도록 조건화를 더한 모델입니다. 계면은 두 재료가 만나는 원의 경계이며 외부 정사각형 경계와는 구분합니다.

전체 영역 보정이 필요한 이유는 변위의 편향이 계면 가까이에만 존재하지 않기 때문입니다. 얇은 국부 영역에서만 장을 수정하면 멀리 떨어진 부분의 전체적인 높낮이나 변형 형태를 바꾸기 어렵습니다. B는 그런 큰 공간 규모의 차이를 표현하려는 시도입니다.

[변위 막대 지시] A에서 B로 바꾸면 변위 오차가 학습 범위 내에서는 약 31.3%, 물성비 15에서는 약 23.0% 감소합니다. 여기서 감소율은 기존 오차에 비해 얼마나 줄었는지를 뜻하며, 막대 높이인 상대 오차 자체와는 다릅니다. B에서 C로 더 줄어드는 폭은 약 1.5%와 2.4%로 제한적입니다.

반면 열유속과 응력은 모든 경우에서 함께 좋아지지 않습니다. 이 두 물리량은 온도와 변위의 공간적 변화에 민감하므로, 변위의 전체적인 편향을 줄인 것만으로 충분하지 않을 수 있습니다. 또한 A에서 B로 갈 때 기저 개수도 증가하므로, 효과를 전역 지원 영역 하나만의 효과로 단정할 수는 없습니다.

[다음 장 연결] 두 번째 개선은 장의 모양을 더 유연하게 만드는 것에 더해, 물리적 에너지의 조건을 직접 적용합니다.''',
'EN':'''A, B, and C represent different correction structures. A corrects the field locally around the material interface. B adds functions that act throughout the domain. C additionally lets the correction directions depend explicitly on inclusion location, size, and material ratios. The interface here is the circular boundary between materials, not the outer boundary of the square.

Why add a global correction? Displacement bias need not be confined to the interface. Changing a field only within a narrow local region cannot easily correct a broad offset or deformation pattern far from that region. B adds directions intended to represent such large-scale differences.

[Point to the displacement bars.] Moving from A to B reduces displacement error by approximately 31.3 percent within the training range and 23.0 percent at material ratios fifteen. These are reductions relative to the earlier error, not the bar heights themselves. Moving from B to C gives only about 1.5 and 2.4 percent further reductions.

Flux and stress do not improve uniformly. Both depend strongly on spatial derivatives, so reducing a broad displacement bias does not necessarily produce accurate local gradients. The A-to-B comparison also changes the number of basis functions. Consequently, it does not isolate the causal effect of global support alone.

[Transition] The second modification adds a physical energy condition, rather than relying only on a more flexible correction shape.'''
},
{
'slide':6,'seconds':180,
'KO':'''이 장에서는 수식의 기호를 모두 읽기보다, 계산이 무엇을 하는지 설명하겠습니다. 핵심은 신경망이 제안한 장을 출발점으로 삼되, 가능한 수정 방향들 중 물리적 에너지를 가장 잘 만족하는 조합을 찾는 것입니다. 신경망의 가중치를 다시 학습하지 않고 수정 계수만 계산합니다.

[첫 식 지시] 첫 번째 식은 온도 기울기의 제곱에 열전도도를 곱해 전체 영역에서 적분한 열전도 에너지 함수입니다. 경계 온도가 고정된 상태에서 이 함수가 정류하는 조건을 적용하면 정상 열전도 방정식이 나옵니다. 이 값을 열량 자체와 동일하게 해석하기보다는, 열전도 평형을 표현하는 변분 함수라고 이해하면 됩니다.

[두 번째 식 지시] 역학 에너지에는 변형에 따른 탄성 에너지와 온도에 의한 팽창 효과가 함께 들어갑니다. 온도가 먼저 결정된 뒤, 그 온도에서 기계적 평형을 만족하는 변위를 구합니다. 이것이 앞서 설명한 열에서 역학으로의 순차 계산입니다.

다음 두 식은 해를 어떻게 표현하는지 보여줍니다. 온도에는 좌우 경계값을 만족하는 기본 함수가 있고, 여기에 기존 B 예측의 방향과 여러 명시적 함수를 더합니다. 변위도 같은 방식입니다. 이 함수들은 필요한 경계조건과 온도·변위의 연속성을 만족하도록 선택했습니다. 함수 자체가 아니라 앞에 곱하는 계수를 결정합니다.

[초록색 식 지시] 이 에너지는 계수에 대한 이차식이므로 계수로 미분하여 영으로 두면 선형방정식이 됩니다. 그래서 일반적인 선형대수 계산으로 열 계수 214개와 역학 계수 427개를 구할 수 있습니다. FEM 정답을 맞추는 회귀가 아니라, 물리적 에너지에서 계수를 결정한다는 점이 중요합니다.

이후 열유속은 온도 기울기에서, 응력은 변위 기울기와 온도에서 다시 계산합니다. 다만 전체 에너지 조건을 잘 만족한다고 해서 계면의 모든 점에서 열유속과 힘의 전달이 정확히 연속이라는 보장은 없습니다. 이 한계는 뒤에서 별도로 확인합니다.

[다음 장 연결] 이제 이 방법을 공정하게 비교하기 위해 어떤 입력과 어떤 기준값을 사용했는지 설명하겠습니다.''',
'EN':'''Rather than reading every symbol, I will explain what this calculation does. We take the neural prediction as one possible direction and search for a combination of admissible corrections that satisfies a physical energy principle. The neural weights remain frozen. Only the correction coefficients are solved.

[Point to the first equation.] The thermal functional integrates conductivity times the squared temperature gradient. With fixed boundary temperatures, its stationarity condition gives the steady conduction equation. It should be understood as a variational functional representing conduction equilibrium, rather than identified directly with the amount of heat stored in the body.

[Point to the second equation.] The mechanical functional combines elastic deformation energy with the effect of thermal expansion. Once temperature is known, we solve for the displacement that satisfies mechanical equilibrium at that temperature. This preserves the thermal-to-mechanical ordering introduced earlier.

The next two equations show the trial representation. Temperature contains a basic function satisfying the left and right boundary values, a direction from the existing B prediction, and additional analytic functions. Displacement is represented similarly. The functions are chosen to preserve essential boundary conditions and continuity of temperature and displacement. We determine their coefficients, rather than retraining the functions themselves.

[Point to the teal equation.] Because the energy is quadratic in these coefficients, setting its derivative to zero produces a linear system. We solve for 214 thermal and 427 mechanical coefficients. This is not regression toward FEM target values: the coefficients are obtained from the physical energy functional.

Flux is then recovered from the temperature gradient, and stress from displacement gradients and temperature. However, satisfying an integrated energy condition does not guarantee exact transfer at every interface point. We will check that limitation separately.

[Transition] The next slide explains the common inputs and reference used to evaluate the correction.'''
},
{
'slide':7,'seconds':150,
'KO':'''FEM은 영역을 작은 삼각형으로 나누고, 각 삼각형 위의 간단한 함수를 연결하여 지배방정식을 푸는 수치해석 방법입니다. 여기서는 신경망과 독립적으로 구현한 1차 삼각형 FEM을 비교 기준으로 사용합니다. 아주 정확한 근사 기준일 수는 있지만 수학적인 정확해 자체는 아닙니다. 그래서 더 거친 격자와의 차이도 뒤에서 확인합니다.

전체 기록에는 51개 입력이 있습니다. 기존 사례 16개, 명시적으로 확장한 사례 11개, 새 시험 사례 24개입니다. 핵심 비교에 사용하는 새 시험 사례는 학습 범위 안의 12개와, 같은 형상에서 물성비를 모두 15로 바꾼 12개로 구성됩니다. 따라서 위치와 크기를 유지하면서 물성 범위를 벗어나는 경우를 비교할 수 있습니다.

B와 D는 보정기 난수 설정 7, 17, 27에서 짝지어 비교합니다. 이것은 기본 FNO를 세 번 독립적으로 처음부터 학습했다는 뜻이 아닙니다. 결과의 변동 범위를 해석할 때 이 점을 구분해야 합니다.

[오차 식 지시] 분자는 예측과 FEM의 차이를 제곱해 면적 가중으로 더한 값이고, 분모는 FEM 장 자체의 크기입니다. 제곱근을 취하고 100을 곱해 백분율로 표현합니다. 작은 삼각형이 많다는 이유만으로 그 영역이 과도하게 가중되지 않도록 면적을 사용합니다. 따라서 이 수치는 모든 점의 오차가 그 백분율 이하라는 뜻이 아니라 전체 영역에서의 정규화된 차이입니다.

계면 지표는 원의 경계로부터 거리가 0.04보다 작은 영역만 같은 방식으로 계산합니다. 장 그림의 100 곱하기 100 표본은 시각화용이며 FEM 요소 수와는 다릅니다. 모든 비교는 동일한 입력과 동일한 FEM 요소 중심에서 수행합니다.

[다음 장 연결] 먼저 학습 범위 안에 있는 새로운 입력의 결과를 보겠습니다.''',
'EN':'''FEM divides the domain into small elements and combines simple local functions to solve the governing equations. Here, an independently implemented first-order triangular FEM provides the reference. It is a numerical approximation, not the mathematical exact solution. We therefore also assess sensitivity to mesh resolution.

The full record contains 51 inputs: sixteen earlier cases, eleven explicit extensions, and twenty-four fresh cases. The central comparison uses twelve fresh inputs within the training range and twelve cases with the same shapes but both material ratios set to fifteen. This keeps geometry matched while testing material extrapolation.

B and D are paired over correction seeds seven, seventeen, and twenty-seven. These are not three independent FNO base models trained from scratch. That distinction matters when interpreting the reported variation.

[Point to the metric.] The numerator is an area-weighted sum of squared differences between the prediction and FEM. The denominator measures the size of the FEM field. Taking the square root and multiplying by one hundred gives a relative percentage. Area weighting prevents a region from receiving excessive weight simply because it contains more, smaller triangles. This is an aggregate normalized discrepancy; it does not mean that every point has an error below that percentage.

The near-interface metric applies the same calculation only within a distance of 0.04 from the circular boundary. The one-hundred-by-one-hundred grid used in field pictures is a visualization grid, not the FEM mesh. All quantitative comparisons use identical inputs and FEM element centroids.

[Transition] We first examine fresh inputs within the training range.'''
},
{
'slide':8,'seconds':100,
'KO':'''파란 막대는 전체 영역 보정을 적용한 B이고, 청록색 막대는 여기에 변분 계산을 추가한 D입니다. 왼쪽 두 항목은 전체 영역의 열유속과 응력, 오른쪽 두 항목은 계면 가까운 영역만의 열유속과 응력입니다. 막대가 낮을수록 같은 FEM 기준에 더 가깝습니다.

열유속 오차는 약 5.03%에서 0.87%로, 응력은 3.90%에서 0.74%로 줄었습니다. 앞의 값에 대한 감소율로 계산하면 각각 82.7%와 80.9%입니다. 예를 들어 열유속 0.87%라는 값은 열이 0.87%만 흐른다는 뜻이 아니라, FEM 열유속의 크기로 정규화한 예측 차이가 그 정도라는 뜻입니다.

계면 지표도 크게 줄었습니다. 두 재료가 만나는 곳에서는 열전도도와 강성이 바뀌므로 장의 기울기가 빠르게 달라집니다. 신경망이 매끄러운 함수를 사용하면 이런 국부 변화를 표현하기 어려울 수 있는데, 현재 결과에서는 에너지 보정과 구성식 회복을 함께 적용한 방법이 효과를 보였습니다.

다만 이 비교만으로 어떤 요소가 개선의 몇 퍼센트를 만들었는지 분리할 수는 없습니다. 시험공간, 에너지 조건, 미분장 회복이 함께 바뀌었기 때문입니다. 관측한 사실은 같은 새 입력에서 D의 평균 FEM 차이가 B보다 작다는 것입니다.

[다음 장 연결] 다음은 학습 때 보지 못한 더 큰 물성비에서도 이 효과가 유지되는지입니다.''',
'EN':'''Blue represents B, the model with global correction, and teal represents D, which adds the variational calculation. The first two categories measure flux and stress over the whole domain. The last two restrict the comparison to the near-interface region. Lower bars mean closer agreement with the same FEM reference.

Flux error falls from about 5.03 to 0.87 percent, and stress error from 3.90 to 0.74 percent. Relative to their starting errors, these are reductions of 82.7 and 80.9 percent. An error of 0.87 percent does not mean that only 0.87 percent of the heat flows. It describes the prediction discrepancy normalized by the magnitude of the FEM flux field.

The near-interface metrics also decrease substantially. Material properties change across the interface, so field gradients can change rapidly there. Such local behavior can be difficult for a smooth neural representation. The combined energy correction and constitutive recovery is effective in this evaluated setting.

However, this comparison does not assign a separate fraction of the gain to each ingredient. The trial space, energy condition, and derivative recovery change together. The supported observation is that D has a smaller mean FEM discrepancy than B on the same fresh inputs.

[Transition] We next test larger material ratios that lie outside the training range.'''
},
{
'slide':9,'seconds':100,
'KO':'''학습에서는 두 물성비를 1에서 10 사이에서 표본화했습니다. 이 장에서는 열전도도비와 탄성계수비를 모두 15로 설정합니다. 즉 원 안의 재료가 바깥보다 열을 더 잘 전달하고 더 높은 강성을 갖는 경우입니다. 단순히 학습 데이터를 다시 평가하는 것보다 어려운 외삽 시험입니다.

열유속 오차는 B의 13.45%에서 D의 2.84%로, 응력은 10.65%에서 1.99%로 감소했습니다. 감소율은 각각 78.9%와 81.3%입니다. 계면 근처에서도 열유속은 약 25.15%에서 2.71%, 응력은 약 24.59%에서 3.35%로 낮아졌습니다.

여기서 범위 밖이라는 말을 모든 종류의 새로운 문제로 확대하면 안 됩니다. 원형 개재물 하나와 기존 경계조건은 그대로이고 물성비를 바꾼 시험입니다. 여러 개의 개재물, 네모난 계면, 시간에 따른 변화, 다른 온도 경계까지 검증했다는 뜻은 아닙니다.

또한 물성비 15에서 좋아진 이유를 신경망이 물리를 완벽히 학습했기 때문이라고 단정하지 않습니다. D는 입력마다 실제 에너지 계산을 추가합니다. 따라서 학습된 예측을 물리적 계산으로 다시 수정한 효과로 해석하는 것이 정확합니다.

[다음 장 연결] 평균값만으로는 차이가 어디서 발생하는지 알기 어려우므로, 실제 공간 분포를 보겠습니다.''',
'EN':'''Training sampled both material ratios between one and ten. Here, both are set to fifteen. The inclusion therefore conducts heat more readily and is stiffer than the surrounding matrix. This is a material-extrapolation test, rather than another evaluation of the training inputs.

Flux error decreases from 13.45 percent for B to 2.84 percent for D, and stress error decreases from 10.65 to 1.99 percent. These correspond to reductions of 78.9 and 81.3 percent. Near the interface, flux error decreases from approximately 25.15 to 2.71 percent and stress error from 24.59 to 3.35 percent.

The scope of extrapolation is specific. We retain one circular inclusion and the same external boundary conditions while changing the material ratios. These results do not establish performance for multiple inclusions, noncircular interfaces, time-dependent problems, or new thermal boundary conditions.

Nor should we interpret the result as proof that the neural network has perfectly learned the physics. D performs an additional energy-based calculation for each input. The evidence supports correcting a learned prediction with a physical solve.

[Transition] To see where differences occur, we now move from aggregate numbers to spatial field distributions.'''
},
{
'slide':10,'seconds':110,
'KO':'''열은 비교 방법, 행은 물리량입니다. 왼쪽은 FEM, 가운데는 B, 오른쪽은 D입니다. 위 행은 수평 열유속, 아래 행은 수평 방향의 정상응력입니다. 같은 행에서는 세 그림에 동일한 색 범위를 적용했으므로 직접 비교할 수 있습니다. 다만 위 행과 아래 행은 서로 다른 물리량이므로 같은 색이라고 같은 수치 의미를 갖지는 않습니다.

[위 행 지시] 원 안쪽에서 높은 수평 열유속이 나타나고 주변에서는 흐름이 달라집니다. B는 원의 상하 부분에 더 강한 띠 모양 변화가 보이며, D에서는 FEM에 가까워집니다. 색의 변화가 원의 위치와 어떤 관계를 갖는지 먼저 보고, 그다음 수치 차이를 해석하면 됩니다.

[아래 행 지시] 정상응력은 특정 면에 수직으로 작용하는 내부 힘을 나타냅니다. 음의 값은 이 부호 규약에서 압축 방향의 성분을 뜻합니다. 여기서는 원 안과 주변의 응력 대비가 중요합니다. D가 주요 분포를 더 잘 따라가지만 색이 비슷하다고 모든 점의 응력이 같다는 뜻은 아닙니다.

이 사례는 새 OOD 집합의 첫 번째 사례로 미리 지정했습니다. 결과가 가장 예쁜 사례만 골라 보여주는 방식이 아닙니다. 본 보고서에는 나머지 성분까지 여덟 개 전체를 같은 원칙으로 제시하고, 각 그림 아래에 해당 사례의 정량 비교표를 붙였습니다.

[다음 장 연결] 다음 차이 그림은 색상만으로 작게 보이는 편차를 직접 드러냅니다.''',
'EN':'''Columns represent methods and rows represent physical quantities. FEM is on the left, B in the middle, and D on the right. The upper row shows horizontal heat flux; the lower row shows horizontal normal stress. All three panels within a row share the same color limits. The two rows describe different quantities, so identical colors across rows do not imply identical physical values.

[Point to the upper row.] Horizontal heat flux is elevated inside the inclusion, and the surrounding flow is redistributed. B shows stronger band-like variations near the upper and lower parts of the circle. D is closer to the FEM pattern. It is useful to identify where these structures occur before judging their magnitudes.

[Point to the lower row.] Normal stress is an internal force component perpendicular to a surface. Negative values indicate compression under the adopted sign convention. Here, the contrast between the inclusion and matrix matters. D follows the principal distribution more closely, but similar colors do not imply pointwise equality.

The displayed input is the prespecified first case of the fresh OOD set, not a case selected because it produces the most favorable image. The report covers all eight components and places a corresponding numerical table beneath each full-field figure.

[Transition] Signed difference maps make the remaining discrepancies more explicit.'''
},
{
'slide':11,'seconds':100,
'KO':'''이번에는 장 자체가 아니라 예측값에서 FEM 값을 뺀 차이를 보여줍니다. 위는 B의 차이, 아래는 D의 차이이고, 왼쪽은 수평 열유속, 오른쪽은 수평 정상응력입니다. 빨강은 예측값이 FEM보다 크다는 뜻이고, 파랑은 더 작다는 뜻입니다. 응력이 음수인 영역에서는 값이 더 크다는 표현이 절댓값이 더 크다는 뜻과 다를 수 있다는 점에 주의해야 합니다.

같은 성분에서는 B와 D에 같은 대칭 색 범위를 사용했습니다. 따라서 D의 차이가 작은 모습을 보여주기 위해 D에만 유리한 범위를 사용한 것이 아닙니다. 표시 범위는 모든 값의 최대 절댓값으로 정했고 큰 차이를 백분위 기준으로 잘라내지 않았습니다.

잔여 차이는 주로 계면 가까이에 모여 있습니다. D에서는 그 크기가 작아지지만 완전히 사라지지는 않습니다. 이 그림의 숫자는 무차원 직접 차이이며 앞의 막대그래프에서 사용한 백분율 오차와 다릅니다.

평균 오차는 영역 전체의 차이를 하나로 요약하고, 차이 그림은 어디에서 어떤 방향의 편차가 발생하는지 보여줍니다. 두 자료를 함께 봐야 모양의 유사성과 수치의 일치를 구분할 수 있습니다.

[다음 장 연결] 이제 이 개선에 신경망이 얼마나 기여했는지 확인하겠습니다.''',
'EN':'''These panels show prediction minus FEM, rather than the fields themselves. B is in the upper row and D in the lower row. Horizontal heat flux is on the left and horizontal normal stress on the right. Red means that the predicted numerical value is larger than FEM; blue means it is smaller. For a negative stress, a larger numerical value is not necessarily a larger absolute magnitude.

Within each component, B and D share one symmetric color range. We have not rescaled D separately to make its differences appear smaller. The limits use the maximum absolute difference across all displayed values, with no percentile clipping of large deviations.

Residual differences concentrate near the interface. They become smaller with D but do not vanish. The colorbar numbers are nondimensional direct differences, not the percentage errors used in the bar charts.

An aggregate error summarizes the size of a discrepancy over the domain. A difference map reveals its location and sign. Together, they distinguish agreement in spatial pattern from agreement in numerical magnitude.

[Transition] We now ask how much of the improvement actually depends on the neural prediction.'''
},
{
'slide':12,'seconds':130,
'KO':'''청록색은 D이고, 갈색은 신경망 방향을 제거한 변분해입니다. 두 방법은 같은 명시적 시험함수와 에너지 원리를 사용합니다. 차이는 기존 신경망 예측을 수정 방향 하나로 포함하는지입니다. 이 대조군은 신경망 없이도 변분 계산 자체가 얼마나 잘 작동하는지 보기 위해 필요합니다.

두 색의 막대가 모두 낮다는 점을 먼저 봐야 합니다. 앞에서 B에 비해 크게 좋아진 결과의 상당 부분은 신경망을 새로 학습한 효과가 아니라, 추가한 변분 계산과 표현 공간에서 옵니다. 신경망 없는 해도 높은 정확도를 보인다는 사실이 그 해석을 뒷받침합니다.

학습 범위 밖에서는 D가 전체 열유속과 응력에서 대조군보다 각각 약 12.6%, 19.1% 작은 오차를 보였습니다. 그러나 계면 열유속은 반대로 약 2.693%에서 2.713%로 증가했습니다. 상대적인 악화율로는 약 0.8%입니다. 신경망을 포함했다고 모든 지표가 항상 좋아지는 것은 아닙니다.

이처럼 작은 차이를 해석할 때는 FEM 참조의 격자 민감도도 고려해야 합니다. 따라서 현재 연구의 결론은 신경망이 반드시 필요하다는 주장이 아니라, 물리적 보정이 효과적이며 신경망의 추가 이득은 항목별로 제한적이라는 것입니다.

[다음 장 연결] 높은 정확도를 얻기 위해 어떤 계산 비용과 조건의 변화가 있었는지 보겠습니다.''',
'EN':'''Teal is D. Brown is the variational solver with the neural direction removed. Both use the same analytic trial functions and energy principles. The difference is whether the existing neural prediction is included as an additional direction. This control is necessary to determine how well the variational calculation works without the neural contribution.

The first observation is that both sets of bars are low. Much of the large gain over B therefore comes from the added variational computation and trial space, rather than from newly trained neural knowledge. The strong performance of the no-neural control supports that interpretation.

On out-of-range inputs, D gives approximately 12.6 percent lower global flux error and 19.1 percent lower stress error than the control. Near-interface flux goes the other way: it increases from approximately 2.693 to 2.713 percent, a relative deterioration of about 0.8 percent. Including the neural direction does not improve every metric.

Small differences should also be considered alongside sensitivity of the FEM reference. Consequently, our conclusion is not that the neural component is indispensable. The evidence supports effective physical correction, while the incremental value of the neural direction is limited and metric-dependent.

[Transition] We next account for the extra cost and the changed treatment of interface conditions.'''
},
{
'slide':13,'seconds':110,
'KO':'''왼쪽은 입력 하나에 필요한 추가 계산 시간입니다. 준비 시간은 입력에 맞는 보정 계수를 계산하는 과정이고, 전장 평가는 같은 FEM 요소 중심에서 여덟 개 출력을 모두 계산하는 과정입니다. 같은 CPU 2스레드에서 기록한 값이며, 최초 모델 로딩과 비교용 FEM 해석 시간은 제외했습니다.

D는 준비에 약 1.41초, 전장 평가에 약 6.33초가 필요합니다. B의 약 0.10초와 0.36초보다 큽니다. 신경망을 제거한 변분해는 그 중간 수준입니다. 따라서 이번 결과를 정확도와 속도가 동시에 좋아졌다고 설명하면 안 됩니다. 정확도 개선에 추가 계산 비용을 지불한 결과입니다.

[오른쪽 표 지시] 계면 전달조건은 두 재료의 접촉면에서 열과 힘이 끊기지 않고 전달되어야 한다는 조건입니다. 열이 경계에 축적되거나 경계 자체에 별도 힘이 없다는 설정에서는, 법선 열유속과 표면력이 양쪽에서 일치해야 합니다. jump는 양쪽 값의 차이를 뜻합니다.

B는 해당 조건을 출력 구조에서 강제로 만족하지만 D는 에너지의 약형 조건으로 처리하므로 점별 점프가 남습니다. 표의 수치는 백분율이 아니라 무차원 절댓값입니다. 평균 FEM 오차가 낮다는 것과 모든 점의 전달조건이 정확하다는 것은 별도의 주장입니다.

[다음 장 연결] 이 장점과 한계를 함께 고려해 결론을 정리하겠습니다.''',
'EN':'''The left chart shows additional computation per input. Setup means calculating correction coefficients for that input. Field evaluation means computing all eight outputs at the same FEM centroids. These recorded timings use a two-thread CPU and exclude initial model loading and the reference FEM solve.

D takes about 1.41 seconds for setup and 6.33 seconds for field evaluation, compared with about 0.10 and 0.36 seconds for B. The no-neural variational solver lies between them. We therefore cannot describe the result as simultaneous improvement in accuracy and speed. The greater accuracy is obtained with additional computation.

[Point to the table.] Interface transfer means that heat and force must pass consistently between the two materials. Without heat accumulation or a separate applied force at the contact surface, normal heat flux and traction should agree on its two sides. A jump is the difference between those traces.

B imposes these transfer conditions through its output construction. D treats them through the integrated, or weak, energy formulation, so pointwise jumps remain. The table contains nondimensional absolute values, not percentages. A low mean FEM error and exact satisfaction of transfer conditions at every point are separate claims.

[Transition] We can now summarize the benefits together with their limitations.'''
},
{
'slide':14,'seconds':70,
'KO':'''첫째, 계면에 한정된 보정을 전체 영역으로 넓히면 변위 편향은 줄어들었지만 열유속과 응력이 일관되게 개선되지는 않았습니다. 둘째, 에너지의 정류조건을 푸는 변분 보정과 구성식 회복을 함께 적용하면 새로운 입력에서 평균 FEM 차이가 크게 감소했습니다.

셋째, 그 개선을 신경망 자체의 우수성이나 속도 향상으로 바로 해석할 수는 없습니다. 신경망 없는 변분해도 정확했고, D는 입력마다 추가 선형계를 풀며 계면 전달을 점별로 강제하지 않습니다. 이 세 가지 결과를 함께 보고 판단해야 합니다.

후속 연구에서는 계면 전달조건을 더 직접적으로 만족하는 시험공간이나 혼합 변분식을 검토할 수 있습니다. 동시에 기저 개수를 줄이거나 필요한 곳에 적분점을 더 배치하여 비용을 낮추는 방향이 필요합니다. 개선된 방법의 가치는 같은 정확도와 같은 계산 예산에서 비교하는 것이 적절합니다.

[마무리] 뒤의 세 장은 여덟 개 출력의 세부 수치, 계산 설정과 FEM 민감도, 재현 자료입니다. 질문에 따라 해당 자료를 보충하겠습니다.''',
'EN':'''First, extending correction from the interface to the whole domain reduced displacement bias, but did not consistently improve flux and stress. Second, combining energy stationarity with constitutive recovery substantially reduced mean FEM discrepancies on fresh inputs.

Third, this improvement cannot be attributed directly to superior neural learning or faster inference. The no-neural variational solver was also accurate. D solves additional systems for every input and does not enforce pointwise interface transfer exactly. These observations should be considered together.

Future work should examine trial spaces or mixed variational formulations that preserve interface transfer more directly. Compressing the basis and adapting quadrature could reduce cost. The value of these modifications should be assessed at matched accuracy and computational budgets.

[Close] The final three slides provide all eight component metrics, numerical settings and FEM sensitivity, and reproducibility sources. I will use them as supporting material for questions.'''
},
{
'slide':15,'seconds':120,
'KO':'''이 표는 묶어서 보여주었던 물리량을 여덟 개 성분으로 나눈 결과입니다. T는 온도, qx와 qy는 수평·수직 열유속, ux와 uy는 수평·수직 변위입니다. sxx와 syy는 각 방향의 정상응력이고, sxy는 면을 따라 미끄러뜨리는 방향으로 작용하는 전단응력입니다. 전단응력은 물체를 당기거나 누르는 성분과 구분됩니다.

각 열의 백분율은 같은 정의로 계산했습니다. 예를 들어 qy의 분자는 수직 열유속 성분의 차이지만 분모는 전체 열유속 벡터의 FEM 크기입니다. qy 자체가 거의 영인 경우 그 값으로 직접 나누면 작은 차이도 매우 큰 백분율이 될 수 있어, 여기서는 그룹 기준을 고정했습니다. 이 지표는 qy 자체에 대한 상대 오차와는 다릅니다.

현재 표에서는 D의 여덟 개 성분 지표가 B보다 작습니다. 그렇다고 위치마다 모두 개선되었다는 뜻은 아닙니다. 또한 서로 다른 물리량의 백분율을 단순히 더해 전체 점수를 만들지는 않습니다. 온도, 열유속, 변위, 응력은 서로 다른 역할과 정규화 기준을 갖기 때문입니다.

[질문 대응] 특정 성분의 실제 값이 얼마나 다른지는 보고서의 직접 대입 표에서 FEM, B, D와 D−FEM을 확인할 수 있습니다. 그 값은 무차원 실제 차이이며 이 표의 백분율과 함께 해석합니다.''',
'EN':'''This table separates the grouped results into all eight components. T is temperature. The two q components are horizontal and vertical heat flux, and the two u components are displacement. The xx and yy stress components are normal stresses. The xy component is shear stress: a force component acting along a surface, rather than pulling or compressing it normally.

All columns follow one fixed definition. For example, the numerator for qy contains the vertical-flux discrepancy, but its denominator is the FEM norm of the full flux vector. Dividing directly by a nearly vanishing qy field could produce a very large percentage from a small difference. Group normalization avoids that denominator problem. It is distinct from a relative error normalized by qy alone.

D has smaller values than B for all eight metrics in this table. This does not imply improvement at every spatial point. We also do not add these percentages into a single overall score: temperature, flux, displacement, and stress play different roles and use different group scales.

[For questions] The report's point-substitution table lists actual FEM, B, and D values and the signed D-minus-FEM difference. Those nondimensional values complement the percentages shown here.'''
},
{
'slide':16,'seconds':150,
'KO':'''왼쪽 표는 변분 보정에서 사용한 함수와 적분 설정입니다. 전역 Legendre 함수는 영역 전체에 걸친 변화를, 계면 함수는 원 주변의 급격한 변화를, 조화함수는 원형 구조와 관련된 패턴을 표현하도록 사용했습니다. 이 함수들이 선형 결합되어 온도와 변위를 구성합니다.

Gauss 적분은 연속 영역의 적분을 선택된 점과 가중치의 합으로 근사하는 방법입니다. 재료 계면에서 물성이 바뀌므로 영역을 나누어 적분합니다. 고유값 절단은 거의 같은 역할을 하는 함수 때문에 선형계가 불안정해지는 것을 완화하기 위한 장치입니다. 이 값이 작을수록 무조건 정확하다는 뜻은 아닙니다.

오른쪽 표는 더 거친 FEM과 이번 참조 FEM 사이의 차이입니다. 학습 범위 밖 계면 열유속의 격자 차이는 약 1.426%입니다. 이것을 참조 FEM의 실제 오차가 정확히 1.426%라고 읽으면 안 됩니다. 두 근사해 사이의 차이일 뿐이며 정확해와의 차이에 대한 상한도 아닙니다.

앞서 D와 신경망 없는 변분해의 차이가 작았던 항목에서는 이런 참조 민감도를 특히 고려해야 합니다. 다른 한편으로 B에서 D로의 큰 변화와 작은 모델 간 순위를 같은 확실성으로 이야기해서도 안 됩니다. 더 세밀한 격자, 독립적인 기본 모델 seed, 추가 형상 시험이 남아 있습니다.

[질문 대응] 현재 공간은 개발 사례에서 선택했고 전역 최적 설정이라고 주장하지 않습니다. 적분을 더 세밀하게 한 계산에서는 보고 정밀도에서 결과가 유지되었지만, 기저를 늘렸다고 모든 계면 지표가 좋아지지는 않았습니다.''',
'EN':'''The left table lists the functions and quadrature settings used by the variational correction. Global Legendre functions represent broad spatial changes. Interface functions represent sharper changes near the circle. Harmonic functions capture patterns related to the circular geometry. Their linear combination forms the trial temperature and displacement fields.

Gauss quadrature approximates an integral by a weighted sum at selected points. We split the integration domain because material properties change across the interface. Spectral truncation removes nearly dependent directions that can make the linear system unstable. A smaller cutoff is not automatically more accurate.

The right table compares a coarser FEM mesh with the reference mesh. For out-of-range near-interface flux, the difference is about 1.426 percent. This is not a statement that the reference FEM has exactly 1.426 percent true error. It is the difference between two approximate solutions, not an upper bound on their errors relative to the exact solution.

This sensitivity matters particularly when D and the no-neural control differ only slightly. We should not assign the same certainty to a large B-to-D change and a small ranking difference between two accurate solvers. Finer reference meshes, independent base-model seeds, and additional geometries remain useful checks.

[For questions] The current trial space was selected on development cases and is not claimed to be globally optimal. Refined quadrature preserved results at the reported precision, but increasing basis size did not improve every interface metric.'''
},
{
'slide':17,'seconds':45,
'KO':'''첫 번째 문헌은 혼합 PINN을 이종 열역학 문제에 적용한 연구 배경입니다. 두 번째와 세 번째는 FNO와 PINO의 방법론적 배경이고, 네 번째는 에너지를 이용한 학습과 변분법의 관련 연구입니다. 다만 이번 D는 신경망을 에너지로 다시 학습하는 Deep Ritz와 동일한 알고리즘이 아니라, 고정된 신경망 방향을 포함한 선형 Rayleigh–Ritz 보정입니다.

아래 저장소에는 실행 코드, 저장된 실제 결과, 재현 노트북, 한·영 보고서와 발표자료가 있습니다. 그래프는 논문 그림을 복사한 것이 아니라 이번 프로젝트의 예측과 FEM 배열에서 작성했습니다. 표와 정량 그래프는 원자료에 연결되어 있고, 수정 가능한 그림과 LaTeX 수식 원본도 제공합니다.

[마무리 문장] 이상의 결과는 지정한 문제 범위에서 보정의 효과와 한계를 평가한 것입니다. 들어주셔서 감사합니다.''',
'EN':'''The first reference provides the background of mixed PINNs for heterogeneous thermo-mechanical problems. The second and third introduce FNO and PINO, and the fourth provides related work on energy-based learning. Our D correction is not the same algorithm as retraining a network with a Deep Ritz objective. It is a linear Rayleigh–Ritz correction that includes a frozen neural direction.

The repository contains implementation code, recorded results, a reproduction notebook, and bilingual reports and slides. Figures were generated from this project's predictions and FEM arrays, rather than copied from the motivating paper. Source data, editable figures, and LaTeX equation sources are provided.

[Closing sentence] These results assess the benefits and limitations of correction within the stated problem scope. Thank you.'''
}
]
from speaker_detail import extend
SCRIPTS=extend(SCRIPTS)
