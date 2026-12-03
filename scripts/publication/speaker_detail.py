"""Supplementary explanations embedded verbatim in PowerPoint notes."""
EXTRA=[
{'seconds':100,
 'KO':'''[표의 왼쪽 ID와 오른쪽 OOD를 가리킵니다.] 먼저 왜 단순히 학습을 오래 돌리는 방법에서 다른 보정법으로 넘어갔는지 설명하겠습니다. ID는 학습 범위 안의 새 입력이고, OOD는 학습 범위를 벗어난 물성 입력입니다. 이 표는 서로 다른 문제의 평균을 섞지 않고 같은 16개 입력에서 학습 연장 전후를 비교합니다.

기본 학습은 3천 회에서 3만 회로, 기저 학습은 천 회에서 만 회로 늘렸습니다. 열유속 오차는 줄었지만, OOD 계면 응력은 6.714%에서 13.869%로 오히려 커졌습니다. 이는 지금 구조에서는 반복 수 증가만으로 모든 장을 개선하지 못했다는 관찰입니다. GPU 때문에 나빠졌다고 말하는 것은 아닙니다. 장치와 학습량이 함께 바뀌었으므로 원인을 그렇게 분리할 수 없습니다.

[아래 문장으로 연결합니다.] 그래서 첫 개선에서는 보정 공간을 넓혔고, 이후에는 에너지 조건을 직접 풀었습니다. 학습 손실은 학습에 사용하는 방정식 잔차이고, 이 표는 독립적인 FEM 해와의 차이입니다. 서로 관련되지만 같은 지표가 아니므로 손실 곡선만으로 정확도를 판단하지 않았습니다.''',
 'EN':'''[Point to ID on the left and OOD on the right.] This table explains why we moved beyond simply training longer. ID denotes unseen inputs within the training range; OOD denotes material inputs outside that range. The before-and-after comparison uses the same 16 inputs.

Base training increased from 3,000 to 30,000 iterations and basis training from 1,000 to 10,000. Flux errors decreased, but OOD near-interface stress increased from 6.714% to 13.869%. Thus, more iterations did not improve every field in this configuration. This is not evidence that the GPU caused deterioration: device and budget changed together.

The next experiment therefore enlarged the correction space, followed by directly imposing energy stationarity. Training loss measures the residuals used for optimization, whereas this table measures disagreement with an independent FEM solution. They are related but different quantities, so we did not use the loss curve alone to establish accuracy.'''
},
{'seconds':100,
 'KO':'''[네 패널의 대각선을 가리킵니다.] 평균만 보면 몇 개의 좋은 사례가 전체 결과를 끌어내렸을 가능성이 있습니다. 이를 확인하기 위해 새 입력 24개를 각각 비교했습니다. 가로축은 B의 오차이고 세로축은 D의 오차입니다. 두 축은 같은 범위이므로 대각선 아래에 있으면 D가 더 정확합니다. 점 하나는 같은 입력에서 세 보정 seed를 평균한 값입니다.

ID와 OOD를 구분한 모든 점이 주요 지표에서 대각선 아래에 있습니다. 따라서 평균 개선이 일부 성공 사례에만 의존한 것은 아닙니다. 하지만 점들이 완벽한 해를 의미하지는 않습니다. 최악 사례의 계면 응력 오차는 여전히 5.746%이며, 가장 큰 열유속 오차는 다른 사례에서 발생합니다.

24개 입력에 세 번의 보정 학습을 적용했다고 해서 독립 입력이 72개가 되는 것은 아닙니다. 이 표본 크기의 구분과 함께 전체 사례의 수치를 CSV로 남겼습니다. 이 결과는 평가한 입력에서의 일관성을 보여주며, 모든 형상과 물성에 대한 보장은 아닙니다.''',
 'EN':'''[Point to the diagonal in each panel.] A mean could conceal a few failures or be dominated by a small number of successful cases. We therefore compare all 24 fresh inputs individually. The horizontal axis is B error and the vertical axis is D error. Both axes have the same limits; a point below the diagonal favors D. Each point averages three correction seeds for one input.

All cases improve on the principal metrics, so the mean gain is not confined to a few successful examples. Nevertheless, the worst near-stress error remains 5.746%, and the worst flux error occurs in a different case. These points do not imply exact solutions.

Three correction seeds on 24 inputs do not constitute 72 independent inputs. All case values are retained in the CSV. The result supports consistency within the evaluated cases, not a guarantee over unrestricted geometries and material properties.'''
},
{'seconds':110,
 'KO':'''이 표는 모델에 실제로 다른 변수를 넣었을 때의 결과입니다. 전체 입력 좌표와 반지름, 물성비는 보고서 표에 같이 제시했습니다. E01은 두 재료가 같은 균질재이고, E02는 중심에 놓인 기준 사례입니다. E03에서 E05는 원의 위치를 옮기고, E06과 E07은 반지름을 바꿉니다. E08부터 E11까지는 열전도도나 탄성계수를 바꿉니다.

열유속은 열이 흐르는 방향과 크기이고 응력은 재료 내부 힘의 분포입니다. 따라서 두 장을 함께 보아야 열 문제의 개선이 역학에도 이어지는지 판단할 수 있습니다. 표의 모든 값은 같은 사례의 FEM 해와 비교한 백분율이며, B와 D의 분모도 같습니다.

균질재에서 D의 열유속 오차는 약 0.000124%로 매우 작지만 응력은 0.174%로 남습니다. 슬라이드에서 소수 셋째 자리까지 표시한 0.000을 완전한 영으로 읽으면 안 됩니다. 이 실험은 지정한 위치·크기·물성의 확장을 확인하며, 원이 아닌 형상이나 여러 개의 개재물까지 검증한 것은 아닙니다. 보정 seed는 7로 고정했습니다.''',
 'EN':'''This table tests actual changes in the model inputs. The report also lists the complete center coordinates, radius, and material ratios. E01 is homogeneous and E02 is the centered anchor. E03–E05 move the inclusion; E06–E07 vary its radius. E08–E11 change conductivity or elastic stiffness.

Heat flux measures heat transport, while stress describes internal force distribution. Both are needed to assess whether thermal improvement carries over to mechanics. Every percentage compares the method with FEM on the same case, using the same denominator for B and D.

For the homogeneous case, D flux error is about 0.000124%, while stress error remains 0.174%. A displayed 0.000 is rounded, not exactly zero. The tests support these specified extensions in position, size, and material properties; they do not validate noncircular geometries or multiple inclusions. The correction seed is fixed at 7.'''
},
{'seconds':110,
 'KO':'''[main과 no-interface 행을 먼저 비교합니다.] 개선을 보였다는 사실 다음에는 무엇이 개선을 만들었는지 확인해야 합니다. 여기서는 두 개발 사례에서 계산 설정을 바꿉니다. main은 본 설정, refined는 적분을 더 촘촘히 계산한 경우, larger는 해를 표현하는 함수를 늘린 경우, no-interface는 계면을 표현하는 보강 함수를 제거한 경우입니다.

OOD 사례에서 계면 함수를 없애면 계면 응력 오차가 3.962%에서 32.357%로 커집니다. 이 비교는 계면을 표현하는 함수가 중요하다는 근거입니다. 반면 함수를 더 늘려도 모든 결과가 좋아지지는 않습니다. 전체 응력은 개선되지만 계면 응력은 4.032%로 조금 증가합니다. 따라서 자유도를 많이 쓰는 것과 원하는 국부 정확도를 얻는 것은 같은 문제가 아닙니다.

적분을 더 촘촘히 한 결과는 표시 정밀도에서 일치합니다. 이는 해당 두 사례의 적분 안정성을 확인한 것이지 참해 수렴을 증명한 것은 아닙니다. 두 사례는 개발용이며, 새로운 시험집합을 보고 설정을 다시 고른 결과가 아닙니다. 신경망 자체의 기여는 앞의 신경망 없는 대조군으로 따로 판단해야 합니다.''',
 'EN':'''[Compare main with no-interface first.] After establishing improvement, we ask which part of the method produces it. Two development cases are evaluated with the main setting, refined quadrature, a larger function space, and removal of interface enrichment.

For the OOD case, removing interface functions increases near-stress error from 3.962% to 32.357%. This supports their importance for representing interface behavior. Increasing the total number of functions, however, does not improve every quantity: global stress improves while near-stress error increases slightly to 4.032%. More degrees of freedom do not automatically yield better local accuracy.

Refined quadrature agrees at the displayed precision. This checks integration stability on these two cases; it does not prove convergence to the exact solution. They are development cases, and settings were not retuned using the fresh test outcomes. The incremental contribution of the neural direction must still be judged using the no-neural control discussed earlier.'''
}]

def extend(scripts):
 scripts[0]['KO']+='\n\n연구의 흐름은 세 질문으로 이어집니다. 오래 학습하면 충분한가, 보정 공간을 넓히면 충분한가, 그리고 물리 에너지를 직접 풀면 무엇이 달라지는가입니다. 결과를 먼저 보여주기보다 이 질문마다 대응하는 실험 근거를 연결하겠습니다.'
 scripts[0]['EN']+='\n\nThe argument follows three questions: Is longer training sufficient? Is a larger correction space sufficient? What changes when physical energy stationarity is solved directly? Each question is tied to a corresponding experiment.'
 scripts[4]['KO']+='\n\n입력 정보를 추가한 C에서는 열전도도비를 5로 고정하고 탄성계수비만 바꾸어도 열유속이 최대 0.229% 변했습니다. 열에서 역학으로만 연결되는 이 문제에서는 열해가 강성에 의존하지 않아야 합니다. 이 검사는 불필요한 입력 의존성을 보여주지만, C의 모든 오차 원인을 증명한 것은 아닙니다.'
 scripts[4]['EN']+='\n\nIn C, changing only the elastic ratio while fixing conductivity at 5 changes flux by up to 0.229%. Heat should be independent of stiffness in this one-way problem. This probe exposes unnecessary input dependence without proving the cause of all C errors.'
 scripts[16:16]=EXTRA
 for i,s in enumerate(scripts,1):s['slide']=i
 for s in scripts:
  s['KO']=s['KO'].replace('뒤의 세 장','뒤의 보충 자료').replace('15–17장','15–21장')
  s['EN']=s['EN'].replace('15–17','15–21').replace('last three slides','supplementary slides')
 return scripts
