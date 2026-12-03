"""Connect hypotheses to recorded experiments and expose case-level evidence."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
D=json.loads((ROOT/'deliverables/data/detail_evidence.json').read_text(encoding='utf-8'))

def augment(body,lang):
 from report_content import p,h,fig,table,pick,E,NAMES
 t=lambda k,e:pick(k,e,lang)
 keys=E['keys']; fmt=lambda x:f'{x:.3f}'
 research=[h('1.1 연구 질문과 검증의 연결','1.1 Research questions and evidence',lang),
 p('본 연구는 학습량의 부족, 보정 공간의 제약, 그리고 물리적 정합성을 순서대로 검토한다. 먼저 기존 구조의 학습을 연장하여 단순한 반복 수 증가로 충분한지 확인한다. 이후 국부 보정 A에 전역 방향을 더한 B를 구성하고, 형상·물성 정보를 추가한 C와 비교한다. 마지막으로 B의 예측을 고정한 채 에너지 정류조건을 푸는 D를 도입한다. 이 순서는 각 실험의 실패 또는 한계를 다음 개선의 검증 질문으로 연결한다.',
 'The study examines insufficient training, restrictions of the correction space, and physical consistency in sequence. Extended training first tests whether additional iterations suffice. Global directions are then added to the local correction A to form B, which is compared with the geometry- and material-conditioned model C. Finally, D solves energy stationarity with B frozen. Each observed limitation motivates a distinct question for the next experiment.',lang),
 table(t('표 X1. 연구 질문과 대응 실험','Table X1. Research questions and corresponding evidence'),[t('검증 질문','Question'),t('비교와 관찰','Comparison and observation'),t('해석 범위','Scope of inference')],[
 [t('반복 수 증가로 충분한가?','Are more iterations sufficient?'),t('같은 16개 입력의 연장 전후','Before/after on the same 16 inputs'),t('장별 효과; 장치 효과는 분리 불가','Field-dependent effect; device confounded')],
 [t('전역 편향을 줄일 수 있는가?','Can global bias be reduced?'),'A → B → C',t('구조별 오차와 열해의 독립성','Architecture errors and thermal invariance')],
 [t('물리 정합성이 개선되는가?','Does physical consistency improve?'),'B → D',t('새 입력 24개, 전장 및 계면','24 fresh inputs; global and interface fields')],
 [t('신경망이 꼭 필요한가?','Is the neural direction necessary?'),'D / Ritz only',t('추가 기여와 계산 비용을 분리','Separate marginal contribution and cost')],
 [t('다른 입력에도 적용되는가?','Does the method extend to other inputs?'),t('위치·반지름·물성 11건','11 position/radius/material cases'),t('평가한 입력에서만 확인','Evidence limited to evaluated inputs')]], [1.65,2.2,2.45]),
 p('수치 감소는 동일 입력·동일 지표 내에서 비교한다. 기준 학습 실험, 첫 보정 실험(seed 202612031), 변분 실험(seed 202612032)의 시험집합을 하나의 연속적인 개선 곡선으로 연결하지 않는다. A·B·D의 반복 실험은 보정 학습 seed를 바꾼 것이며, 독립적인 기본 신경망을 여러 번 학습한 결과는 아니다.',
 'Numerical reductions are evaluated within matched inputs and metrics. The baseline study, first correction study (test seed 202612031), and variational study (test seed 202612032) must not be combined into a single improvement curve. Replicates for A, B, and D vary correction-training seeds; they are not independently retrained base networks.',lang),
 p('이하에서는 계산 조건과 지표를 먼저 명시하고, 각 가설에 대한 결과를 표와 그림으로 제시한다. 평균 비교에 더해 개별 사례와 실패하는 지표를 제시하여, 개선의 크기와 적용 범위를 함께 판단한다.',
 'The following sections specify settings and metrics before presenting evidence for each question. Case-level results and metrics that fail to improve accompany aggregate means, allowing both the magnitude and scope of the improvement to be assessed.',lang)]
 baseline=[h('2.4 학습 연장으로 충분한가?','2.4 Is extended training sufficient?',lang),
 p('동일한 16개 입력에서 기존 Proposed 모델의 연장 전후를 비교하였다. 기본 학습과 기저 학습을 각각 10배로 늘렸지만 모든 장에서 개선되지는 않았다. 표의 값은 FEM 대비 상대 L2 오차이며, 열은 개선되더라도 역학과 계면 응력이 함께 개선되는 것은 아님을 보여준다.',
 'The previous Proposed model is compared before and after extending training on the same 16 inputs. Base and basis iterations were both increased tenfold, but improvement was not uniform across fields. Relative L2 errors against FEM show that better thermal predictions do not necessarily imply better mechanics or near-interface stress.',lang),
 table(t('표 X2. 동일 입력에서의 학습 연장 전후','Table X2. Matched-input comparison before and after extended training'),[t('물리량','Field'),'ID before (%)','ID after (%)','OOD before (%)','OOD after (%)'],[[label]+[fmt(D['baseline'][phase][group][k]) for group in ['ID','OOD15'] for phase in ['before','extended']] for k,label in zip(keys,NAMES[lang])]),
 p('OOD15의 계면 응력은 6.714%에서 13.869%로 증가하였다. 이는 추가 반복만으로 국부 전달 오차가 해소되지 않았다는 직접적인 관찰이다. 학습 장치와 학습량이 동시에 달라졌으므로 GPU 자체의 효과나 악화의 단일 원인을 확정할 수 없다. 손실 감소 또한 FEM 오차의 단조 감소를 보장하지 않는다.',
 'OOD15 near-interface stress increases from 6.714% to 13.869%. This directly shows that additional iterations alone did not remove the local discrepancy. Because device and training budget changed together, neither a GPU effect nor a unique cause of deterioration can be isolated. Decreasing training loss also does not guarantee monotonically decreasing FEM error.',lang),
 table(t('표 X3. 연장 학습 후 네 기본 모델의 전체 비교','Table X3. All four base models after extended training'),['Set / model','T (%)','q (%)','u (%)','σ (%)','near q (%)','near σ (%)'],[[v['group']+' / '+v['model']]+[fmt(v[k]) for k in keys] for v in D['final_base']], [1.4,.8,.8,.8,.8,.85,.85]),
 p('따라서 다음 단계에서는 반복 수를 다시 늘리는 대신, 보정이 작용하는 공간을 바꾸었다. A는 계면 주변에 한정된 보정이고 B는 영역 전체의 방향을 추가한다. 이 설계는 전역 변위 편향을 줄일 수 있는지 검증하기 위한 것이다.',
 'The next experiment therefore changes the correction space. A acts locally near the interface, whereas B adds directions over the full domain. This design tests whether a global displacement bias can be reduced.',lang)]
 abc=[h('4.1.1 구조 비교와 물리 독립성 검사','4.1.1 Architecture comparison and invariance check',lang),
 table(t('표 X4. 첫 보정 실험의 장별 평균 오차','Table X4. Fieldwise mean errors in the first correction study'),['Set / model','T (%)','q (%)','u (%)','σ (%)','near q (%)','near σ (%)'],[[g.replace('new_','')+' / '+label]+[fmt(E['abc'][g][m][k]['mean']) for k in keys] for g in ['new_ID','new_OOD15'] for m,label in [('high_local','A'),('global_local','B'),('conditioned','C')]], [1.25,.8,.8,.8,.8,.9,.95]),
 fig('correction_validation_'+lang,'그림 X1. A·B·C의 검증 물리 손실. 500회마다 기록한 세 보정 seed의 평균이며 FEM 오차가 아니다.','Figure X1. Validation physics loss for A, B, and C. Means of three correction seeds recorded every 500 iterations; these are not FEM errors.',lang,6.2),
 p('전역 방향은 변위를 개선하지만 미분장인 열유속·응력의 우위를 보장하지 않는다. C에 입력 정보를 더 주는 것 역시 모든 지표를 개선하지 않았다. 이를 검토하기 위해 열전도도비를 5로 고정하고 탄성계수비만 1, 5, 10, 20으로 바꾸었다. 일방향 연성에서는 이 변화가 열해에 영향을 주지 않아야 한다.',
 'Global directions improve displacement without ensuring better derivative fields. Additional conditioning in C likewise does not improve every metric. To examine physical independence, the conductivity ratio was fixed at 5 while the elastic ratio varied over 1, 5, 10, and 20. In one-way coupling this change should leave the thermal solution unchanged.',lang),
 table(t('표 X5. 탄성계수비 변경에 따른 열해의 최대 변화','Table X5. Maximum thermal change when varying only elastic ratio'),['Model','ΔT (%)','Δq (%)'],[[{'high_local':'A','global_local':'B','conditioned':'C'}[v['model']],fmt(v['T']),fmt(v['q'])] for v in D['invariance']]),
 p('A와 B의 변화는 기록 정밀도에서 0이지만 C에서는 온도 0.174%, 열유속 0.229%의 변화가 나타났다. 이는 C에 불필요한 입력 의존성이 존재함을 시사한다. 다만 이 검사만으로 C의 모든 오차 원인을 설명할 수는 없다. 다음 단계는 입력 추가보다 에너지 정류조건의 직접 만족에 초점을 둔다.',
 'A and B show zero change at recorded precision, whereas C changes by 0.174% in temperature and 0.229% in flux. This indicates an unnecessary input dependence in C, without establishing the cause of all its errors. The next step focuses on direct energy stationarity rather than further conditioning.',lang)]
 paired=[h('5.2.1 평균 개선은 개별 사례에서도 유지되는가?','5.2.1 Does the mean gain hold for individual cases?',lang),
 fig('paired_cases_'+lang,'그림 X2. 새 입력 24개에서 B와 D의 대응 비교. 각 점은 세 보정 seed의 사례 평균이며 점선 아래가 D의 개선을 뜻한다.','Figure X2. Paired B–D comparison on 24 fresh inputs. Each point is a case mean over three correction seeds; points below the diagonal favor D.',lang,5.4),
 table(t('표 X6. 사례별 개선 횟수와 D의 분포','Table X6. Per-case wins and distribution of D errors'),[t('물리량','Field'),t('개선 사례','Wins'),'Median (%)','Maximum (%)'],[[label,str(D['paired_stats'][k]['wins'])+'/24',fmt(D['paired_stats'][k]['median']),fmt(D['paired_stats'][k]['max'])] for k,label in zip(keys,NAMES[lang])]),
 p('D는 24개 사례 모두에서 주요 장 지표를 개선하였다. 그러나 평균이 낮더라도 최대 계면 응력 오차는 5.746%로 남는다(fresh_OOD15_008). 최대 열유속 오차 4.546%는 다른 사례(fresh_OOD15_003)에서 발생한다. 따라서 단일 대표 그림이나 전체 평균만으로 모든 입력의 정확도를 대변할 수 없다. 이 24개 사례는 72개의 독립 입력으로 계산하지 않는다.',
 'D improves the principal field metrics on all 24 cases. Nevertheless, the largest near-stress error remains 5.746% (fresh_OOD15_008), while the largest flux error, 4.546%, occurs in a different case (fresh_OOD15_003). Neither one field map nor a global mean represents accuracy for every input. These 24 cases are not counted as 72 independent inputs.',lang)]
 extensions=[h('5.6 위치·반지름·물성의 확장 검사','5.6 Extension across position, radius, and material ratios',lang),
 p('다음 11개 입력은 위치, 크기 및 물성의 변화에 대한 직접 검사이다. B와 D에 같은 입력을 대입하고 같은 FEM 해와 비교하였다(seed 7). 아래 입력의 순서는 (cₓ, cᵧ, R, kᵢ/kₘ, Eᵢ/Eₘ)이며, 모든 값은 무차원이다. 위치 외삽과 물성 외삽을 새로운 형상군 전체에 대한 검증으로 확대 해석하지 않는다.',
 'These 11 direct tests vary position, size, and material properties. B and D receive identical inputs and are compared with the same FEM solution (seed 7). Inputs are ordered as (cₓ, cᵧ, R, kᵢ/kₘ, Eᵢ/Eₘ); all are dimensionless. Position or material extrapolation should not be interpreted as validation across unrestricted geometry families.',lang),
 table(t('표 X7. 확장 입력과 동일 사례의 비교','Table X7. Extension inputs and matched-case comparisons'),['Case',t('입력','Input'),'B q (%)','D q (%)','B σ (%)','D σ (%)'],[[v['code'],' / '.join(f'{x:g}' for x in v['a'])]+[fmt(v[m][k]) for k in ['global_q','global_s'] for m in ['B','D']] for v in D['extensions']], [.5,2.35,.85,.85,.85,.85]),
 p('E01은 균질재, E02는 기준 입력, E03은 범위 내 위치 변화, E04–E05는 좌우 위치 외삽, E06은 작은 반지름, E07은 큰 반지름 외삽이다. E08은 범위 내 열전도도 변화이며, E09–E11은 각각 높은 열전도도비, 높은 탄성계수비, 낮은 열전도도비에 해당한다.',
 'E01 is homogeneous; E02 is the anchor; E03 changes position within range; E04–E05 extrapolate position left and right; E06 uses a smaller radius; and E07 extrapolates to a larger radius. E08 changes conductivity within range; E09–E11 respectively test high conductivity, high stiffness, and low conductivity.',lang),
 p('균질재에서 D의 열유속 오차는 약 0.000124%로 매우 작지만 응력은 0.174%이다. 서로 다른 장의 수치 수준을 동일한 의미로 해석해서는 안 된다. 표의 소수 셋째 자리에서 0.000으로 표시되는 값도 정확한 영을 뜻하지 않는다. 모든 사례의 여섯 지표와 입력은 all_case_summary.csv에 제공한다.',
 'For the homogeneous case, D has a very small flux error of approximately 0.000124%, while stress error is 0.174%. Error levels across different fields should not be treated as equivalent. A displayed value of 0.000 at three decimals is not an exact zero. Inputs and all six metrics for every case are provided in all_case_summary.csv.',lang)]
 sensitivity=[h('6.1 변분 공간의 어떤 요소가 기여하는가?','6.1 Which elements of the variational space contribute?',lang),
 p('변분 보정의 개선 원인을 검토하기 위해 두 개발 사례에서 적분 정밀도, 기저 크기, 계면 보강 함수의 유무를 바꾸었다. 이는 새 시험집합의 결과를 이용한 재조정이 아니며, 두 사례만으로 일반적인 최적 기저를 결정할 수 없다.',
 'Quadrature resolution, basis size, and interface enrichment were varied on two development cases to examine the mechanism of variational correction. This is not retuning on the fresh test set, and two cases cannot establish a generally optimal basis.',lang),
 table(t('표 X8. 두 개발 사례의 변분 설정 민감도','Table X8. Variational-setting sensitivity on two development cases'),['Case / setting','q (%)','u (%)','σ (%)','near q (%)','near σ (%)'],[[v['case']+' / '+v['setting']]+[fmt(v[k]) for k in keys[1:]] for v in D['sensitivity']], [2.1,.85,.85,.85,.85,.85]),
 p('계면 함수를 제거하면 OOD 개발 사례의 계면 응력 오차가 3.962%에서 32.357%로 증가한다. 반면 기저를 늘리면 전체 응력 오차는 감소하지만 계면 응력은 4.032%로 소폭 증가한다. 따라서 전체 공간의 확장과 계면 정확도는 동일하지 않다. 적분 정밀도를 높인 결과가 표시 정밀도에서 일치한다는 사실은 이 두 사례의 적분 안정성을 뒷받침하며, FEM 참해에 대한 수렴 증명은 아니다.',
 'Removing interface enrichment raises near-stress error from 3.962% to 32.357% on the OOD development case. Enlarging the basis decreases global stress error but slightly increases near-stress error to 4.032%. A larger space therefore does not guarantee better interface accuracy. Agreement at displayed precision under refined quadrature supports integration stability on these two cases; it is not proof of convergence to the exact FEM solution.',lang),
 table(t('표 X9. D에서 고정 신경망 방향의 계수','Table X9. Coefficients of the frozen neural directions in D'),['Set / coefficient','Mean','Minimum','Maximum'],[[v['group'].replace('fresh_','')+' / '+v['field']]+[fmt(v[k]) for k in ['mean','min','max']] for v in D['amplitudes']]),
 p('신경망 계수는 무차원이며 백분율 기여도나 설명력으로 해석하지 않는다. 시험함수의 크기와 상관관계에 따라 계수가 달라질 수 있기 때문이다. 신경망의 실질적 기여에 대한 판단은 앞의 신경망 없는 대조군과의 동일 조건 비교에 근거한다. 큰 B–D 개선을 신경망 가중치 자체의 개선으로 표현하지 않는다.',
 'These coefficients are dimensionless, not percentages of explained response or contribution, because they depend on trial-function scaling and correlations. The substantive neural contribution is assessed by the matched no-neural control. A large B-to-D improvement must not be attributed to improved neural weights.',lang)]
 # Insert at logical boundaries in the existing, deliberately paginated manuscript.
 additions={0:[research],3:[baseline],5:[abc],8:[paired],11:[extensions],12:[sensitivity]}
 out=[]
 for i,page in enumerate(body):out.append(page);out.extend(additions.get(i,[]))
 return out
