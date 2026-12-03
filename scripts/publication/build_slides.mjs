/** Bilingual conference decks with native charts, tables, and embedded data. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
import {Presentation,PresentationFile} from '@oai/artifact-tool';

const ROOT=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'../..');
const RT=process.env.CODEX_ARTIFACT_RUNTIME || 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1119-907-0_26.1119.907.0_x64__3k8sg7r9htsxt/dependencies';
process.env.RUNTIME_NODE_MODULES ||= path.join(RT,'node/node_modules');
const SKILL=process.env.CODEX_PRESENTATIONS_SKILL || 'C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1119.11507/skills/presentations';
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(SKILL,'container_tools/artifact_tool_utils.mjs')).href);
const E=JSON.parse(await fs.readFile(path.join(ROOT,'deliverables/data/evidence.json'),'utf8'));
const DETAIL=JSON.parse(await fs.readFile(path.join(ROOT,'deliverables/data/detail_evidence.json'),'utf8'));
const SPEAKERS=JSON.parse(await fs.readFile(path.join(ROOT,'deliverables/data/speaker_scripts.json'),'utf8'));
const history=JSON.parse(await fs.readFile(path.join(ROOT,'results/gpu_10x/training_history.json'),'utf8'));
const STYLE=JSON.parse(await fs.readFile(path.join(ROOT,'scripts/publication/style.json'),'utf8'));
const C=STYLE.models;
const LABEL={proposed:'Previous',high_local:'A',global_local:'B',conditioned:'C',ritz:'D',ritz_only:'Ritz only'};
const rev=process.env.PUBLICATION_BUILD_ID || 'v1';
const ROOTURL='https://github.com/JIN9811/AM_Project_PINO/tree/2ebb0b994ea0d8f168766963ad2e43c10ff87b52/';
const SVG=path.join(ROOT,'deliverables/figures');
async function image(slide,name,left,top,width,height) {
  const b=await fs.readFile(path.join(ROOT,'runs/publication/vector_previews',name+'.svg'));
  const match=b.toString('utf8').match(/viewBox="0 0 ([\d.]+) ([\d.]+)"/);
  const ratio=Number(match[1])/Number(match[2]);
  const fitWidth=Math.min(width,height*ratio),fitHeight=fitWidth/ratio;
  left+=(width-fitWidth)/2;top+=(height-fitHeight)/2;width=fitWidth;height=fitHeight;
  slide.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/svg+xml',alt:name,
    fit:'contain',position:{left,top,width,height}});
}

async function build(lang){
  const ko=lang==='KO'; const t=(k,e)=>ko?k:e; const font=ko?'Malgun Gothic':'Arial';
  const P=Presentation.create({slideSize:{width:1280,height:720}});
  const charts=[],tables=[],equations=[];
  function txt(s,text,x,y,w,h,size=22,bold=false,color='#172b3a'){
    const sh=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
    sh.text=text; sh.text.style={fontFamily:font,fontSize:size+'pt',bold,color}; return sh;
  }
  function math(s,latex,x,y,w,h,size=24,color=STYLE.ink){
    const name='latex-'+(equations.length+1);
    const sh=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
    sh.text=' ';sh.text.style={fontFamily:font,fontSize:size+'pt',color};
    equations.push({slide:P.slides.items.length,name,latex,size,color});
  }
  function base(title,section,notes,source='docs/VARIATIONAL_RITZ_KO.md'){
    const s=P.slides.add();s.background.fill='#ffffff';const n=P.slides.items.length;
    txt(s,title,56,40,1168,76,31,true);
    s.speakerNotes.text=notes+'\n\nEvidence: '+ROOTURL+source+'\nAll quantities are dimensionless unless stated otherwise. Figures use project predictions, not copied paper figures.';
    return s;
  }
  function nativeTable(s,headers,rows,x,y,w,h,widths,size=17){
    const tab=s.tables.add({rows:rows.length+1,columns:headers.length,left:x,top:y,width:w,height:h,values:[headers,...rows],columnWidths:widths});
    tab.borders.assign({style:'solid',fill:'#d8dde1',width:.65});
    for(let r=0;r<=rows.length;r++)for(let c=0;c<headers.length;c++){
      const cell=tab.getCell(r,c);cell.fill=r===0?'#edf0f2':'#ffffff';
      cell.text.style={fontFamily:font,fontSize:size+'pt',bold:r===0,color:'#172b3a'};
    }
    tables.push(P.slides.items.length); return tab;
  }
  function chart(s,title,cats,series,x,y,w,h,ytitle,max,labels=false){
    // Excel snapshots preserve at most 15 significant digits. Six decimals
    // exceed display precision; full measured precision remains in evidence.json.
    series=series.map(v=>({...v,values:v.values.map(n=>Number(n.toFixed(6)))}));
    const ch=s.charts.add('bar',{position:{left:x,top:y,width:w,height:h},title,
      titleTextStyle:{typeface:font,fontSize:'18pt',bold:true},categories:cats,series,
      barOptions:{direction:'column',grouping:'clustered',gapWidth:90},
      hasLegend:true,legend:{position:'bottom',overlay:false,textStyle:{typeface:font,fontSize:'15pt'}},
      xAxis:{textStyle:{typeface:font,fontSize:'16pt'},line:{fill:'#82909b',width:1},majorGridlines:null},
      yAxis:{min:0,...(max?{max}:{}),title:{text:ytitle,textStyle:{typeface:font,fontSize:'14pt'}},
        textStyle:{typeface:font,fontSize:'14pt'},majorGridlines:{fill:'#e1e5e9',width:.65},numberFormatCode:'0.0'},
      dataLabels:{showValue:labels,position:'outEnd',numberFormatCode:'0.00',textStyle:{typeface:font,fontSize:'13pt'}},
      chartFill:'#ffffff',plotAreaFill:'#ffffff'});
    applyPresentationChartFont(ch,{fontFamily:font});charts.push(P.slides.items.length);return ch;
  }
  function series(group,models,keys,source=E.groups){return models.map(m=>({name:LABEL[m],fill:C[m],values:keys.map(k=>source[group][m][k].mean)}));}
  function statement(s,a,b,y=578){txt(s,a,60,y,1150,42,22,true);if(b)txt(s,b,60,y+44,1150,47,17,false,'#435563');}
  // 1
  let s=base(t('이종 열탄성 문제의 PINO와 변분 보정','PINO with variational correction\nfor heterogeneous thermoelasticity'),
    'MAS560  ·  2026.12.04',
    t('이 발표는 R3 기반 PINO의 기준 학습, 전역 보정, 변분 보정을 통합한다. 14장까지 본 발표이고 15–21장은 보충 자료이다. 핵심 결과는 새 물성비 15 입력에서의 열유속 및 응력 오차 감소이며 추가 계산 비용을 함께 평가한다.',
      'This presentation integrates baseline R3 PINO training, global correction, and variational correction. Slides 1–14 form the main talk; slides 15–21 are supplementary. The central result is reduced flux and stress error on fresh material-ratio-15 inputs, assessed together with additional cost.'));
  txt(s,t('전역 보정과 Rayleigh–Ritz 정식화','Global correction and Rayleigh–Ritz formulation'),60,210,1120,80,27,false,C.global_local);
  txt(s,t('이종 재료 계면에서의 열유속·응력 정확도 평가','Assessing heat-flux and stress accuracy at material interfaces'),60,344,1120,100,28);
  txt(s,t('기준 PINO  →  전역 보정  →  변분 보정','Baseline PINO  →  global correction  →  variational correction'),60,491,1120,60,23,false,C.ritz);
  txt(s,'MAS560 · Applied Mathematics Project · December 2026',60,602,1120,45,18,false,'#566875');
  // 2
  s=base(t('문제 정의와 8개 출력','Problem definition and eight outputs'),t('문제 설정','Problem setup'),
    t('온도와 변위는 연속이지만 열유속과 응력의 모든 성분이 연속일 필요는 없다. law에 의해 법선 열유속과 traction은 전달된다. paper2d의 열응력 계수는 2(lambda+mu)이며 일반적인 3차원 plane-strain 열응력 계수와 다르다.',
      'Temperature and displacement are continuous, but not every flux or stress component is continuous. Normal heat flux and traction are transmitted. The retained paper2d convention uses beta=2(lambda+mu), differing from the three-dimensional plane-strain thermal coefficient.'),'docs/METHODS_KO.md');
  // Scientific geometry is native and individually editable.
  s.shapes.add({geometry:'rect',position:{left:130,top:190,width:330,height:330},fill:'none',line:{fill:'#253747',width:2}});
  s.shapes.add({geometry:'ellipse',position:{left:229,top:289,width:132,height:132},fill:'#e6e9eb',line:{fill:'#253747',width:1.4}});
  txt(s,'kᵢ, Eᵢ\n(cₓ, cᵧ), R',241,325,122,80,17);
  txt(s,'T = 1\nuₓ = 0',48,300,105,90,17);txt(s,'T = 0\nuₓ = 0',468,300,110,90,17);
  txt(s,'qᵧ = 0, uᵧ = 0',190,144,240,40,17);txt(s,'qᵧ = 0, uᵧ = 0',190,530,240,40,17);
  txt(s,t('外 경계 σxy = 0','Outer edges: σxy = 0').replace('外','외곽'),145,587,420,45,17);
  math(s,String.raw`\nabla\cdot\mathbf q=0,\quad \mathbf q=-k\nabla T`,625,175,590,70,23);
  math(s,String.raw`\nabla\cdot\boldsymbol\sigma=0,\quad\boldsymbol\sigma=\mathsf C:\boldsymbol\varepsilon-\beta T\mathsf I`,625,253,600,70,22);
  txt(s,t('입력 5개','Five inputs'),650,359,560,40,21,true);
  math(s,String.raw`c_x,\ c_y,\ R,\ k_i/k_m,\ E_i/E_m`,650,405,560,60,23);
  txt(s,t('출력 8개','Eight outputs'),650,486,560,40,21,true);
  math(s,String.raw`T,\ q_x,\ q_y,\ u_x,\ u_y,\ \sigma_{xx},\ \sigma_{yy},\ \sigma_{xy}`,625,534,600,70,21);
  // 3
  s=base(t('기준 모델과 학습 조건','Baseline architecture and training'),t('기준 실험','Baseline experiment'),
    t('Given은 사용자 제공 R3 설정이다. 원논문의 공식 코드라는 뜻이 아니다. 기본 모델의 열 및 역학 Low/High 학습과 각 물리의 기저 학습을 합해 140000개 손실값이 저장되었다. 학습에는 FEM 라벨을 쓰지 않았다.',
      'Given denotes the user-supplied R3 settings, not official paper code. Thermal and mechanical Low/High base training plus the two basis-training stages produce 140,000 loss entries. No FEM labels enter training.'),'docs/METHODS_KO.md');
  const stages=[t('형상·물성','Geometry /\nmaterials'),t('FNO 인코더','FNO encoder'),t('연속 디코더','Continuous\ndecoder'),t('물리 잔차','Physics residuals')];
  stages.forEach((v,i)=>{txt(s,v,62+i*300,148,240,85,20,true);if(i<3)txt(s,'→',310+i*300,153,35,50,25);});
  nativeTable(s,[t('항목','Setting'),'Given*',t('선택값','Selected')],[
    [t('기본 모델 반복','Base iterations'),'3,000','30,000'],[t('기저 반복','Basis iterations'),'1,000','10,000'],
    ['Grid / width / layers','32 / 24 / 3','32 / 24 / 3'],['Modes (Low / High)','6 / 12','6 / 12'],
    ['Batch / points','8 / 512','8 / 512'],[t('물성비 범위','Material ratios'),'1–10','1–10']],
    65,245,1150,300,[530,310,310],19);
  statement(s,t('FEM 라벨 없이 열 → 역학 순차 학습','Sequential thermal → mechanical training without FEM labels'),
    t('* 사용자 제공 R3 기준 설정. 전체 학습 약 75.2분.','* User-supplied R3 baseline settings. Total training approximately 75.2 min.'),576);
  // 4
  s=base(t('학습 손실 이력','Training history'),t('기준 실험','Baseline experiment'),
    t('곡선은 원시 손실을 100회 비중첩 구간 중앙값으로 집계하고 log10을 적용한 값이다. 기저 손실은 diversity 항을 제외한다. 환경과 학습량이 동시에 바뀌므로 하드웨어 성능 비교로 해석하지 않는다.',
      'Curves show log10 of nonoverlapping 100-iteration median losses. Basis curves omit the diversity term. Hardware and training budget changed together, precluding a causal hardware comparison.'),'results/gpu_10x/training_history.json');
  for(const [idx,keys] of [['thermal_high','mech_high'],['thermal_basis','mech_basis']].entries()){
    const cats=[],ss=[];
    keys.forEach((key,j)=>{const vals=[],xx=[];for(let i=100;i<=history[key].length;i+=100){const a=history[key].slice(i-100,i).sort((a,b)=>a-b); vals.push(Number(Math.log10((a[49]+a[50])/2).toFixed(6)));xx.push(i/1000);}
      ss.push({name:j===0?t('열','Thermal'):t('역학','Mechanical'),values:vals,xValues:xx,line:{fill:j===0?STYLE.thermal:STYLE.mechanical,width:2},marker:{symbol:'none'}});});
    const ch=s.charts.add('scatter',{position:{left:60+idx*610,top:145,width:555,height:390},title:idx===0?t('기본 모델','Base models'):t('보정 기저','Correction bases'),scatterOptions:{style:'line'},
      titleTextStyle:{typeface:font,fontSize:'19pt'},series:ss,hasLegend:true,
      legend:{position:'bottom',overlay:false,textStyle:{typeface:font,fontSize:'15pt'}},
      xAxis:{min:0,max:idx===0?30:10,majorUnit:idx===0?10:5,tickLabelPosition:'low',position:'bottom',title:{text:t('반복 횟수 (×10³)','Iterations (×10³)'),textStyle:{typeface:font,fontSize:'14pt'}},textStyle:{typeface:font,fontSize:'14pt'}},
      yAxis:{min:-3,max:0,crossesAt:-3,title:{text:'log₁₀(loss)',textStyle:{typeface:font,fontSize:'14pt'}},textStyle:{typeface:font,fontSize:'14pt'},majorGridlines:{fill:'#e1e5e9',width:.65}}});
    applyPresentationChartFont(ch,{fontFamily:font});charts.push(4);
  }
  statement(s,t('OOD 계면 응력 오차  6.71% → 13.87%','OOD near-interface stress error  6.71% → 13.87%'),
    t('이전 실행 대비 기존 계면 모델. 손실 감소와 미분장 정확도를 구분해야 한다.','Previous interface model across runs. Lower training loss does not establish accurate derivative fields.'),574);
  // 5
  s=base(t('전역 보정의 효과','Effect of global correction'),t('첫 개선  A → B → C','First modification  A → B → C'),
    t('A는 High+local4, B는 local4+global4, C는 B+형상물성조건화이다. 동일한 High 기반과 3개의 보정 seed를 사용한다. 새 평가 seed 202612031이며 변분 연구의 새 입력과 다르다. 증가된 rank와 공간지원 효과를 분리한 실험은 아니다.',
      'A uses High+local4, B uses local4+global4, and C additionally conditions on geometry and materials. All share the saved High base and three correction seeds. Fresh-set seed 202612031 differs from the variational study. Increased dimension and expanded support are not separately controlled.'),'results/global_interface/evaluation/summary_by_seed.csv');
  for(const [idx,group] of ['new_ID','new_OOD15'].entries())chart(s,idx===0?t('학습 범위 내','Within training range'):t('물성비 15','Material ratios 15'),
    [t('열유속','Flux'),t('변위','Displacement'),t('응력','Stress')],series(group,['high_local','global_local','conditioned'],['global_q','global_u','global_s'],E.abc),60+610*idx,140,555,400,t('상대 L2 (%)','Relative L2 (%)'));
  statement(s,t('A → B 변위 오차 감소  ID 31.3% · OOD 23.0%','A → B displacement reduction  ID 31.3% · OOD 23.0%'),
    t('A: 계면 보정  /  B: 전역 보정 추가  /  C: 형상·물성 조건화','A: local correction  /  B: added global correction  /  C: geometry/material conditioning'),574);
  // 6
  s=base(t('변분 보정의 정식화','Variational formulation'),t('두 번째 개선  D','Second modification  D'),
    t('B의 신경망 가중치는 고정한다. 에너지에 신경망 방향과 명시적 시험함수를 넣고 계수만 선형계로 구한다. 온도 에너지 직교성은 비가중 flux 오차나 점별 jump 감소를 보장하지 않는다. FEM 정답은 계수 계산에 사용하지 않는다.',
      'B neural weights remain frozen. The energy includes a neural direction and analytic trial functions; coefficients are solved by linear algebra. Thermal energy orthogonality does not guarantee lower unweighted flux error or pointwise jumps. No FEM targets are used in coefficient fitting.'));
  math(s,String.raw`J_T(T)=\frac12\int_\Omega k\lvert\nabla T\rvert^2\,d\Omega`,70,134,1120,84,26);
  math(s,String.raw`J_u(\mathbf u;T)=\frac12\int_\Omega\boldsymbol\varepsilon:\mathsf C:\boldsymbol\varepsilon\,d\Omega-\int_\Omega\beta T\nabla\cdot\mathbf u\,d\Omega`,70,228,1140,87,24);
  math(s,String.raw`T_h=(1-x)+\alpha_T[T^B-(1-x)]+\sum_j c_j\phi_j`,70,332,1120,85,25);
  math(s,String.raw`\mathbf u_h=\alpha_u\mathbf u^B+\sum_j d_j\mathbf v_j`,70,423,1120,80,25);
  math(s,String.raw`\frac{\partial J}{\partial\mathbf c}=0\quad\Longrightarrow\quad\mathsf K\mathbf c=-\mathbf g`,70,519,650,90,27,C.ritz);
  txt(s,t('온도 214개 · 역학 427개 계수','214 thermal coefficients\n427 mechanical coefficients'),765,515,440,100,19);
  txt(s,t('추가 신경망 학습 없이 입력마다 두 선형계를 계산한다.','Two linear systems per input; no additional neural training.'),70,640,1140,45,18);
  // 7
  s=base(t('평가 설계와 비교 지표','Evaluation protocol and comparison metric'),t('평가 설계','Evaluation protocol'),
    t('51개 입력은 기존16, 확장11, 새24로 구성된다. B와 D만 새24개에서 seed7,17,27이 짝지어져 있다. 351평가와14040점성분대입이 저장됐다. 시각화100x100은 FEM격자가 아니다.',
      'The 51 inputs comprise 16 earlier cases, 11 explicit extensions, and 24 fresh cases. B and D are paired over seeds 7,17,27 on fresh cases. There are 351 evaluations and 14,040 pointwise component values. The 100×100 visualization grid is not the FEM mesh.'),'results/variational_ritz/per_case.csv');
  nativeTable(s,[t('구분','Item'),t('설정','Configuration')],[
    [t('평가 입력','Evaluation inputs'),'51 = 16 + 11 + 24'],[t('새 시험집합','Fresh test set'),'12 ID + 12 OOD15'],
    [t('보정 seed','Correction seeds'),'B / D: 7, 17, 27'],[t('독립 참조','Independent reference'),'SciPy P1 FEM · 111,356 triangles'],
    [t('분할 수','Mesh divisions'),'384 / 48 / 96'],[t('계면 인접 영역','Near-interface region'),'|d| < 0.04']],
    70,145,1130,330,[440,690],20);
  math(s,String.raw`e_{\rm rel}(\%)=100\sqrt{\frac{\sum_e A_e\lVert\mathbf f_h-\mathbf f_{\rm FEM}\rVert^2}{\sum_e A_e\lVert\mathbf f_{\rm FEM}\rVert^2}}`,70,490,1140,119,24);
  txt(s,t('동일 요소 중심 · 면적 가중 · 응력 3성분 Euclidean 노름','Same element centroids · area weighting · Euclidean norm of three stress components'),70,625,1140,50,18);
  // 8–9
  for(const [idx,group] of ['fresh_ID','fresh_OOD15'].entries()){
    s=base(idx===0?t('학습 범위 내 입력의 결과','Results within the training range'):t('물성비 외삽 결과','Material-extrapolation results'),t('최신 동일 입력 비교','Latest matched-input comparison'),
      t('각 막대는 사례 평균을 보정 seed에 대해 다시 평균한 값이다. 아래 차트는 B와D의 짝지은 비교이며 수치는evidence.json에서 계산한다. 오차막대는 본 보고서에 제시하며 전체FNO재학습변동이 아니다.',
        'Bars are case means averaged over correction seeds. These are matched B/D comparisons generated from evidence.json. Seed dispersion appears in the report and does not represent independent base-FNO retraining.'),'results/variational_ritz/summary_by_seed.csv');
    chart(s,idx===0?'Fresh ID':'Fresh OOD15',[t('열유속','Flux'),t('응력','Stress'),t('계면 열유속','Near flux'),t('계면 응력','Near stress')],
      series(group,['global_local','ritz'],['global_q','global_s','near_q','near_s']),60,140,1155,420,t('상대 L2 (%)','Relative L2 (%)'),idx===0?12:30,true);
    statement(s,idx===0?t('열유속 82.7% · 응력 80.9% 감소','Heat flux reduced by 82.7% · stress by 80.9%'):t('열유속 78.9% · 응력 81.3% 감소','Heat flux reduced by 78.9% · stress by 81.3%'),
      t('감소율 = 100(1 − eD/eB). 오차 자체와 구분한다.','Reduction = 100(1 − eD/eB), distinct from the relative error.'),580);
  }
  // 10
  s=base(t('전장 비교: 열유속과 응력','Field comparison: heat flux and stress'),t('대표 사례  fresh_OOD15_000','Prespecified case  fresh_OOD15_000'),
    t('미리 지정한 첫새OOD사례의 qx와sxx를 보여준다. FEM/B/D에서 각 성분의 색범위는같다. 색범위를넘는값은끝색에포함되고컬러바extension으로표시된다. 보고서는8개성분전체를포함한다.',
      'This prespecified first fresh OOD case shows qx and sxx. Each component shares FEM color limits across FEM/B/D, with extensions for values beyond the displayed range. The report includes all eight components.'),'results/variational_ritz/field_fresh_OOD15_000_reference.npz');
  await image(s,'slide_fields',65,125,1140,520);
  // 11
  s=base(t('FEM 대비 부호가 있는 차이','Signed differences from FEM'),t('부호가 있는 직접 차이','Signed direct differences'),
    t('차이는prediction-FEM이다. B와D의전범위최대절댓값을사용한공통대칭범위를적용하였고백분위절단은없다. 단위는무차원이며퍼센트차이가아니다.',
      'Differences are prediction minus FEM. A common symmetric limit uses the full maximum absolute difference across B and D, with no percentile clipping. Values are dimensionless direct differences, not percentage errors.'),'results/variational_ritz/field_fresh_OOD15_000_ritz.npz');
  await image(s,'signed_differences',50,130,675,520);
  txt(s,t('성분별 공통 차이 범위','Common difference range\nfor each component'),765,184,450,110,25,true);
  txt(s,t('백분위 절단 없음\n\n빨강: 양의 차이\n파랑: 음의 차이','No percentile clipping\n\nRed: positive difference\nBlue: negative difference'),765,330,440,190,22);
  txt(s,t('평균 오차와 점별 전달조건은 별도 평가한다.','Mean error and pointwise transfer\nneed separate checks.'),765,551,440,100,19);
  // 12
  s=base(t('신경망 없는 변분해와의 비교','Comparison with the no-neural variational control'),t('신경망 기여의 분리','Separating the neural contribution'),
    t('순수변분해는동일한해석함수에서신경망방향만제거한213/426계수모델이다. OOD nearq의2.713대2.693은D가0.8%악화된항목이다. 작은차이는FEM민감도와비슷한규모일수있다.',
      'Ritz only removes neural directions from the same analytic space, using 213/426 coefficients. The OOD near-flux comparison, 2.713% versus 2.693%, is a 0.8% deterioration for D. Small differences can be comparable to FEM sensitivity.'));
  for(const [idx,group] of ['fresh_ID','fresh_OOD15'].entries())chart(s,idx===0?'Fresh ID':'Fresh OOD15',
    [t('열유속','Flux'),t('응력','Stress'),t('계면 열유속','Near flux')],series(group,['ritz','ritz_only'],['global_q','global_s','near_q']),60+610*idx,140,555,410,t('상대 L2 (%)','Relative L2 (%)'),idx===0?1.3:4,true);
  statement(s,t('큰 개선의 상당 부분은 추가 변분 계산에 기인한다.','Much of the gain is attributable to the variational solve.'),
    t('OOD 계면 열유속에서는 D가 순수 변분해보다 약 0.8% 악화되었다.','For OOD near-interface flux, D is approximately 0.8% worse than the no-neural control.'),579);
  // 13
  s=base(t('추가 계산 비용과 전달조건의 교환관계','Additional cost and interface-transfer trade-offs'),t('비용과 한계','Cost and limitations'),
    t('동일CPU2스레드의저장된실측시간이며FEMsolve와처음모델load제외이다. Dsetup에는Bfit포함. D는계면전달과자연경계조건을약형으로만족하여점별jump가남는다. 속도개선으로주장하지않는다.',
      'Recorded timings use the same two-thread CPU and exclude FEM solves and initial model loading. D setup includes B fitting. D treats transfer and natural boundaries weakly, leaving pointwise jumps. No inference speedup is claimed.'));
  chart(s,t('입력당 시간','Time per input'),[t('준비','Setup'),t('전장 평가','Field evaluation')],
    ['global_local','ritz','ritz_only'].map(m=>({name:LABEL[m],fill:C[m],values:[E.cost[m].setup_seconds,E.cost[m].field_seconds]})),50,148,660,400,t('시간 (s)','Time (s)'),8,true);
  nativeTable(s,[t('최대값','Maximum'),'B','D'],[
    ['|jump qₙ|',E.jumps.global_local.jump_qn.toExponential(1),E.jumps.ritz.jump_qn.toFixed(3)],
    ['|jump traction|',E.jumps.global_local.jump_tn.toExponential(1),E.jumps.ritz.jump_tn.toFixed(3)]],
    755,220,465,180,[220,115,130],17);
  txt(s,t('점프는 무차원 절댓값\n백분율이 아님','Jumps are dimensionless\nabsolute values, not percentages'),765,430,450,90,18);
  statement(s,t('평균 FEM 오차 감소가 점별 전달조건을 보장하지 않는다.','Lower mean FEM error does not ensure pointwise transfer.'),
    t('온도·변위 연속성과 본질 경계조건은 유지한다.','Primal continuity and essential boundary conditions remain enforced.'),580);
  // 14
  s=base(t('결론과 다음 연구 과제','Conclusions and next research steps'),t('결론','Conclusions'),
    t('전체결론은범위내증거에한정한다. D정확도개선은확인되지만신경망순이득과속도개선은별도문제이다. 계면전달조건강제와공간축소를추후연구로제안하며완료한결과로표현하지않는다.',
      'Conclusions are restricted to the evaluated scope. D improves accuracy, while incremental neural benefit and speedup remain separate questions. Stronger transfer constraints and trial-space compression are proposed future work, not completed experiments.'));
  const conclusions=[
    [t('전체 영역 보정','Global correction'),t('변위 편향을 줄였으나 미분장의 개선은 일관되지 않았다.','Reduced displacement bias without consistent derivative-field gains.')],
    [t('변분 보정','Variational correction'),t('에너지 정류조건과 구성식 회복으로 평균 오차를 크게 줄였다.','Lowered mean errors through energy stationarity\nand constitutive recovery.')],
    [t('남은 과제','Remaining work'),t('계면 전달조건을 보강하고 시험공간을 줄여 비용을 낮춘다.','Strengthen interface transfer and compress the trial space to reduce cost.')]];
  conclusions.forEach(([a,b],i)=>{txt(s,String(i+1),65,163+i*150,55,65,30,true,C.ritz);txt(s,a,143,160+i*150,1080,45,25,true);txt(s,b,143,214+i*150,1060,75,22);});
  // 15
  s=base(t('보충 자료  8개 출력 성분','Supplement  Eight output components'),t('보충 자료','Supplement'),
    t('각성분분모는소속그룹노름이다. 응력평가는sigma3성분Euclidean노름이며전단두배Frobenius노름이아니다. 모든값은백분율이다.',
      'Each component uses its group norm as denominator. Stress uses the Euclidean norm of three components, not a Frobenius norm with doubled shear. All table values are percentages.'),'results/variational_ritz/summary_by_seed.csv');
  nativeTable(s,[t('성분','Component'),'ID B (%)','ID D (%)','OOD B (%)','OOD D (%)'],E.fields.map(f=>[f,...[['fresh_ID','global_local'],['fresh_ID','ritz'],['fresh_OOD15','global_local'],['fresh_OOD15','ritz']].map(([g,m])=>E.groups[g][m].components[f].mean.toFixed(3))]),
    75,145,1130,430,[210,230,230,230,230],20);
  txt(s,t('분자: 해당 성분  /  분모: 소속 장 그룹','Numerator: individual component  /  denominator: its field-group norm'),75,604,1130,45,19);
  // 16
  s=base(t('보충 자료  변분 설정과 FEM 민감도','Supplement  Variational settings and FEM sensitivity'),t('보충 자료','Supplement'),
    t('시험공간은개발사례에서선택하였고최적공간으로주장하지않는다. refinement차이는오차bound나CI가아니다. 원실라버스는공개배포하지않는다.',
      'The trial space was selected on development cases and is not claimed to be optimal. Mesh differences are neither error bounds nor confidence intervals. The source syllabus is not redistributed.'),'configs/variational_ritz.json');
  nativeTable(s,[t('변분 설정','Variational setting'),t('값','Value')],[
    [t('전역 Legendre','Global Legendre'),'8 × 8'],[t('계면 함수','Interface functions'),'25 × 5'],[t('조화함수','Harmonic functions'),'24'],
    [t('Gauss 적분','Gauss quadrature'),'32 × 20 / segment'],[t('고유값 절단','Eigenvalue cutoff'),'10⁻¹¹']],60,160,590,350,[365,225],18);
  nativeTable(s,[t('FEM 차이','FEM difference'),'ID (%)','OOD (%)'],['global_q','global_s','near_q','near_s'].map((k,i)=>[
    [t('열유속','Flux'),t('응력','Stress'),t('계면 열유속','Near flux'),t('계면 응력','Near stress')][i],E.reference.fresh_ID[k].toFixed(3),E.reference.fresh_OOD15[k].toFixed(3)]),
    700,160,520,350,[240,140,140],18);
  txt(s,t('격자 민감도는 참해 오차의 상한 또는 신뢰구간이 아니다.','Mesh sensitivity is not an error bound or a confidence interval.'),65,578,1150,65,21,true);
  // 17–20: detailed evidence supporting the main causal argument.
  s=base(t('학습 연장만으로는 충분하지 않았다','Extended training alone was insufficient'),t('보충 자료','Supplement'),'Matched 16 inputs; both training budget and device changed.','results/gpu_10x/summary.csv');
  const metricNames=t(['온도','열유속','변위','응력','계면 열유속','계면 응력'],['Temperature','Heat flux','Displacement','Stress','Near flux','Near stress']);
  nativeTable(s,[t('물리량','Field'),'ID before (%)','ID after (%)','OOD before (%)','OOD after (%)'],
    E.keys.map((k,i)=>[metricNames[i],...['ID','OOD15'].flatMap(g=>['before','extended'].map(p=>DETAIL.baseline[p][g][k].toFixed(3)))]),
    65,160,1150,350,[230,230,230,230,230],19);
  statement(s,t('OOD 계면 응력: 6.714% → 13.869%','OOD near-stress: 6.714% → 13.869%'),t('추가 반복의 한계를 확인한 뒤 보정 공간과 물리 정식화를 바꾸었다.','This limitation motivated changing the correction space and physical formulation.'),555);
  s=base(t('평균 개선을 24개 사례에서 확인','Checking the mean gain across 24 cases'),t('보충 자료','Supplement'),'Each point is a case mean over three correction seeds; 24 inputs, not 72.','results/variational_ritz/per_case.csv');
  await image(s,'paired_cases_'+lang,55,135,760,530);
  txt(s,t('주요 장: 24 / 24 사례 개선','Principal fields:\n24 / 24 improve'),850,192,365,100,26,true,C.ritz);
  txt(s,t('최대 계면 응력 오차\n5.746%','Maximum near-stress error\n5.746%'),850,337,365,100,24,true);
  txt(s,t('점 1개 = 입력 1개의 seed 평균\n\n전체 사례와 입력은 CSV 제공','Each point: one input\nMean of 3 seeds\n\nFull data: CSV'),850,480,365,135,18);
  s=base(t('다른 위치·크기·물성으로 직접 확장','Direct tests of position, size, and materials'),t('보충 자료','Supplement'),'Seed 7; full input tuples and all six metrics are in the report and all_case_summary.csv.','configs/extension_cases.json');
  const extLabels=t(['균질재','기준','범위 내 위치','왼쪽 위치','오른쪽 위치','작은 반지름','큰 반지름','범위 내 전도도','높은 전도도','높은 강성','낮은 전도도'],['Homogeneous','Anchor','ID position','Left position','Right position','Small radius','Large radius','ID conductivity','High conductivity','High stiffness','Low conductivity']);
  nativeTable(s,[t('입력 사례','Input case'),'B q (%)','D q (%)','B σ (%)','D σ (%)'],DETAIL.extensions.map((v,i)=>[v.code+' '+extLabels[i],...['global_q','global_s'].flatMap(k=>['B','D'].map(m=>v[m][k].toFixed(3)))]),65,140,1150,465,[350,200,200,200,200],17);
  txt(s,t('정확한 입력은 보고서에 제시 · 단일 원형 개재물 · 0.000은 반올림 값','Exact inputs are listed in the report · Single circular inclusion · 0.000 is rounded'),65,631,1150,45,17);
  s=base(t('계면 보강은 중요하지만 큰 기저가 항상 낫지는 않다','Interface enrichment matters; larger is not always better'),t('보충 자료','Supplement'),'Two development cases; not tuning on the fresh holdout.','results/variational_ritz/sensitivity/sensitivity.csv');
  const settingLabel={main:'main',quadrature_refined:'refined',larger_trial_space:'larger',without_interface_enrichment:'no-interface'};
  nativeTable(s,['Case / setting','q (%)','σ (%)','near q (%)','near σ (%)'],DETAIL.sensitivity.map(v=>[v.case+' / '+(settingLabel[v.setting]||v.setting),...['global_q','global_s','near_q','near_s'].map(k=>v[k].toFixed(3))]),65,150,1150,390,[390,190,190,190,190],17);
  statement(s,t('계면 함수 제거: OOD 계면 응력 3.962% → 32.357%','Removing enrichment: OOD near-stress 3.962% → 32.357%'),t('두 개발 사례의 근거이며, 전체 형상군에 대한 최적성 증명은 아니다.','Evidence from two development cases; not proof of optimality across geometries.'),565);
  // 21
  s=base(t('참고문헌과 재현 자료','References and reproducibility'),t('보충 자료','Supplement'),
    'Primary references: https://doi.org/10.1002/nme.7388 ; https://openreview.net/forum?id=c8P9NQVtmnO ; https://arxiv.org/abs/2111.03794 ; https://arxiv.org/abs/1710.00211 . Source package contains editable SVG paths, CSV data, native chart workbooks, and editable report equations.','README.md');
  const refs=[
    'Harandi et al. (2023, online). Mixed formulation of physics-informed neural networks\nfor thermo-mechanically coupled systems and heterogeneous domains. DOI: 10.1002/nme.7388',
    'Li et al. (2021). Fourier Neural Operator for Parametric Partial Differential Equations. ICLR.',
    'Li et al. (2021). Physics-Informed Neural Operator for Learning Partial Differential Equations.\narXiv:2111.03794.',
    'E and Yu (2017). The Deep Ritz Method. arXiv:1710.00211.'
  ];refs.forEach((r,i)=>txt(s,r,70,147+i*91,1135,87,18));
  txt(s,'github.com/JIN9811/AM_Project_PINO',70,542,1140,50,23,true);
  txt(s,t('한·영 보고서 · 재현 노트북 · SVG·CSV · 편집 가능한 차트','KO/EN reports · reproduction notebook · SVG/CSV · editable charts'),70,603,1140,48,18);

  const work=path.join(ROOT,'runs/publication',rev,lang);await fs.mkdir(work,{recursive:true});
  for(const [idx,slide] of P.slides.items.entries()){
    const originalNotes=slide.speakerNotes.text;
    slide.speakerNotes.text=SPEAKERS[idx][lang]+'\n\n'+t('권장 설명 시간: ','Suggested speaking time: ')+(SPEAKERS[idx].seconds/60).toFixed(1)+' min\n\n'+t('근거 및 기술 메모\n','Evidence and technical notes\n')+originalNotes;
    const blob=await P.export({slide,format:'png',scale:1});
    await fs.writeFile(path.join(work,`slide-${String(idx+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
  }
  const candidate=path.join(work,'candidate.pptx');await (await PresentationFile.exportPptx(P)).save(candidate);
  const registry=path.join(ROOT,'deliverables/data/slide_equations.json');
  await fs.writeFile(registry,JSON.stringify(equations,null,2));
  const mathCandidate=path.join(work,'candidate_math.pptx');
  const inserted=spawnSync(path.join(RT,'python/python.exe'),[path.join(ROOT,'scripts/publication/inject_math.py'),candidate,registry,mathCandidate],{encoding:'utf8'});
  if(inserted.status!==0)throw new Error(inserted.stderr||inserted.stdout);
  const final=path.join(work,'final',`MAS560_Conference_${lang}.pptx`);
  await fs.mkdir(path.dirname(final),{recursive:true});
  const owners=[...new Set(tables)];
  await finalizePresentation({workspaceDir:ROOT,candidatePath:mathCandidate,finalPath:final,
    pythonExecutable:path.join(RT,'python/python.exe'),
    integrityValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_package_integrity.py'),
    layoutValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_layout_geometry.py'),
    layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...owners.flatMap(n=>['--require-native-table-slide',String(n)])],
    explicitTotalSlideCount:21,requiredNativeChartOwnerSlides:[...new Set(charts)],requiredNativeTableOwnerSlides:owners,
    materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:ko?['Arial','Malgun Gothic','Cambria Math']:['Arial','Cambria Math']},verifyArtifactToolImport:true,
    receiptPath:path.join(work,'validation.json')});
  await fs.copyFile(final,path.join(ROOT,'deliverables/slides',`MAS560_Conference_${lang}.pptx`));
  console.log(JSON.stringify({lang,slides:P.slides.items.length,charts:charts.length,tables:tables.length,final}));
}
for(const lang of (process.env.PUBLICATION_LANGUAGE?[process.env.PUBLICATION_LANGUAGE]:['KO','EN']))await build(lang);
