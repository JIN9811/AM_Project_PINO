import React, { useEffect, useMemo, useState } from "react";
import { DataComponent, EvidenceChart, MetricCard, Section, useDataApp } from "../../data-app-public.jsx";
import "./monitor.css";

const num = n => n == null ? "—" : new Intl.NumberFormat("ko-KR").format(n);
const loss = n => n == null ? "—" : n.toExponential(4);
const duration = seconds => {
  if (seconds == null) return "—";
  const m = Math.max(0, Math.round(seconds / 60));
  return m >= 60 ? `${Math.floor(m / 60)}시간 ${m % 60}분` : `${m}분`;
};
const time = v => v ? new Date(v).toLocaleTimeString("ko-KR", {hour12:false}) : "—";
const statusText = {running:"학습 실행 중", completed:"실험 완료", failed:"실행 실패", interrupted:"실행 중단", stale:"상태 확인 지연", unknown:"상태 확인 중"};

function useLiveRun() {
  const [data, setData] = useState(null), [error, setError] = useState("");
  useEffect(() => {
    let active = true, timer;
    const controller = new AbortController();
    async function poll() {
      try {
        const r = await fetch("/api/progress", {cache:"no-store", signal:controller.signal});
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const next = await r.json();
        if (active) { setData(next); setError(""); }
      } catch (e) {
        if (active && e.name !== "AbortError") setError("모니터 서버 연결이 끊겼습니다. 아래는 마지막으로 확인한 기록입니다.");
      } finally { if (active) timer = setTimeout(poll, 3000); }
    }
    poll();
    return () => { active = false; clearTimeout(timer); controller.abort(); };
  }, []);
  return {data, error};
}

function LossPlot({stage, rows, compact = false, prefix}) {
  const [scale, setScale] = useState("log"), [showRaw, setShowRaw] = useState(true);
  const full = stage.curve_kind === "full_history";
  const display = useMemo(() => rows.map(row => ({...row,
    "Loss": scale === "log" ? row.loss > 0 ? Math.log10(row.loss) : null : row.loss,
    "250회 이동평균": scale === "log" ? row.mean_loss > 0 ? Math.log10(row.mean_loss) : null : row.mean_loss,
  })), [rows, scale]);
  const fields = full ? showRaw ? ["Loss", "250회 이동평균"] : ["250회 이동평균"] : ["Loss"];
  const spec = {type:"line", x:"iteration", y:fields[0], fields, stackable:false,
    colors:["#879cbd", "#087f8c"], valueDecimals:5,
    xLabel:"Iteration", yLabel:scale === "log" ? "log₁₀(loss)" : "Loss", showXAxisLabel:true, showYAxisLabel:true};
  return <EvidenceChart id={`${prefix}-${stage.id}-${scale}-${showRaw ? "raw" : "mean"}`}
    queryId={`loss_${stage.id}`} title={`${stage.label} · ${stage.loss_kind}`}
    description="실제 loss 기록과 전체 이력의 후행 이동평균. log₁₀ 축의 1 감소는 loss가 10분의 1이 됨을 뜻합니다."
    rows={display} sourceRows={rows} spec={spec} height={compact ? 310 : 360}
    headerControls={<div className="monitor-controls"><label>축 <select aria-label={`${prefix} loss 축`} value={scale} onChange={e => setScale(e.target.value)}>
      <option value="log">log₁₀</option><option value="linear">선형</option></select></label>
      {full && <label><input type="checkbox" checked={showRaw} onChange={e => setShowRaw(e.target.checked)} />원 로스</label>}</div>}>
    <div className="monitor-loss-details"><span>최근 <strong>{loss(stage.latest_loss)}</strong></span><span>기록 {num(stage.history_count || rows.length)}개</span></div>
    <p className="monitor-note" data-editable-id={`${prefix}-curve-method`}>{full ?
      `전체 ${num(stage.history_count)}회 기록 → 극값을 보존한 ${num(rows.length)}개 점. 이동평균: 최근 250회.` :
      `로그에 기록된 ${rows.length}개 지점만 표시합니다. 단계 완료 후 전체 곡선으로 갱신됩니다.`}
      {scale === "log" ? " 세로축: log₁₀(loss)." : ""}</p>
  </EvidenceChart>;
}

export function DashboardContent() {
  const {data, error} = useLiveRun(), [selected, setSelected] = useState("");
  const {setDashboardBusy} = useDataApp();
  useEffect(() => { setDashboardBusy?.(!data && !error); return () => setDashboardBusy?.(false); }, [!!data, !!error, setDashboardBusy]);
  if (!data) return <div className="monitor-loading" role="status">{error || "실제 학습 기록을 불러오는 중…"}</div>;
  const active = data.stages.find(s => s.id === data.active_stage), completed = data.stages.filter(s => s.complete);
  const recent = active || data.stages.filter(s => s.confirmed > 0).at(-1) || data.stages[0];
  const detail = data.stages.find(s => s.id === selected) || completed.at(-1) || active || data.stages[0];
  const rows = [Object.fromEntries(Object.entries(data).filter(([k]) => !["stages","curves","log_tail","warnings"].includes(k)))];
  const evaluation = data.phase === "evaluation_cpu";
  const label = error ? "모니터 연결 끊김" : evaluation && data.status === "running" ? "FEM 평가 실행 중" : statusText[data.status] || data.status;
  const eta = data.eta_training_seconds;
  const etaLabel = data.percent === 100 ? "학습 완료" : data.status !== "running" ? "추정 중지" : eta ? `${duration(eta[0])}–${duration(eta[1])}` : "측정 중";
  return <div className="training-monitor">
    <div className="monitor-live-row" aria-live="polite"><span className={`monitor-status ${error ? "failed" : data.status}`}><i />{label}</span>
      <span>3초마다 확인 · 마지막 응답 {time(data.observed_at)} · 학습 신호 {time(data.updated)}</span></div>
    {error && <p className="monitor-alert" role="alert">{error}</p>}
    {data.error && <p className="monitor-alert" role="alert">{data.error}</p>}
    {data.warnings.map((w,i) => <p key={i} className="monitor-alert">{w}</p>)}
    <div className="monitor-overview">
      <DataComponent id="training-progress" queryId="progress" kind="metric" title="확인된 학습 진행률" variant="card" sourceRows={rows} displayRows={rows}
        description="확인된 반복 수 합계 ÷ 총 목표 반복 수. 시간이나 수렴도를 나타내는 비율이 아닙니다.">
        <div className="monitor-progress-reading" data-reviewed-rows><strong>{data.percent.toFixed(1)}<small>%</small></strong><span>{num(data.confirmed_steps)} / {num(data.target_steps)} iterations</span></div>
        <progress aria-label="전체 확인 진행률" max="100" value={data.percent} />
        <div className="monitor-progress-bottom"><span>{data.completed_models} / 6 모델 저장 완료</span><b>{active ? active.label : evaluation ? "CPU · FEM 비교 평가" : label}</b></div>
        <p className="monitor-note" data-editable-id="progress-cadence">확인된 반복 수 기준입니다. 학습 중 로그는 단계별 20% 간격으로 기록되어 진행률이 계단식으로 증가합니다.</p>
      </DataComponent>
      <div className="monitor-readouts"><MetricCard id="elapsed-time" queryId="progress" title="실험 경과 시간" value={duration(data.elapsed_seconds)} sourceRows={rows} displayRows={rows} periodLabel={`시작 ${time(data.started)} · KST`} />
        <MetricCard id="training-eta" queryId="progress" title="학습 예상 남은 시간" value={etaLabel} sourceRows={rows} displayRows={rows} description={data.eta_note}
          periodLabel={eta ? "속도 기반 추정 · FEM 평가 제외" : data.percent === 100 ? "FEM 평가는 별도 단계" : data.status !== "running" ? "실행 상태 확인 필요" : "기저 모델 속도 측정 필요"} /></div>
    </div>
    <Section spacing="content"><DataComponent id="stage-progress" queryId="stages" kind="custom" variant="card" title="모델별 진행 상태" sourceRows={data.stages} displayRows={data.stages} description="모델을 누르면 아래 상세 loss 곡선을 선택합니다.">
      <div className="monitor-stages" data-reviewed-rows>{data.stages.map((s,i) => <button key={s.id} className={`monitor-stage ${s.status} ${detail.id === s.id ? "selected" : ""}`}
        onClick={() => setSelected(s.id)} aria-pressed={detail.id === s.id} aria-label={`${s.label} loss 보기`}>
        <div className="monitor-stage-label"><span>{String(i+1).padStart(2,"0")}</span><b>{s.complete ? "저장 완료" : s.status === "active" ? "학습 중" : s.status === "pending" ? "대기" : "상태 확인 필요"}</b></div>
        <strong>{s.label}</strong><progress max="100" value={s.percent} aria-label={`${s.label} 진행률`} /><span>{num(s.confirmed)} / {num(s.target)}</span></button>)}</div>
    </DataComponent></Section>
    <Section spacing="content" title="학습 로스" id="loss-section"><div className="monitor-chart-grid">
      <div className="monitor-chart-main"><div className="monitor-chart-selector"><label>상세 모델 <select aria-label="상세 모델 선택" value={detail.id} onChange={e => setSelected(e.target.value)}>
        {data.stages.map(s => <option key={s.id} value={s.id}>{s.label}{s.complete ? " · 완료" : s.status === "active" ? " · 학습 중" : ""}</option>)}</select></label></div>
        <LossPlot key={detail.id} stage={detail} rows={data.curves[detail.id]} prefix="detail" /></div>
      <div className="monitor-chart-current"><div className="monitor-chart-selector"><span>{active && data.status === "running" ? "현재 학습 중인 모델" : "최근 학습 기록"}</span></div>
        <LossPlot key={recent.id} stage={recent} rows={data.curves[recent.id]} prefix="current" compact />
        <p className="monitor-note">Base는 FOSLS, 보정 기저는 query residual MSE입니다. 서로 다른 목적함수이므로 절댓값을 직접 비교하지 않습니다.</p></div>
    </div></Section>
    <Section spacing="content"><DataComponent id="evaluation-state" queryId="progress" kind="custom" variant="card" title="FEM 평가 및 실행 기록" sourceRows={rows} displayRows={rows}>
      <div className="monitor-evaluation" data-reviewed-rows><b>{data.status === "completed" ? "학습 및 FEM 평가 완료" : evaluation ? "저장된 모델로 CPU FEM 비교 평가 중" : "6개 모델 학습을 마치면 FEM 비교 평가가 자동 시작됩니다."}</b>
        <span>{data.gpu} · {data.run_name}</span></div>
      <details className="monitor-logs"><summary>최근 실행 로그</summary><pre>{data.log_tail.join("\n") || "아직 로그가 없습니다."}</pre></details>
      <div className="monitor-files"><a href="/api/history" download>저장된 전체 loss 이력 내려받기</a><a href="/api/reviewed" target="_blank" rel="noreferrer">현재 수치와 출처 JSON</a></div>
    </DataComponent></Section>
  </div>;
}
