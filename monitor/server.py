"""Read-only, loopback-only training monitor. No ML imports or trainer attachment.

Run: python -X utf8 server.py --port 8765
The original trainer, losses, sampling, checkpoints and processes are untouched.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import threading
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
DEFAULT_RUN = HERE.parent / 'results' / 'gpu_10x'
NAMES = ('thermal_low', 'thermal_high', 'thermal_basis', 'mech_low', 'mech_high', 'mech_basis')
LABELS = ('열 · Low K=6', '열 · High K=12', '열 · 보정 기저',
          '역학 · Low K=6', '역학 · High K=12', '역학 · 보정 기저')
LOG_PATTERN = re.compile(r'(thermal|mech) (base\(K=(\d+)\)|basis)\s+(\d+)/(\d+):\s+(.*)')
VALUE_PATTERN = re.compile(r'(\w+)=([-+\w.eE]+)')


def process_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return None
    if os.name != 'nt':
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return None
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return None if ctypes.get_last_error() == 5 else False
    try:
        code = ctypes.c_uint32()
        return code.value == 259 if kernel.GetExitCodeProcess(handle, ctypes.byref(code)) else None
    finally:
        kernel.CloseHandle(handle)


def timestamp(value):
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def sample_curve(values, limit=1000, window=250):
    """Actual observations, min/max per index bin; full-history trailing mean.

    Decimation retains first/last and every bin's two extrema. It never invents
    intermediate observations or smooths the raw series into a monotonic curve.
    """
    n = len(values)
    if not n:
        return []
    if n <= limit:
        indices = set(range(n))
    else:
        indices = {0, n - 1}
        bins = max(1, (limit - 2) // 2)
        for b in range(bins):
            first, last = b * n // bins, (b + 1) * n // bins
            valid = [i for i in range(first, last) if finite(values[i])]
            if valid:
                indices.add(min(valid, key=values.__getitem__))
                indices.add(max(valid, key=values.__getitem__))
    rows, rolling, invalid = [], 0.0, 0
    for i, value in enumerate(values):
        rolling += value if finite(value) else 0
        invalid += 0 if finite(value) else 1
        if i >= window:
            old = values[i - window]
            rolling -= old if finite(old) else 0
            invalid -= 0 if finite(old) else 1
        if i in indices:
            rows.append({'iteration': i + 1, 'loss': value if finite(value) else None,
                         'mean_loss': rolling / min(window, i + 1) if not invalid else None})
    return rows


class RunReader:
    def __init__(self, run, alive=process_alive):
        self.run = Path(run).resolve()
        self.alive = alive
        self.cache = {}
        self.curve_cache = {}
        self.lock = threading.Lock()

    def json_file(self, name, warnings):
        path = self.run / name
        try:
            stat = path.stat()
            key = (stat.st_mtime_ns, stat.st_size)
            old = self.cache.get(name)
            if old and old[0] == key:
                return old[1]
            value = json.loads(path.read_text(encoding='utf-8-sig'))
            if not isinstance(value, dict):
                raise ValueError('Expected an object')
            self.cache[name] = (key, value)
            return value
        except FileNotFoundError:
            return self.cache.get(name, (None, {}))[1]
        except (OSError, ValueError) as exc:
            warnings.append(f'{name}: 저장 중이거나 읽기 실패. 마지막 정상 기록을 유지합니다. ({type(exc).__name__})')
            return self.cache.get(name, (None, {}))[1]

    def read(self, now=None):
        with self.lock:
            return self._read(now or datetime.now(timezone.utc))

    def _read(self, now):
        warnings = []
        state = self.json_file('status.json', warnings)
        manifest = self.json_file('run_manifest.json', warnings)
        history = self.json_file('training_history.json', warnings)
        seconds = self.json_file('training_seconds.json', warnings)
        command = manifest.get('train_command', [])

        def option(name, default):
            try:
                return int(command[command.index(name) + 1])
            except (ValueError, IndexError, TypeError):
                return default

        base_steps, basis_steps = option('--base-steps', 30000), option('--basis-steps', 10000)
        low_modes, high_modes = option('--low-modes', 6), option('--high-modes', 12)
        labels = [f'열 · Low K={low_modes}', f'열 · High K={high_modes}', LABELS[2],
                  f'역학 · Low K={low_modes}', f'역학 · High K={high_modes}', LABELS[5]]
        budgets = {name: basis_steps if name.endswith('basis') else base_steps for name in NAMES}
        logs = {name: {} for name in NAMES}
        log_text = ''
        try:
            log_text = (self.run / 'training_cuda.log').read_text(encoding='utf-8', errors='replace')
        except FileNotFoundError:
            pass
        for match in LOG_PATTERN.finditer(log_text):
            physics, kind, k, step, total, tail = match.groups()
            suffix = 'basis' if kind == 'basis' else 'low' if int(k) == low_modes else 'high' if int(k) == high_modes else None
            if suffix is None:
                continue
            name, step = f'{physics}_{suffix}', int(step)
            values = {}
            for key, value in VALUE_PATTERN.findall(tail):
                try:
                    number = float(value)
                    values[key] = number if math.isfinite(number) else None
                except ValueError:
                    continue
            loss = values.get('query_ms' if suffix == 'basis' else 'fosls')
            logs[name][step] = dict(iteration=step, loss=loss, mean_loss=None,
                                    uncorrected_ms=values.get('uncorrected_ms'), diversity=values.get('diversity'))
            if loss is None:
                warnings.append(f'{name} iteration {step}: 유효한 loss 값이 없습니다.')
            if int(total) != budgets[name]:
                warnings.append(f'{name}: 로그의 반복 수와 실행 설정이 다릅니다.')

        phase = state.get('phase', 'unknown')
        status = state.get('status', 'unknown')
        updated, started = timestamp(state.get('updated')), timestamp(state.get('started'))
        age = max(0, (now - updated).total_seconds()) if updated else None
        launcher_alive = self.alive(state.get('launcher_pid'))
        if status == 'running':
            if launcher_alive is False:
                status = 'interrupted'
            elif age is None or age > 90:
                status = 'stale'
        curves, stages = {}, []
        history_key = self.cache.get('training_history.json', (None,))[0]
        for index, name in enumerate(NAMES):
            values = history.get(name, [])
            values = values if isinstance(values, list) else []
            count = min(budgets[name], max(len(values), max(logs[name], default=0)))
            complete = len(values) >= budgets[name]
            if values:
                cache_key = (history_key, name)
                if self.curve_cache.get(name, (None,))[0] != cache_key:
                    self.curve_cache[name] = (cache_key, sample_curve(values))
                curves[name] = self.curve_cache[name][1]
                latest = values[-1] if finite(values[-1]) else None
                if latest is None:
                    warnings.append(f'{name}: 마지막 loss가 유한수가 아닙니다.')
                first = values[0] if finite(values[0]) else None
            else:
                curves[name] = [logs[name][s] for s in sorted(logs[name])]
                latest = curves[name][-1]['loss'] if curves[name] else None
                first = curves[name][0]['loss'] if curves[name] else None
            stages.append(dict(id=name, label=labels[index], target=budgets[name], confirmed=count,
                               percent=100 * count / budgets[name], complete=complete,
                               status='complete' if complete else 'pending',
                               loss_kind='Query residual MSE' if name.endswith('basis') else 'FOSLS',
                               latest_loss=latest, first_loss=first, history_count=len(values),
                               curve_kind='full_history' if values else 'sparse_log',
                               seconds=seconds.get(name), plotted_points=len(curves[name])))

        active = None
        if phase == 'training_cuda' and state.get('status') != 'completed':
            candidates = [s for s in stages if not s['complete']]
            observed = [s for s in candidates if s['confirmed'] > 0]
            if candidates:
                current = observed[-1] if observed else candidates[0]
                active = current['id']
                current['status'] = 'active' if status == 'running' else status
        total = sum(budgets.values())
        confirmed = sum(s['confirmed'] for s in stages)

        # Time extrapolation is deliberately separate from confirmed iterations.
        # Active stage start is approximate: GPU phase start + completed timings.
        eta = None
        eta_note = '기저 모델의 실행 속도 기록이 더 쌓이면 계산합니다.'
        active_remaining = None
        if status == 'running' and active:
            phase_start = timestamp(state.get('phase_started'))
            current = next(s for s in stages if s['id'] == active)
            rates = {}
            for s in stages:
                if s['complete'] and finite(s['seconds']) and s['seconds'] > 0:
                    rates.setdefault('basis' if s['id'].endswith('basis') else 'base', []).append(s['seconds'] / s['target'])
            if phase_start and current['confirmed'] >= current['target'] * .2:
                elapsed = max(0, (now - phase_start).total_seconds() - sum(
                    s['seconds'] for s in stages if s['complete'] and finite(s['seconds'])))
                rate = elapsed / current['confirmed']
                rates.setdefault('basis' if active.endswith('basis') else 'base', []).append(rate)
                active_remaining = rate * (current['target'] - current['confirmed'])
            if 'base' in rates and 'basis' in rates:
                remaining = 0.0
                for s in stages:
                    kind = 'basis' if s['id'].endswith('basis') else 'base'
                    remaining += sum(rates[kind]) / len(rates[kind]) * (s['target'] - s['confirmed'])
                eta = [round(remaining * .65), round(remaining * 1.7)]
                eta_note = '측정된 단계 속도의 외삽 범위(통계적 신뢰구간 아님). 역학 단계 속도에 따라 변동하며 FEM 평가 시간은 제외합니다.'

        evaluation_log = ''
        if phase in ('evaluation_cpu', 'completed') or (self.run / 'evaluation_cpu.log').exists():
            try:
                evaluation_log = (self.run / 'evaluation_cpu.log').read_text(encoding='utf-8', errors='replace')
            except OSError:
                pass
        ended = timestamp(state.get('completed')) if state.get('status') == 'completed' else updated if state.get('status') == 'failed' else None
        return dict(run_name=self.run.name, run_path=str(self.run), status=status,
                    declared_status=state.get('status'), phase=phase,
                    started=state.get('started'), updated=state.get('updated'),
                    observed_at=now.astimezone().isoformat(timespec='seconds'),
                    heartbeat_age_seconds=round(age, 1) if age is not None else None,
                    launcher_alive=launcher_alive, launcher_pid=state.get('launcher_pid'),
                    child_pid=state.get('child_pid'), active_stage=active,
                    confirmed_steps=confirmed, target_steps=total, percent=confirmed / total * 100,
                    completed_models=sum(s['complete'] for s in stages),
                    elapsed_seconds=max(0, round(((ended or now) - started).total_seconds())) if started else None,
                    eta_training_seconds=eta, eta_note=eta_note,
                    active_remaining_seconds=active_remaining,
                    gpu=manifest.get('gpu', 'GPU 정보 없음'),
                    stages=stages, curves=curves, warnings=warnings,
                    error=state.get('error'),
                    log_tail=(evaluation_log or log_text).splitlines()[-45:])


def reviewed_snapshot(data, identity='dashboard:7fe06de5-07bf-4089-8a6c-a08844674be5'):
    files = ['status.json', 'training_cuda.log', 'training_history.json', 'training_seconds.json', 'run_manifest.json']
    source = dict(name=data['run_name'], provider='Local training output',
                  files=[str(Path(data['run_path']) / name) for name in files],
                  description='현재 실행의 로컬 출력만 읽습니다. 원본 학습 코드는 수정하지 않습니다.',
                  evidenceFlow=[{'title': '재현 가능한 읽기', 'detail': 'monitor/server.py RunReader.read(): status heartbeat + max logged iteration or saved history length per stage.'}],
                  caveats=['진행률은 확인된 반복 수 / 설정된 총 반복 수입니다. 시간 비율 또는 수렴도를 의미하지 않습니다.',
                           '진행 중 loss는 20% 간격 로그입니다. 단계 완료 후 전체 iteration history를 읽습니다.',
                           '완료 곡선은 원본의 구간별 최솟값/최댓값을 최대 1000개 표시합니다. 이동평균은 원본 전체에 대한 최근 250회 평균입니다.'],
                  metricDefinitions=[{'label': '확인된 학습 진행률', 'definition': '각 단계의 로그 반복 수와 저장된 history 길이 중 큰 값을 단계 목표 이내로 합산 / 총 목표 반복 수 × 100.',
                                      'componentIds': ['training-progress']}])
    progress = {k: v for k, v in data.items() if k not in ('stages', 'curves', 'log_tail', 'warnings')}
    queries = {'progress': {'rows': [progress], 'source': source},
               'stages': {'rows': data['stages'], 'source': source},
               'logs': {'rows': [{'line': i + 1, 'text': line} for i, line in enumerate(data['log_tail'])], 'source': source}}
    for name in NAMES:
        queries['loss_' + name] = {'rows': data['curves'][name], 'source': source,
            'methods': [{'language': 'Python', 'code': 'monitor/server.py: sample_curve(history, limit=1000, window=250). Sparse log points are used unchanged until the full saved history exists.'}]}
    return dict(id=identity, title='PINO 학습 현황', surface='dashboard', buildStatus='complete',
                generatedAt=data['observed_at'], filters=[], queries=queries)


class Handler(SimpleHTTPRequestHandler):
    reader = None

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        super().end_headers()

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/api/progress':
            return self.send_json(self.reader.read())
        if path == '/api/reviewed':
            return self.send_json(reviewed_snapshot(self.reader.read()))
        if path == '/api/history':
            # Only this allowlisted source is downloadable; arbitrary paths are not served.
            try:
                data = (self.reader.run / 'training_history.json').read_bytes()
                json.loads(data)
            except (OSError, ValueError):
                self.send_error(503, 'History is being saved; retry shortly')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Disposition', 'attachment; filename="training_history.json"')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path.startswith('/api/'):
            self.send_error(404)
            return
        super().do_GET()

    def send_json(self, value):
        data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        # Polling is intentionally quiet; no credentials or training inputs logged.
        if args and str(args[1] if len(args) > 1 else '') not in ('200', '304'):
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--write-snapshot', action='store_true')
    args = parser.parse_args()
    reader = RunReader(args.run)
    if args.write_snapshot:
        target = HERE / 'app/src/data.json'
        old = json.loads(target.read_text(encoding='utf-8'))
        target.write_text(json.dumps(reviewed_snapshot(reader.read(), old['id']), ensure_ascii=False), encoding='utf-8')
        print(target)
        return
    Handler.reader = reader
    server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(Handler, directory=str(HERE / 'app/dist')))
    print(f'PINO monitor: http://127.0.0.1:{args.port} (PID {os.getpid()})', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
