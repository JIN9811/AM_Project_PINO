"""Portable launcher: original R3 CUDA training followed by CPU FEM evaluation."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
NETS = ('thermal_low', 'thermal_high', 'thermal_basis', 'mech_low', 'mech_high', 'mech_basis')
EVAL_KEYS = {'test_cases','test_points','near_band','fem_angle','fem_inner','fem_outer','chunk','ood','check_convergence'}

def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')

def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)

def arguments(config, evaluation=False):
    result = []
    for key, value in config.items():
        if (key in EVAL_KEYS) != evaluation:
            continue
        option = '--' + key.replace('_', '-')
        if isinstance(value, bool):
            if value: result.append(option)
        elif value is not None:
            result += [option, str(value)]
    return result

def execute(command, phase, output, state):
    logfile = output / (phase + '.log')
    with logfile.open('w', encoding='utf-8') as log:
        child = subprocess.Popen(command, cwd=ROOT, env=dict(os.environ, PYTHONUTF8='1', PYTHONUNBUFFERED='1'), stdout=log, stderr=subprocess.STDOUT)
        state.update(phase=phase, phase_started=now(), child_pid=child.pid, log=str(logfile))
        try:
            while True:
                code = child.poll()
                lines = logfile.read_text(encoding='utf-8', errors='replace').splitlines()
                state.update(updated=now(), phase_exit_code=code, last_log_line=lines[-1] if lines else '')
                save(output/'status.json', state)
                if code is not None:
                    if code != 0: raise RuntimeError(f'{phase} exited {code}; see {logfile}')
                    return
                time.sleep(5)
        except BaseException:
            if child.poll() is None:
                child.terminate()
                child.wait()
            raise

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('all','evaluate'), default='all')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/gpu_10x.json')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/gpu_10x')
    parser.add_argument('--load', type=Path, default=ROOT/'results/gpu_10x')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    output = args.output.resolve()
    source = json.loads((ROOT/'docs/source_provenance.json').read_text(encoding='utf-8'))
    for name, digest in source['original_source_sha256'].items():
        if hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Original source differs from the recorded experiment: {name}')
    common = [sys.executable, '-X', 'utf8', '-u', str(ROOT/'src/benchmark_mixed_thermoelastic.py'), *arguments(config), '--output', str(output)]
    train = common + ['--device', 'cuda', '--train-only', ','.join(NETS)]
    weights = args.load.resolve() if args.mode == 'evaluate' else output
    evaluate = common + ['--device', 'cpu', '--load', str(weights), *arguments(config, True)]
    if args.mode == 'evaluate':
        missing = [name for name in NETS if not (weights/f'{name}.pt').is_file()]
        if missing: raise FileNotFoundError(f'Missing saved networks; refusing implicit retraining: {missing}')
    if args.dry_run:
        print(json.dumps({'train': train if args.mode == 'all' else None, 'evaluate': evaluate}, indent=2))
        return
    if output.exists(): raise FileExistsError(f'Use a new output directory; existing results will not be overwritten: {output}')
    import torch
    if args.mode == 'all' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Install a CUDA-enabled PyTorch build; no silent CPU fallback.')
    output.mkdir(parents=True)
    state = dict(status='running', phase='preflight', started=now(), updated=now(), launcher_pid=os.getpid(), output=str(output))
    save(output/'run_manifest.json', dict(started=state['started'], train_command=train if args.mode == 'all' else [], evaluation_command=evaluate, config=config, versions={'torch':torch.__version__, 'cuda':torch.version.cuda}, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, original_source_sha256=source['original_source_sha256']))
    try:
        if args.mode == 'all':
            execute(train, 'training_cuda', output, state)
            state['training_completed'] = now()
        execute(evaluate, 'evaluation_cpu', output, state)
        state.update(status='completed', phase='completed', updated=now(), completed=now())
        save(output/'status.json', state)
    except BaseException as exc:
        state.update(status='failed', updated=now(), error=repr(exc))
        save(output/'status.json', state)
        raise

if __name__ == '__main__': main()
