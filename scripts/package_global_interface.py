"""Copy completed, validated evidence into the publication folder by allowlist.

This never copies FEM caches, optimizer checkpoints, temporary files, or logs.
Existing identical files are retained; conflicting files cause a failure.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from validate_global_interface import validate

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'runs/global_interface')
    parser.add_argument('--output', type=Path, default=ROOT/'results/global_interface')
    parser.add_argument('--fusion', type=Path, default=ROOT/'runs/fusion_probe')
    parser.add_argument('--invariance', type=Path, default=ROOT/'runs/invariance_probe')
    args = parser.parse_args()
    run, out = args.run.resolve(), args.output.resolve()
    if run == out:
        raise ValueError('Use a separate publication folder')
    validate(run)
    cfg = json.loads((run/'config.json').read_text())
    training = json.loads((run/'training_metadata.json').read_text())
    assert training['status'] == 'completed' and training['base_weights_unchanged']
    files = []
    for name in ['config.json', 'training_metadata.json', 'training_manifest.json',
                 'implementation_sha256.json', 'execution_revision.json', 'status.json']:
        files.append((run/name, Path(name)))
    for name in ['recovery.json','resumed_implementation_sha256.json']:
        if (run/name).exists():
            files.append((run/name,Path(name)))
    for variant in cfg['variants']:
        for seed in cfg['seeds']:
            folder = Path(f'{variant}_seed{seed}')
            for kind in ['thermal', 'mech']:
                names = [f'{kind}_best.pt', f'{kind}_history.json', f'{kind}_completed.json']
                names += [f'{kind}_step{s:05d}.pt' for s in range(cfg['checkpoint_every'],cfg['steps']+1,cfg['checkpoint_every'])]
                for name in names:
                    files.append((run/folder/name, folder/name))
    for pattern in ['*.csv', '*.npz', 'metadata.json', 'evaluation_config.json', 'provenance.json', 'status.json']:
        for source in (run/'evaluation').glob(pattern):
            files.append((source, Path('evaluation')/source.name))
    for source_dir, target_dir, names in [
        (args.fusion, 'exploratory_fusion', ['per_case.csv','summary_by_seed.csv','metadata.json']),
        (args.invariance, 'invariance_probe', ['thermal_invariance.csv','metadata.json']),
    ]:
        for name in names:
            files.append((source_dir/name, Path(target_dir)/name))
    # Preflight all candidates before making a partial publication directory.
    for source, relative in files:
        if not source.is_file():
            raise FileNotFoundError(source)
        target = out/relative
        if target.exists() and source.read_bytes() != target.read_bytes():
            raise FileExistsError(f'Different publication file already exists: {relative}')
    hashes = {}
    for source, relative in files:
        target = out/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        hashes[relative.as_posix()] = hashlib.sha256(target.read_bytes()).hexdigest()
    (out/'packaged_evidence_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8')
    validate(out)
    print(f'Packaged {len(files)} evidence files ({sum((out/p).stat().st_size for p in hashes)/1e6:.1f} MB).')


if __name__ == '__main__':
    main()
