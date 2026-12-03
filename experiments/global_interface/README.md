# Global and interface correction

Three actual ablations share the frozen High thermal/mechanical operators:

| Variant | Local rank | Global rank | Explicit basis conditioning |
|---|---:|---:|---|
| `high_local` (A) | 4 | 0 | None |
| `global_local` (B) | 4 | 4 | None |
| `conditioned` (C) | 4 | 4 | cx, cy, R, log(k ratio), log(E ratio) |

No FEM labels are used. The original level-0 local template imposes continuity of temperature, displacement, normal heat flux, and traction. A smooth global basis preserves those jumps and enforces homogeneous outer boundary conditions through masks. Online coefficients are obtained by the original column-scaled float64 QR solver. Spatial derivatives hold geometry/material inputs constant.

Run from the repository root, using the pinned dependencies:

```bash
python -m unittest discover -s tests -v
python experiments/global_interface/run.py --output runs/my_ablation
python experiments/global_interface/evaluate.py --run runs/my_ablation --output runs/my_ablation/evaluation
python scripts/validate_global_interface.py runs/my_ablation
python experiments/global_interface/report.py --run runs/my_ablation
```

The report generator defaults to the published `results/global_interface` asset links. To regenerate publication figures and the Korean report, use its default `--run`. For a new research run, inspect the numerical CSVs before replacing the publication directory; results are never copied or published automatically.

Training `--resume` requires an identical configuration, frozen base hashes, model implementation, PyTorch version and device. It resumes a saved optimizer/RNG checkpoint; it does not silently change the budget. Completed runs retain their original training metadata. Evaluation `--resume` additionally pins checkpoint fingerprints and evaluation implementation; cases commit atomically as complete bundles.

Checkpoints are saved every 500 steps and selected using the minimum fixed validation physics residual. Test FEM errors do not enter selection. The three correction seeds share one already trained base, so seed dispersion must not be described as full-model retraining uncertainty. Equal optimization steps are not equal wall time or parameter count.

The numerical training implementation used for the published run is recorded in `execution_revision.json`. The subsequent storage/resume hardening does not change the trained model, residual, sampling, or optimizer. All eight output fields and all per-case metrics are retained.

`scripts/package_global_interface.py` verifies the completed run and copies an explicit evidence allowlist into a separate publication directory. It excludes FEM caches and optimizer states, preserves the checkpoint and CSV bytes, and rejects conflicting existing files. `packaged_evidence_sha256.json` fingerprints the exported evidence; figures are regenerated separately from these files.

The optional exploratory scripts `fusion_probe.py` and `invariance_probe.py` are separate diagnostics on the already trained seed-7 models. They do not belong to the equal-step A/B/C training comparison and do not select checkpoints using the new holdout set.
