# Global/interface correction implementation plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Run and publish an auditable three-variant GPU ablation.
**Architecture:** Frozen original High operators, learned rank-4 local and optional rank-4 global corrections, optionally conditioned on five input parameters; existing QR fits and independent FEM evaluation.
**Tech Stack:** Python 3.11, PyTorch CUDA, NumPy/SciPy, Matplotlib.
**Spec:** docs/superpowers/specs/2026-12-03-global-interface.md

## Global Constraints
Original src files and prior results remain byte-identical. No FEM training targets. Checkpoint selection excludes test cases. Publish every tested variant and failure. Do not interrupt another running training process.

## Review Focus
- All eight mixed-field boundary and jump conditions, including global corrections.
- Parameter conditioning must preserve spatial differentiation and respond to changed materials.
- Online QR gradients must reach both local/global networks.
- Common evaluation cases/points; correct area weights and seed aggregation.
- Resume must not overwrite completed evidence or silently change configuration.

### Task 1: Model and tests
Files: experiments/global_interface/model.py, tests/test_global_interface.py.
Interface: CorrectionBasis(kind, variant, local_rank=4, global_rank=4, width=32), rank/level attributes and forward(a, xy, phase=None) compatible with original Predictor.
- [ ] Write and run initially failing tests for boundaries/jumps, derivatives, conditioning, global support and QR backward.
- [ ] Implement local and global bases; run the full tests.

### Task 2: Training and evaluation
Files: experiments/global_interface/run.py, evaluate.py, configs/global_interface.json.
- [ ] Implement reproducible GPU training, independent physics validation, periodic checkpoints, resume and progress records.
- [ ] Smoke train/reload both physics and all variants; verify finite gradients and immutable base weights.
- [ ] Execute 3,000 + 3,000 steps for all variants and correction seeds 7,17,27.
- [ ] Evaluate against identical fine FEM cases; recompute summary from raw records.

### Task 3: Reporting and publication
Files: experiments/global_interface/report.py, docs/GLOBAL_INTERFACE_KO.md, results/global_interface/, README.md, CI validation.
- [ ] Generate loss, accuracy and field figures, with legends outside data areas.
- [ ] Explain formula, parameters, checkpoint selection, costs, seed scope and gains/degradation.
- [ ] Verify all results, run regression checks, review branch and commit/push to public main.

## Execution ledger
2026-12-03: Clean baseline validation passed (140,000 losses, 672 summary values). Ruling: use a feature branch in the user-prioritized desktop checkout; no checkout relocation. User already authorized implementation and publication, so no additional approval gate. Another GPU training is active and will not be stopped. Equal-step primary comparisons, measured wall time reported with GPU contention caveat.
