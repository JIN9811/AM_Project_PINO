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
- [x] Write and run initially failing tests for boundaries/jumps, derivatives, conditioning, global support and QR backward.
- [x] Implement local and global bases; run the full tests.

### Task 2: Training and evaluation
Files: experiments/global_interface/run.py, evaluate.py, configs/global_interface.json.
- [x] Implement reproducible GPU training, independent physics validation, periodic checkpoints, resume and progress records.
- [x] Smoke train/reload both physics and all variants; verify finite gradients and immutable base weights.
- [ ] Execute 3,000 + 3,000 steps for all variants and correction seeds 7,17,27.
- [ ] Evaluate against identical fine FEM cases; recompute summary from raw records.

### Task 3: Reporting and publication
Files: experiments/global_interface/report.py, docs/GLOBAL_INTERFACE_KO.md, results/global_interface/, README.md, CI validation.
- [ ] Generate loss, accuracy and field figures, with legends outside data areas.
- [ ] Explain formula, parameters, checkpoint selection, costs, seed scope and gains/degradation.
- [ ] Verify all results, run regression checks, review branch and commit/push to public main.

## Execution ledger
2026-12-03: Clean baseline validation passed (140,000 losses, 672 summary values). Ruling: use a feature branch in the user-prioritized desktop checkout; no checkout relocation. User already authorized implementation and publication, so no additional approval gate. Another GPU training is active and will not be stopped. Equal-step primary comparisons, measured wall time reported with GPU contention caveat.

Task 1 complete: five numerical tests pass; original local-template equivalence, eight-field boundary/jump constraints, finite-difference spatial derivatives, global support/conditioning, and QR-only gradient path. Commit cbfe326 records the numerical training implementation used by the active process.

Task 2 in progress: 54,000-step GPU run started 2026-12-03 18:03 KST. Completed initial 2-step smoke runs for all variants, including save/reload. A/seed7 completed 6,000 steps and initial 16-case FEM comparison; all three variants and correction seeds remain required.

Independent review found no model/objective defects; direct assembled residual agrees with the training objective to 9.4e-10. Fixed important recovery/provenance findings with atomic checkpoint writes, pinned identities and atomic per-case evaluation bundles. Added interruption/manifest regression tests. Corrected coarse-reference thermal stress interpolation without touching original sources. Expanded all-metric seed aggregates and inherited High training cost reporting. Ten tests pass after fixes.

Ruling: active uninterrupted trainer continues using cbfe326; changes to the runner concern storage/recovery only. Its exact executed source SHA and commit are recorded, and no model/objective/sampler/optimizer changes are made during the run. Numerical comparisons retain the prescribed budgets. Cost: future recovery hardening does not retroactively protect an old in-process checkpoint write; all saved artifacts are checked before publication.

2026-12-03 19:30 KST: All seed-7 models completed. The 16 development cases show improved global displacement but degraded interface flux/stress compared with Previous Proposed; these are preliminary results, not a claim of overall improvement. Seeds 17 and 27 and the 24 fresh holdout cases remain mandatory.

Ruling: include two explicitly separate post-hoc development diagnostics: reuse of frozen old local/new global bases (16 legacy cases only), and thermal invariance to E (seed 7 only). Neither changes the primary protocol, trains new weights, touches new holdout cases, or selects checkpoints. Cost: exploratory evidence cannot establish a general improvement and is labelled accordingly.

Publication preparation: allowlist export excludes FEM caches and optimizer states, fingerprints every exported file, and rejects conflicting destination files. Notebook code and all scripts compile; the ten numerical/recovery tests pass. Actual notebook execution and full evidence validation await completion of all training and FEM evaluation.

2026-12-03 20:47 KST: The initial trainer stopped while replacing status.tmp at high_local/seed27/mech step 1100. Windows error 5 was reproduced using a genuine Windows reader handle that briefly denies file replacement. A new regression test failed before the fix. Centralized atomic replacement now retries transient Windows sharing/access errors for a bounded interval and preserves the prior file; all 11 tests pass. Resume uses the intact step-1000 optimizer/RNG checkpoint, so 100 uncheckpointed steps are replayed. No model, residual, sampling, optimizer, or budget changes are introduced. The initial and resumed implementation revisions are recorded separately; elapsed time for the failed invocation and the interruption are retained.
