# Variational Ritz Correction Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement task-by-task.

**Goal:** Add and evaluate a Chapter 4 energy correction, with source-backed mathematical interpretation.
**Architecture:** Frozen PINO prior; deterministic interface-enriched trial functions; thermal and elastic Ritz solves; constitutive recovery; independent FEM evaluation.
**Tech Stack:** Python, PyTorch, NumPy/SciPy, Matplotlib, Jupyter.
**Spec:** docs/superpowers/specs/2026-12-03-variational-ritz-design.md

## Global Constraints
Original src, prior experiments and published numerical results remain byte-identical. No FEM labels in the correction. Preserve other running GPU jobs. Use the existing desktop checkout on a feature branch as previously requested. No claims of pointwise hard interface traction for the new primal method. No hidden extra neural training.

## Review Focus
- Quadrature covers the square with positive weights, correct area and phase volumes.
- Engineering shear factors and thermal paper2d forcing agree with the existing benchmark.
- Trial gradients, energy stationarity, boundary conditions and homogeneous eight-field solution are correct.
- Fresh holdout inputs are independent of previous holdouts; all methods use identical references.
- Inference cost and the no-neural-prior control distinguish added numerical computation from neural learning.

### Task 1: Ritz solver and verification
- [ ] Write failing tests for area/phase integration, analytic gradients, energy stationarity, external BCs, continuity of primal traces and the homogeneous eight-field solution.
- [ ] Implement experiments/variational_ritz/solver.py: quadrature(a, n_angle, n_radial), trial_basis(a, xy, axis, global_modes, angular_modes), scaled_solve(K, rhs), RitzPredictor(prior, config).fit().
- [ ] Run the tests; check independent energy variation and quadrature refinement on development cases. Commit the solver.

### Task 2: Full paired comparison
- [ ] Implement a resumable evaluator with pinned sources/weights/configuration; save per-case metrics, point values, coefficients, field arrays, costs and reference sensitivity.
- [ ] Run legacy/extension and fresh ID/OOD cases against the existing independent fine FEM. Include B+Ritz and no-neural-prior controls, plus specified rank/quadrature checks.
- [ ] Validate tables against raw records and publish allowlisted evidence only.

### Task 3: Interpretation and publication
- [ ] Derive energy stationarity, explain the syllabus connection, and interpret observed gains, tradeoffs and failures in Korean.
- [ ] Create common-style figures, an executable notebook and updated README/reproduction guide. Execute notebook and inspect figures.
- [ ] Run full relevant tests and an independent whole-branch review; resolve important findings, commit, push and verify CI.

## Execution ledger
2026-12-03: Reviewed all six syllabus pages and the relevant original equations. Ch.4 selected rather than a new label for existing weighted FOSLS. Ruling: use the existing desktop checkout on feature/variational-ritz-correction, consistent with user priority and earlier workspace choice; no additional approval round. Pre-flight: Task 2 consumes solver methods and unchanged benchmark helpers; Task 3 consumes evaluator CSV/NPZ/JSON and the same config. Exact interface flux continuity is deliberately not promised by a primal variational trial space.

Task 1 development: observed six solver tests fail before their features and pass afterwards. Quadrature area/phase integration, analytic derivatives, energy stationarity, homogeneous eight-field recovery and rejection of a manufactured wrong prior pass. Task 2 protocol test also passed after its expected initial failure. Initial compact-only correction regressed on legacy flux/stress; trials were enriched and a neural-amplitude variational direction was added. This ruling and the frozen final configuration are recorded in the spec. No fresh holdout has been examined during this choice.
