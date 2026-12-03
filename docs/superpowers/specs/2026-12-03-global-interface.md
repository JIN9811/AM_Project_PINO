# Global and interface correction experiment

User-approved scope: implement and run the proposed High-based correction ablations, compare measured results, and publish code and evidence in the existing public repository.

Freeze the original High thermal/mechanical operators. Compare A: local rank 4; B: local rank 4 + global rank 4; C: the same two-scale correction conditioned on geometry/material parameters. Preserve original source files and checkpoint bytes. All eight outputs, hard external boundary conditions and interface transmission conditions remain valid. No FEM targets in training. The online coefficients use the existing scaled float64 QR solve.

Train each correction for 3,000 thermal and 3,000 mechanical steps, batch 8, 512 fit + 512 independent query points, Adam with cosine scheduling. Run correction seeds 7, 17, 27; these share the original seed-7 base and are not independent full-model training repetitions. Select checkpoints with independent physics-residual validation, never test FEM. Save intermediate checkpoints every 500 steps. Report added training cost and the inherited base training cost separately. Equal steps do not imply equal computation.

Evaluate original Low/High/Proposed and all new variants on identical points and FEM meshes: the existing 16 cases, 11 explicit extension cases, and a newly generated held-out ID/OOD set. Use the original fine P1 reference and coarse/fine sensitivity checks. Report all metrics, including degradation, dispersion over correction seeds, and point substitutions. No arbitrary geometry/BC generalization claim.

Implementation choice: the global correction is a smooth boundary-masked learned basis; local correction uses the existing level-0 transmission template. Conditioned networks take normalized cx, cy, R, log(k ratio), log(E ratio). Spatial derivatives hold these parameters fixed.
