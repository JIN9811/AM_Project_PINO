# Chapter 4: variational correction of the PINO prediction

## Intent and syllabus connection
The user requested one additional course topic and an actual numerical improvement, and explicitly asked to check the syllabus. MAS560_2026Fall_v10.pdf, pages 3 and 6, requires a Part I–II method plus a Part III method and identifies calculus of variations as Chapter 4, weeks 10–11. Connect the existing reduced representation/scaling to a new Rayleigh–Ritz energy projection; derive stationarity, do not merely rename the existing energy-weighted FOSLS objective. User preferences authorize selection and execution without another approval round.

## Approaches and choice
SVD preconditioning alone overlaps the existing normalized QR solve. Further material conditioning gave small displacement gains and larger seed variability. Choose Chapter 4 primal energy minimization: correct a frozen PINO temperature/displacement using a mesh-free global and interface-enriched trial space, then recover flux/stress from the constitutive laws. This is an inference-time physics correction, not a newly trained neural network or a claim of a pure FNO speedup.

## Mathematical design
Minimize J_T(T)=1/2 integral k |grad T|^2, with T=1/0 on left/right. For the corrected T, minimize J_u(u)=1/2 integral eps(u):C:eps(u) - integral beta T div(u), with roller displacement conditions. Write T=T_PINO+sum c_j phi_j and u=u_PINO+sum d_j v_j. Stationarity yields Kc=-g in each stage. Recover q=-k grad T and sigma=C:eps(u)-beta T I, preserving the existing paper2d convention.

Global functions use the existing boundary-compatible cosine family with polynomial masks; compact polar interface enrichment permits continuous fields with phase-dependent normal derivatives. Physical quadrature splits the circular interface, compact support endpoints and square-corner directions. No FEM arrays, labels, mesh elements or test errors enter the solve. Energy matrices are symmetrically scaled and solved by a documented eigenvalue tolerance. Essential BCs and constitutive laws are exact; normal-flux/traction continuity is weak, not pointwise hard, and must be measured rather than concealed.

## Evaluation and honest limits
Preserve all original code, weights and published results. Initial development uses only legacy/explicit-input cases. Prescribe a main trial space (8 global modes per coordinate, 12 angular modes, five radial profiles) and quadrature (24 angular Gauss points per corner sector, 16 radial Gauss points per interval), then test refinement. Compare the earlier Proposed, B, C, B plus Ritz, and Ritz without a neural prior. The latter identifies whether gains come from the additional numerical solver rather than learned generalization. No extra training is needed for this design; report measured setup/inference costs.

Use fresh 12 ID geometries generated with seed 202612032 and the same 12 geometries with both material ratios 15, not the previous study's holdout. Include the prior 16 cases and 11 explicit extension cases. Report all six primary field/region metrics, all eight output components, direct substitutions, boundary/interface metrics, quadrature/rank sensitivity, and any degradation. Deterministic correction is paired with a specified saved B seed; additional seed checks must be labeled by their actual scope. Publish the implemented result, whether or not every metric improves, with Korean scientific interpretation, reproducible notebook, common colors and explicit cost/constraint tradeoffs.

## Sources
- User-provided MAS560_2026Fall_v10.pdf: pages 3, 4, 6 (local course context; do not publish the PDF).
- E and Yu, The Deep Ritz Method, https://arxiv.org/abs/1710.00211 (variational neural methods; this implementation uses a linear correction solve).
- Bleyer, Linear elasticity, https://bleyerj.github.io/comet-fenicsx/intro/linear_elasticity/linear_elasticity.html (weak elasticity formulation).

## Development ruling before fresh evaluation
The initial cosine/compact-only Ritz trial space reduced displacement but increased flux errors on the legacy OOD case. Added Legendre global functions (so corrections can vary natural boundary derivatives), masked continuous circular harmonic enrichment, and one free amplitude for each neural temperature/displacement direction. These amplitudes are solved by energy stationarity, never fitted to FEM values; they allow the variational method to reject an inaccurate neural prior. A manufactured contaminated-prior test demonstrates this behavior.

The final primary configuration is 8 Legendre modes per coordinate, compact angular order 12 with five radial profiles, masked harmonic order 12, 32 angular Gauss points per corner sector and 20 radial Gauss points per split interval: 213 analytic scalar functions, plus one neural temperature direction and one vector displacement direction. Thus the two systems have 214 and 427 coefficients. A larger space is a development sensitivity check, not a separate claim selected on fresh data. All development results, including regressions, are retained. PINO-free controls are essential because the observed neural amplitude can be small. Full evaluation is paired seed7 on all 51 cases, plus B/B+Ritz seeds17/27 on the fresh 24 cases (351 total model-case-seed rows).
