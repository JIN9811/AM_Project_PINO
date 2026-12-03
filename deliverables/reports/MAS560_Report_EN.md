# Physics Informed Neural Operators with Variational Correction for Heterogeneous Thermoelasticity

MAS560 Course Project Report  |  2026.12.04

## Abstract

This study examines a physics-informed neural operator (PINO) for heterogeneous thermoelasticity with a circular inclusion and evaluates two successive modifications. Eight temperature, heat-flux, displacement, and stress components are compared with an independent finite element solution. The first modification extends a local low-rank correction to the entire domain. The second places a frozen neural prediction in a Rayleigh–Ritz trial space and solves the stationarity conditions of thermal and elastic energies. On fresh cases with both material ratios equal to 15, mean relative L2 errors decrease from 13.451% to 2.836% for heat flux and from 10.649% to 1.992% for stress. A variational solver without the neural direction achieves similar accuracy, while additional computational cost and nonzero pointwise interface jumps remain. The results therefore support physics-based inference correction, with a limited and separately assessed contribution from the frozen neural prior.

Keywords: physics-informed neural operator; thermoelasticity; material interface; calculus of variations; Rayleigh–Ritz method

## 1 Introduction

In heterogeneous materials, temperature and displacement may remain continuous while their derivatives and material-weighted fluxes change sharply. Agreement in the overall field trend is consequently insufficient to establish accurate local transfer. Motivated by mixed PINNs for thermo-mechanical systems [1], this project considers a neural operator that accepts multiple geometric and material inputs [2,3].

The direct implementation baseline is the user-supplied R3 code; it is not the official implementation of [1] or a reproduction of every example in that paper. The reference solver in this repository is a SciPy-based P1 FEM, distinct from FEniCS results in the earlier Harandi reproduction project. The course connection combines nondimensionalization from Chapter 1 with calculus of variations from Chapter 4, linking numerical observations to a mathematical correction mechanism [5].

## 1.1 Research questions and evidence

The study examines insufficient training, restrictions of the correction space, and physical consistency in sequence. Extended training first tests whether additional iterations suffice. Global directions are then added to the local correction A to form B, which is compared with the geometry- and material-conditioned model C. Finally, D solves energy stationarity with B frozen. Each observed limitation motivates a distinct question for the next experiment.

Table 1. Research questions and corresponding evidence

| Question | Comparison and observation | Scope of inference |
| --- | --- | --- |
| Are more iterations sufficient? | Before/after on the same 16 inputs | Field-dependent effect; device confounded |
| Can global bias be reduced? | A → B → C | Architecture errors and thermal invariance |
| Does physical consistency improve? | B → D | 24 fresh inputs; global and interface fields |
| Is the neural direction necessary? | D / Ritz only | Separate marginal contribution and cost |
| Does the method extend to other inputs? | 11 position/radius/material cases | Evidence limited to evaluated inputs |

Numerical reductions are evaluated within matched inputs and metrics. The baseline study, first correction study (test seed 202612031), and variational study (test seed 202612032) must not be combined into a single improvement curve. Replicates for A, B, and D vary correction-training seeds; they are not independently retrained base networks.

The following sections specify settings and metrics before presenting evidence for each question. Case-level results and metrics that fail to improve accompany aggregate means, allowing both the magnitude and scope of the improvement to be assessed.

## 2 Software and computational conditions

This report compares the baseline PINO and two correction strategies with an independent FEM solution for steady thermoelasticity with a circular inclusion. Computational conditions and comparison scope precede field distributions, quantitative tables, and direct differences. All results use the recorded training and evaluation runs.

## 2.1 Software and FEM configuration

Table 2. Software and FEM settings

| Item | Value |
| --- | --- |
| Python | 3.11.9 |
| PyTorch / CUDA | 2.11.0+cu128 / 12.8 |
| NumPy | 2.4.6 |
| Training device | NVIDIA GeForce RTX 3090 |
| FEM solver | SciPy / P1 triangles |
| Reference mesh divisions | 384 / 48 / 96 |
| Reference triangles | 111,356 |
| Coarse mesh divisions | 192 / 24 / 48 |
| Evaluation CPU threads | 2 |
| Visualization samples | 100 × 100 |

FEM solves conduction first and transfers the temperature-dependent thermal load to mechanics. Mesh divisions refer to angular, inner-radial, and outer-radial directions. The reference resolution was selected to resolve interface variations and was checked against a half-resolution calculation. This comparison measures mesh sensitivity, rather than bounding the true error. The 100 × 100 samples serve visualization only.

The implementation baseline is the supplied R3 code. The SciPy FEM used here is distinct from the FEniCS analysis in the earlier Harandi reproduction. The paper [1] provides the motivation; reported values are not extracted from its figures. The first modification adds global correction directions, and the second applies Rayleigh–Ritz stationarity following Chapter 4 of the course.

## 2.2 Governing equations and nondimensional conditions

The domain is a unit square containing one circular inclusion. Inputs are its center and radius, the conductivity ratio, and the elastic-modulus ratio. No volumetric heat source or body force is applied. Steady heat conduction is solved first, and the resulting temperature drives one-way thermoelasticity. Within each material phase,

$$
\nabla\cdot\mathbf q=0,\quad \mathbf q=-k\nabla T,\qquad \nabla\cdot\boldsymbol\sigma=0
$$

$$
\boldsymbol\sigma=\mathsf C:\boldsymbol\varepsilon(\mathbf u)-\beta T\mathbf I,\quad \boldsymbol\varepsilon(\mathbf u)=\frac{\nabla\mathbf u+(\nabla\mathbf u)^{\mathsf T}}{2}
$$

$$
\lambda=\frac{E\nu}{(1+\nu)(1-2\nu)},\quad\mu=\frac{E}{2(1+\nu)},\quad\beta=2(\lambda+\mu)\alpha
$$

The R3 paper2d convention is retained: a plane-strain elastic matrix acts on a two-dimensional isotropic thermal strain. Its thermal-stress coefficient differs from the three-dimensional plane-strain convention. Across the material interface, temperature and displacement are continuous, and normal heat flux and traction must be transmitted continuously.

![Figure 1. Domain and external boundary conditions. Normal stress is not prescribed to vanish on every outer edge.](../figures/domain_EN.svg)

$$
\bar x=\frac{x}{L},\quad\bar T=\frac{T-T_0}{\Delta T},\quad\bar q=\frac{qL}{k_m\Delta T},\quad\bar u=\frac{u}{\alpha\Delta TL},\quad\bar\sigma=\frac{\sigma}{E_m\alpha\Delta T}
$$

Overbars are omitted below. All fields and direct differences are dimensionless, with kₘ = Eₘ = α = 1, Tref = 0, and ν = 0.3. Dimensional units such as mm, GPa, or K cannot be assigned to these differences without restoring the corresponding physical scales.

## 2.3 PINO architecture and training conditions

The base model combines an FNO encoder with a continuous cosine decoder. The cosine basis represents the output field; it is not an additional physical assumption that the solution must equal a prescribed cosine function. The thermal model is trained first and frozen before mechanical training. No FEM labels are used for training.

$$
\mathbf r_T=\left[\nabla\cdot\mathbf q,\ \frac{\mathbf q+k\nabla T}{\sqrt{k}}\right],\quad \mathbf r_u=\left[\nabla\cdot\boldsymbol\sigma,\ \frac{\boldsymbol\sigma-\mathsf C:(\boldsymbol\varepsilon-T\mathbf I)}{\sqrt E}\right]
$$

Training minimizes first-order-system least-squares (FOSLS) residuals, with a √2 weight on the shear constitutive residual. Low-rank coefficients are obtained by QR-based ridge least squares on fit points; basis learning uses separate query points. The mixed-output construction imposes external conditions and interface transfer constraints explicitly.

Table 3. Baseline and project configurations

| Item | Given* | Selected |
| --- | --- | --- |
| Grid / width / layers | 32 / 24 / 3 | 32 / 24 / 3 |
| Low / High modes | 6 / 12 | 6 / 12 |
| Base iterations | 3,000 | 30,000 |
| Basis iterations | 1,000 | 10,000 |
| Batch / points / learning rate | 8 / 512 / 0.001 | 8 / 512 / 0.001 |
| Ridge / diversity | 10⁻⁴ / 10⁻³ | 10⁻⁴ / 10⁻³ |
| cₓ, cᵧ / R | [0.33, 0.67] / [0.10, 0.20] | [0.33, 0.67] / [0.10, 0.20] |
| kᵢ/kₘ, Eᵢ/Eₘ | [1, 10] | [1, 10] |

* Given denotes the supplied R3 baseline configuration. Centers and radii are sampled uniformly, and material ratios are sampled log-uniformly. Iterations were increased tenfold to examine possible undertraining while retaining the main architecture and optimizer settings. Hardware and budget changed together; this is neither a controlled CPU–GPU comparison nor an isolated training-budget experiment.

![Figure 2. Nonoverlapping 100-iteration medians of recorded losses. Basis curves report query residuals without the diversity term.](../figures/training_EN.svg)

The run records 140,000 loss entries and approximately 75.2 minutes of training. Longer training did not ensure better generalization: the previous interface model’s OOD near-interface stress error increased from 6.714% in the earlier run to 13.869%, motivating structural changes.

## 2.4 Is extended training sufficient?

The previous Proposed model is compared before and after extending training on the same 16 inputs. Base and basis iterations were both increased tenfold, but improvement was not uniform across fields. Relative L2 errors against FEM show that better thermal predictions do not necessarily imply better mechanics or near-interface stress.

Table 4. Matched-input comparison before and after extended training

| Field | ID before (%) | ID after (%) | OOD before (%) | OOD after (%) |
| --- | --- | --- | --- | --- |
| Temperature | 0.795 | 0.774 | 4.265 | 3.915 |
| Heat flux | 3.376 | 3.246 | 8.956 | 8.589 |
| Displacement | 5.663 | 6.029 | 16.271 | 16.419 |
| Stress | 3.634 | 3.523 | 4.511 | 7.843 |
| Near flux | 4.608 | 4.215 | 13.603 | 12.380 |
| Near stress | 6.460 | 5.845 | 6.714 | 13.869 |

OOD15 near-interface stress increases from 6.714% to 13.869%. This directly shows that additional iterations alone did not remove the local discrepancy. Because device and training budget changed together, neither a GPU effect nor a unique cause of deterioration can be isolated. Decreasing training loss also does not guarantee monotonically decreasing FEM error.

Table 5. All four base models after extended training

| Set / model | T (%) | q (%) | u (%) | σ (%) | near q (%) | near σ (%) |
| --- | --- | --- | --- | --- | --- | --- |
| ID / low | 0.768 | 6.596 | 6.004 | 4.809 | 16.603 | 11.955 |
| ID / high | 0.421 | 5.622 | 3.206 | 4.603 | 14.294 | 12.454 |
| ID / lift | 0.781 | 4.122 | 5.963 | 3.977 | 8.038 | 8.402 |
| ID / proposed | 0.774 | 3.246 | 6.029 | 3.523 | 4.215 | 5.845 |
| OOD15 / low | 3.885 | 14.296 | 16.475 | 8.872 | 30.908 | 19.393 |
| OOD15 / high | 2.046 | 14.599 | 9.120 | 9.646 | 30.374 | 23.741 |
| OOD15 / lift | 3.823 | 13.704 | 16.256 | 9.586 | 29.938 | 22.701 |
| OOD15 / proposed | 3.915 | 8.589 | 16.419 | 7.843 | 12.380 | 13.869 |

The next experiment therefore changes the correction space. A acts locally near the interface, whereas B adds directions over the full domain. This design tests whether a global displacement bias can be reduced.

## 3 Comparison definitions and scope

The independent P1 FEM uses 384 angular, 48 inner-radial, and 96 outer-radial divisions, giving 111,356 triangular elements. A 192·24·48 calculation assesses mesh sensitivity. This is not a Cartesian 100 × 100 mesh. The 100 × 100 visualization grid is separate from the FEM comparison grid.

$$
e_g(\%)=100\sqrt{\frac{\sum_{e\in S}A_e\|\widehat{\mathbf y}_{g,e}-\mathbf y^{FEM}_{g,e}\|_2^2}{\sum_{e\in S}A_e\|\mathbf y^{FEM}_{g,e}\|_2^2}}
$$

Area-weighted relative L2 errors are evaluated at identical FEM element centroids. The stress group uses the Euclidean norm of (σxx, σyy, σxy); the near-interface region is |d| < 0.04. Elements with inconsistent circular/polygonal phase assignment are excluded. Among 51 inputs, 12 fresh shapes and the same shapes with both material ratios set to 15 form a separate holdout (seed 202612032). The record contains 351 evaluations and 14,040 direct pointwise component comparisons.

Table 6. Evaluation scope and comparison settings

| Item | Value |
| --- | --- |
| Inputs / evaluations | 51 / 351 |
| Fresh ID / OOD15 inputs | 12 / 12 |
| Fresh test seed | 202612032 |
| B and D correction seeds | 7, 17, 27 |
| Pointwise component comparisons | 14,040 |
| Near-interface region | |d| < 0.04 |

ID denotes fresh geometry and material inputs within the training range. OOD15 uses the same shapes with both material ratios set to 15. All models share the same metric and normalization. Component tables use the individual component in the numerator and the FEM norm of its field group in the denominator. Direct differences are dimensionless prediction-minus-FEM values.

Fields are compared on common color limits, separating spatial-pattern agreement from agreement in magnitude. Relative L2 error differs from the reduction 100(1 − eD/eB). Because averaging can conceal local interface differences, field maps, actual point substitutions, and transfer residuals are assessed together.

## 4 Two correction strategies

## 4.1 Global correction: results and interpretation

The first study uses the saved High model as a common base. A adds a local rank-4 interface correction; B combines local rank 4 with global rank 4; C additionally conditions the basis on geometry and material inputs. The global directions in B address displacement bias away from the interface. C allows these directions to depend explicitly on the center, radius, and logarithmic material ratios.

Table 7. Training conditions for the first modification

| Item | Value |
| --- | --- |
| Correction seeds | 7, 17, 27 |
| Iterations per physics | 3,000 |
| Checkpoint interval | 500 |
| Validation cases and points | 4 × 512 |
| Fresh test seed | 202612031 |
| Evaluation inputs | 51 |

![Figure 3. A, B, and C in the first study. Bars average the case means across correction seeds.](../figures/first_improvement_EN.svg)

From A to B, displacement error decreased by approximately 31.3% on fresh in-range cases and 23.0% on fresh out-of-range cases. Additional reductions from B to C were only about 1.5% and 2.4%. Because A→B changes both spatial support and basis dimension, this comparison does not isolate the effect of global support alone.

Relative to the previous interface model, C reduced fresh-ID displacement error from 4.81% to 1.67%, but increased near-interface stress error from 4.73% to 8.43%. On OOD cases, near-interface heat-flux error increased from 13.74% to 24.43%. Improved displacement alone therefore did not establish accurate derivative fields or constitutive consistency. The next modification jointly addresses primal-field energy and constitutive recovery.

The fresh set in this section differs from the fresh set used in the variational study. Improvements are not computed by linking averages across these sets. Subsequent comparisons use predictions reevaluated on identical inputs.

## 4.1.1 Architecture comparison and invariance check

Table 8. Fieldwise mean errors in the first correction study

| Set / model | T (%) | q (%) | u (%) | σ (%) | near q (%) | near σ (%) |
| --- | --- | --- | --- | --- | --- | --- |
| ID / A | 0.406 | 4.063 | 2.462 | 3.188 | 8.416 | 7.346 |
| ID / B | 0.512 | 4.454 | 1.692 | 3.564 | 9.240 | 8.471 |
| ID / C | 0.484 | 4.424 | 1.666 | 3.473 | 8.893 | 8.430 |
| OOD15 / A | 1.834 | 12.094 | 8.179 | 9.031 | 22.811 | 20.529 |
| OOD15 / B | 1.881 | 13.256 | 6.297 | 10.734 | 25.167 | 24.781 |
| OOD15 / C | 1.662 | 12.816 | 6.146 | 10.228 | 24.431 | 24.086 |

![Figure 4. Validation physics loss for A, B, and C. Means of three correction seeds recorded every 500 iterations; these are not FEM errors.](../figures/correction_validation_EN.svg)

Global directions improve displacement without ensuring better derivative fields. Additional conditioning in C likewise does not improve every metric. To examine physical independence, the conductivity ratio was fixed at 5 while the elastic ratio varied over 1, 5, 10, and 20. In one-way coupling this change should leave the thermal solution unchanged.

Table 9. Maximum thermal change when varying only elastic ratio

| Model | ΔT (%) | Δq (%) |
| --- | --- | --- |
| A | 0.000 | 0.000 |
| B | 0.000 | 0.000 |
| C | 0.174 | 0.229 |

A and B show zero change at recorded precision, whereas C changes by 0.174% in temperature and 0.229% in flux. This indicates an unnecessary input dependence in C, without establishing the cause of all its errors. The next step focuses on direct energy stationarity rather than further conditioning.

## 4.2 Computational formulation of variational correction

Modification D freezes B and sequentially enforces stationarity of the thermal and displacement energies. It is a linear Rayleigh–Ritz correction, distinct from retraining neural weights through a Deep Ritz objective [4]. The thermal energy and the elastic energy at fixed temperature are

$$
J_T(T)=\frac12\int_\Omega k|\nabla T|^2\,d\Omega
$$

$$
J_u(\mathbf u;T)=\frac12\int_\Omega\boldsymbol\varepsilon:\mathsf C:\boldsymbol\varepsilon\,d\Omega-\int_\Omega\beta T\nabla\cdot\mathbf u\,d\Omega
$$

$$
T_h=(1-x)+\alpha_T[T_B-(1-x)]+\sum_jc_j\phi_j,\quad \mathbf u_h=\alpha_u\mathbf u_B+\sum_jd_j\mathbf v_j
$$

Admissible trial functions satisfy the essential boundary conditions and preserve continuity of temperature and displacement. The space contains 64 global Legendre functions, 125 interface functions, and 24 circular harmonic functions, together with neural directions: 214 thermal and 427 mechanical coefficients. The amplitudes αT and αu are also determined from energy, without FEM targets.

$$
J(\mathbf c)=J_0+\mathbf c^{\mathsf T}\mathbf g+\frac12\mathbf c^{\mathsf T}\mathbf K\mathbf c,\qquad \frac{\partial J}{\partial\mathbf c}=0\ \Longrightarrow\ \mathbf K\mathbf c=-\mathbf g
$$

$$
K^T_{ij}=\int_\Omega k\nabla\Phi_i\cdot\nabla\Phi_j\,d\Omega,\quad g^T_i=\int_\Omega k\nabla T_B\cdot\nabla\Phi_i\,d\Omega
$$

The coefficient equation uses increments about B, so the final neural amplitude is 1 + cneural. Mechanical assembly uses engineering strain e = (εxx, εyy, 2εxy); the shear diagonal of the constitutive matrix is μ. After diagonal scaling, directions with relative eigenvalues below 10⁻¹¹ are removed.

$$
\mathbf q_h=-k\nabla T_h,\qquad\boldsymbol\sigma_h=\mathsf C:\boldsymbol\varepsilon(\mathbf u_h)-\beta T_h\mathbf I
$$

Constitutive recovery directly connects primal and derivative fields. Under exact integration and linear solution, the thermal energy difference equals half the squared energy-norm error, with Galerkin orthogonality in the trial space. This does not guarantee monotonic improvement in unweighted flux error or pointwise interface jumps; temperature approximation error also propagates into mechanics.

$$
\mathsf D=\begin{bmatrix}\lambda+2\mu&\lambda&0\\\lambda&\lambda+2\mu&0\\0&0&\mu\end{bmatrix}
$$

$$
K^u_{ij}=\int_\Omega\mathbf e_i^{\mathsf T}\mathsf D\mathbf e_j\,d\Omega,\quad g^u_i=\int_\Omega\mathbf e_i^{\mathsf T}(\mathsf D\mathbf e_B-\beta T_h[1,1,0]^{\mathsf T})\,d\Omega
$$

$$
J_T(T_h)-J_T(T_*)=\frac12\int_\Omega k|\nabla(T_h-T_*)|^2\,d\Omega
$$

The last identity follows by expanding the energy: the cross term vanishes through weak equilibrium of the exact solution T*, namely ∫ k∇T*·∇v = 0 for admissible variations. Applying the same stationarity condition to the correction space yields Galerkin orthogonality. Numerical quadrature and spectral truncation make this property approximate in the implementation.

## 5 Comparison of PINO and FEM results

## 5.1 Results within the training range

The previous model, B, C, D, and the no-neural variational solver are evaluated on 12 fresh ID inputs against the same FEM reference. The figure compares the main field groups; the following table reports all groups and near-interface metrics.

![Figure 5. Mean errors on fresh in-range inputs. Error bars denote variation across correction seeds.](../figures/fresh_ID_EN.svg)

Table 10. Relative L2 error against FEM on identical inputs

| Field | Previous (%) | B (%) | C (%) | D (%) | Ritz only (%) |
| --- | --- | --- | --- | --- | --- |
| Temperature | 0.985 | 0.649 ± 0.129 | 0.687 | 0.033 ± 0.001 | 0.038 |
| Heat flux | 4.205 | 5.026 ± 0.191 | 4.731 | 0.871 ± 0.020 | 1.022 |
| Displacement | 4.755 | 2.156 ± 0.059 | 2.016 | 0.205 ± 0.000 | 0.236 |
| Stress | 3.082 | 3.899 ± 0.054 | 3.748 | 0.744 ± 0.004 | 0.893 |
| Near flux | 6.155 | 10.218 ± 0.258 | 9.687 | 0.962 ± 0.007 | 0.978 |
| Near stress | 5.561 | 9.146 ± 0.086 | 8.968 | 1.197 ± 0.024 | 1.384 |

For B and D, ± denotes the standard deviation of case means across correction seeds 7, 17, and 27. Previous and C use seed 7; Ritz only is deterministic. These are not three independent FNO base-model trainings or confidence intervals.

D reduces heat-flux, displacement, and stress errors relative to B by 82.7%, 90.5%, and 80.9%, respectively. The comparison evaluates energy optimization and constitutive recovery together, rather than isolating a single causal change.

## 5.2 Material extrapolation and component comparisons

OOD15 sets both conductivity and elastic-modulus ratios to 15 while retaining the fresh-ID shapes. This permits material extrapolation to be assessed on matched geometries. All models in the following table are reevaluated on this latest common test set.

Table 11. Relative L2 error against FEM on identical inputs

| Field | Previous (%) | B (%) | C (%) | D (%) | Ritz only (%) |
| --- | --- | --- | --- | --- | --- |
| Temperature | 3.119 | 2.092 ± 0.352 | 2.424 | 0.078 ± 0.002 | 0.087 |
| Heat flux | 9.183 | 13.451 ± 0.665 | 12.509 | 2.836 ± 0.059 | 3.246 |
| Displacement | 12.911 | 5.387 ± 0.082 | 7.189 | 0.443 ± 0.000 | 0.477 |
| Stress | 6.922 | 10.649 ± 0.212 | 10.006 | 1.992 ± 0.010 | 2.463 |
| Near flux | 15.302 | 25.148 ± 1.070 | 24.388 | 2.713 ± 0.011 | 2.693 |
| Near stress | 13.768 | 24.593 ± 0.378 | 23.751 | 3.355 ± 0.064 | 3.670 |

Relative to B, D reduces heat-flux and stress errors by 78.9% and 81.3%, and near-interface heat-flux and stress errors by 89.2% and 86.4%. Reduction is defined as 100(1 − eD/eB), so positive values indicate improvement; this quantity differs from the relative error itself.

Table 12. Group-normalized errors of all eight output components

| Component | ID B (%) | ID D (%) | OOD B (%) | OOD D (%) |
| --- | --- | --- | --- | --- |
| T | 0.649 | 0.033 | 2.092 | 0.078 |
| qx | 4.489 | 0.663 | 12.135 | 2.182 |
| qy | 2.242 | 0.562 | 5.749 | 1.792 |
| ux | 1.543 | 0.155 | 3.851 | 0.329 |
| uy | 1.448 | 0.127 | 3.682 | 0.285 |
| sxx | 2.585 | 0.542 | 7.265 | 1.409 |
| syy | 2.618 | 0.442 | 7.083 | 1.234 |
| sxy | 1.262 | 0.234 | 3.181 | 0.607 |

Each component metric uses only that component in the numerator and the norm of its field group in the denominator. For example, both qx and qy are normalized by the heat-flux vector norm. This avoids division by a nearly vanishing transverse component while reporting all eight outputs under a fixed definition.

Reduced mean error does not establish a general guarantee for unevaluated geometries. The evidence is limited to one circular inclusion, the stated position and radius ranges, and selected explicit extensions. Multiple inclusions, noncircular interfaces, and alternative boundary conditions require separate validation.

## 5.2.1 Does the mean gain hold for individual cases?

![Figure 6. Paired B–D comparison on 24 fresh inputs. Each point is a case mean over three correction seeds; points below the diagonal favor D.](../figures/paired_cases_EN.svg)

Table 13. Per-case wins and distribution of D errors

| Field | Wins | Median (%) | Maximum (%) |
| --- | --- | --- | --- |
| Temperature | 24/24 | 0.042 | 0.140 |
| Heat flux | 24/24 | 1.502 | 4.546 |
| Displacement | 24/24 | 0.322 | 0.817 |
| Stress | 24/24 | 1.345 | 2.940 |
| Near flux | 24/24 | 1.714 | 3.985 |
| Near stress | 24/24 | 2.262 | 5.746 |

D improves the principal field metrics on all 24 cases. Nevertheless, the largest near-stress error remains 5.746% (fresh_OOD15_008), while the largest flux error, 4.546%, occurs in a different case (fresh_OOD15_003). Neither one field map nor a global mean represents accuracy for every input. These 24 cases are not counted as 72 independent inputs.

## 5.3 Full fields: temperature, heat flux, and horizontal displacement

The field example is the prespecified first fresh OOD case, fresh_OOD15_000, with (cx, cy, R, kᵢ/kₘ, Eᵢ/Eₘ) = (0.5067, 0.6545, 0.1699, 15.0000, 15.0000). B and D use seed 7. Every row for a given component shares the FEM color limits.

![Figure 7. Fields from FEM, B, and D. Values are dimensionless; colorbar extensions indicate values outside the displayed range.](../figures/fields_part1.svg)

Table 14. Group-normalized component errors for the plotted case

| Component | B (%) | D (%) |
| --- | --- | --- |
| T | 1.385 | 0.036 |
| qx | 12.488 | 1.141 |
| qy | 6.192 | 0.724 |
| ux | 4.330 | 0.226 |

D alleviates the excessive near-interface heat-flux variation and global displacement bias visible in B. Small visual temperature differences can produce larger differences in heat flux because differentiation is involved; field appearance must therefore be interpreted together with quantitative metrics.

## 5.4 Full fields: vertical displacement and stress

The field example is the prespecified first fresh OOD case, fresh_OOD15_000, with (cx, cy, R, kᵢ/kₘ, Eᵢ/Eₘ) = (0.5067, 0.6545, 0.1699, 15.0000, 15.0000). B and D use seed 7. Every row for a given component shares the FEM color limits.

![Figure 8. Fields from FEM, B, and D. Values are dimensionless; colorbar extensions indicate values outside the displayed range.](../figures/fields_part2.svg)

Table 15. Group-normalized component errors for the plotted case

| Component | B (%) | D (%) |
| --- | --- | --- |
| uy | 3.879 | 0.336 |
| sxx | 7.627 | 1.332 |
| syy | 7.275 | 1.643 |
| sxy | 3.556 | 0.588 |

The principal stress patterns of D are closer to FEM, but local interface transfer is not pointwise exact. Since σxy is smaller than the normal stresses, its group-normalized metric should be considered together with signed field differences.

## 5.5 Direct differences and pointwise substitution

The maps show dimensionless prediction-minus-FEM differences. B and D share a symmetric range determined by the maximum absolute difference over all displayed values. No percentile clipping is applied.

![Figure 9. Signed differences in qx and σxx. Color limits are shared within each component.](../figures/signed_differences.svg)

Table 16. Substitution at (x, y) = (0.17, 0.23) in the same case

| Component | FEM | B | D | D − FEM |
| --- | --- | --- | --- | --- |
| T | 0.81905 | 0.82982 | 0.81912 | 0.00006 |
| qx | 1.04967 | 0.98930 | 1.04666 | -0.00301 |
| qy | 0.05063 | 0.04159 | 0.05102 | 0.00039 |
| ux | 0.09085 | 0.08755 | 0.09076 | -0.00009 |
| uy | -0.01337 | -0.02047 | -0.01345 | -0.00008 |
| sxx | -1.04647 | -1.01229 | -1.04665 | -0.00018 |
| syy | -1.40375 | -1.35400 | -1.40332 | 0.00043 |
| sxy | -0.02249 | -0.01558 | -0.02472 | -0.00223 |

This single-location example exposes the actual field values and difference magnitudes; it does not replace whole-domain metrics. All 14,040 point–model–component comparisons remain available in point_values.csv.

## 5.6 Extension across position, radius, and material ratios

These 11 direct tests vary position, size, and material properties. B and D receive identical inputs and are compared with the same FEM solution (seed 7). Inputs are ordered as (cₓ, cᵧ, R, kᵢ/kₘ, Eᵢ/Eₘ); all are dimensionless. Position or material extrapolation should not be interpreted as validation across unrestricted geometry families.

Table 17. Extension inputs and matched-case comparisons

| Case | Input | B q (%) | D q (%) | B σ (%) | D σ (%) |
| --- | --- | --- | --- | --- | --- |
| E01 | 0.5 / 0.5 / 0.15 / 1 / 1 | 0.291 | 0.000 | 0.352 | 0.174 |
| E02 | 0.5 / 0.5 / 0.15 / 5 / 5 | 7.201 | 0.624 | 5.573 | 0.703 |
| E03 | 0.4 / 0.6 / 0.15 / 5 / 5 | 7.002 | 0.926 | 5.887 | 0.767 |
| E04 | 0.24 / 0.5 / 0.15 / 5 / 5 | 6.711 | 1.847 | 5.794 | 0.992 |
| E05 | 0.76 / 0.5 / 0.15 / 5 / 5 | 6.624 | 1.912 | 5.305 | 1.522 |
| E06 | 0.5 / 0.5 / 0.12 / 5 / 5 | 8.541 | 0.493 | 5.983 | 0.709 |
| E07 | 0.5 / 0.5 / 0.25 / 5 / 5 | 7.555 | 1.024 | 5.891 | 1.389 |
| E08 | 0.5 / 0.5 / 0.15 / 8 / 5 | 10.157 | 0.867 | 5.441 | 0.738 |
| E09 | 0.5 / 0.5 / 0.15 / 20 / 5 | 16.472 | 1.584 | 5.463 | 0.782 |
| E10 | 0.5 / 0.5 / 0.15 / 5 / 20 | 7.262 | 0.624 | 13.449 | 1.430 |
| E11 | 0.5 / 0.5 / 0.15 / 0.3 / 5 | 5.007 | 0.371 | 6.592 | 0.836 |

E01 is homogeneous; E02 is the anchor; E03 changes position within range; E04–E05 extrapolate position left and right; E06 uses a smaller radius; and E07 extrapolates to a larger radius. E08 changes conductivity within range; E09–E11 respectively test high conductivity, high stiffness, and low conductivity.

For the homogeneous case, D has a very small flux error of approximately 0.000124%, while stress error is 0.174%. Error levels across different fields should not be treated as equivalent. A displayed value of 0.000 at three decimals is not an exact zero. Inputs and all six metrics for every case are provided in all_case_summary.csv.

## 6 Neural contribution and computational cost

The no-neural control uses the same analytic trial functions while removing only the neural directions, leaving 213 thermal and 426 mechanical coefficients. On fresh OOD inputs, D lowers heat-flux and stress errors relative to this control by 12.6% and 19.1%, but raises near-interface heat-flux error from 2.693% to 2.713%, approximately 0.8%. The incremental neural benefit is therefore metric-dependent.

Table 18. Additional time per input

| Model | Setup (s) | Field evaluation (s) |
| --- | --- | --- |
| B | 0.097 | 0.356 |
| D | 1.405 | 6.327 |
| Ritz only | 0.406 | 1.935 |

Times are recorded means over the 24 fresh inputs on a CPU with two threads, excluding initial weight loading and the reference FEM solve. D setup includes B coefficient fitting. Field evaluation computes eight components at the same FEM centroids. These are measurements from the saved run, not repeated benchmarks or a new timing campaign after the subsequent audit.

Table 19. Maximum transfer and boundary residuals on fresh inputs

| Model | |jump qₙ| | |jump traction| | |qᵧ outer| | |σxy outer| |
| --- | --- | --- | --- | --- |
| B | 3.278e-07 | 3.576e-07 | 0 | 0 |
| D | 0.7941 | 0.7359 | 0.07045 | 0.03317 |
| Ritz only | 0.7874 | 0.7389 | 0.08938 | 0.03685 |

Table 19 reports dimensionless absolute values, not percentages. B explicitly enforces normal transfer conditions, whereas D strongly retains primal continuity and essential boundary conditions and treats the remaining conditions weakly. Pointwise normal-flux and traction jumps can therefore remain despite lower mean FEM errors. This is a substantive trade-off of the method.

Final neural amplitudes are generally around 0.05–0.15, indicating that the variational calculation downweights the prior prediction. Much of the large gain comes from the explicit trial space and constitutive recovery. No additional neural training is required, but the original training cost remains, and the present results do not demonstrate faster inference.

## 6.1 Which elements of the variational space contribute?

Quadrature resolution, basis size, and interface enrichment were varied on two development cases to examine the mechanism of variational correction. This is not retuning on the fresh test set, and two cases cannot establish a generally optimal basis.

Table 20. Variational-setting sensitivity on two development cases

| Case / setting | q (%) | u (%) | σ (%) | near q (%) | near σ (%) |
| --- | --- | --- | --- | --- | --- |
| ID_000 / main | 0.091 | 0.392 | 1.687 | 0.116 | 2.382 |
| ID_000 / quadrature_refined | 0.091 | 0.392 | 1.687 | 0.116 | 2.382 |
| ID_000 / larger_trial_space | 0.040 | 0.114 | 1.100 | 0.068 | 2.444 |
| ID_000 / without_interface_enrichment | 0.444 | 2.232 | 9.992 | 0.901 | 17.963 |
| OOD15_000 / main | 2.541 | 0.429 | 2.401 | 3.206 | 3.962 |
| OOD15_000 / quadrature_refined | 2.541 | 0.429 | 2.401 | 3.206 | 3.962 |
| OOD15_000 / larger_trial_space | 1.858 | 0.137 | 1.679 | 3.428 | 4.032 |
| OOD15_000 / without_interface_enrichment | 18.679 | 4.092 | 17.486 | 27.203 | 32.357 |

Removing interface enrichment raises near-stress error from 3.962% to 32.357% on the OOD development case. Enlarging the basis decreases global stress error but slightly increases near-stress error to 4.032%. A larger space therefore does not guarantee better interface accuracy. Agreement at displayed precision under refined quadrature supports integration stability on these two cases; it is not proof of convergence to the exact FEM solution.

Table 21. Coefficients of the frozen neural directions in D

| Set / coefficient | Mean | Minimum | Maximum |
| --- | --- | --- | --- |
| ID / alpha_T | 0.098 | 0.041 | 0.213 |
| ID / alpha_u | 0.129 | 0.050 | 0.325 |
| OOD15 / alpha_T | 0.064 | 0.021 | 0.105 |
| OOD15 / alpha_u | 0.074 | 0.042 | 0.109 |

These coefficients are dimensionless, not percentages of explained response or contribution, because they depend on trial-function scaling and correlations. The substantive neural contribution is assessed by the matched no-neural control. A large B-to-D improvement must not be attributed to improved neural weights.

## 7 Discussion: FEM sensitivity and methodological limits

Table 22. Mean differences between coarse and reference FEM solutions

| Field | ID (%) | OOD15 (%) |
| --- | --- | --- |
| Temperature | 0.001 | 0.003 |
| Heat flux | 0.383 | 0.712 |
| Displacement | 0.043 | 0.049 |
| Stress | 0.630 | 0.738 |
| Near flux | 0.824 | 1.426 |
| Near stress | 0.859 | 1.359 |

The coarse–fine difference measures reference sensitivity; it is neither an upper bound on the true error nor a statistical confidence interval. Small differences between D and the no-neural control may be comparable to this sensitivity. The current evidence therefore does not establish a precise incremental neural gain in every metric.

Quadrature splits the inner and outer phases, interface-enrichment support boundaries, and square-corner directions, using 32 Gauss points per angular sector and 20 per radial segment. The trial space was selected to represent derivative changes near the interface while controlling numerical conditioning. Eight additional sensitivity calculations on two earlier development cases preserved the reported results under refined quadrature. Removing interface enrichment degraded performance, while enlarging the space did not improve every near-interface metric.

## 8 Conclusions

The first modification reduced global displacement bias without consistently improving flux or stress. Variational correction combined constitutive consistency with global energy stationarity and substantially reduced mean errors on fresh inputs. This accuracy required additional physical computation and weak enforcement of transfer conditions, and must be interpreted alongside the strong no-neural control.

Further work should examine constrained trial spaces or mixed variational formulations that preserve interface transfer more directly. Trial-space compression and adaptive quadrature may reduce online cost. The neural contribution should be assessed against controls at matched accuracy and computational budgets. Independent base-model seeds, finer FEM verification, noncircular interfaces, and new boundary conditions are priorities for extending the current conclusions.

Overall, the project quantifies PINO limitations within a defined verification scope and distinguishes the benefits and costs of variational correction. It does not establish exact reproduction of every field or every problem in the motivating paper. This distinction connects the course principles of nondimensionalization and variation to the experimental evidence.

## References

[1] Harandi, A., Moeineddin, A., Kaliske, M., Reese, S., and Rezaei, S. Mixed formulation of physics-informed neural networks for thermo-mechanically coupled systems and heterogeneous domains. International Journal for Numerical Methods in Engineering, online 2023. https://doi.org/10.1002/nme.7388

[2] Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., and Anandkumar, A. Fourier Neural Operator for Parametric Partial Differential Equations. ICLR, 2021. https://openreview.net/forum?id=c8P9NQVtmnO

[3] Li, Z., et al. Physics-Informed Neural Operator for Learning Partial Differential Equations. arXiv:2111.03794, 2021. https://arxiv.org/abs/2111.03794

[4] E, W., and Yu, B. The Deep Ritz Method. arXiv:1710.00211, 2017. https://arxiv.org/abs/1710.00211

[5] MAS560. Course syllabus, 2026 Fall, version 10, pp. 3–4 and 6. Course handout supplied for this project.

[6] AM_Project_PINO. Implementation and experimental records, evidence revision 2ebb0b9. https://github.com/JIN9811/AM_Project_PINO/tree/2ebb0b994ea0d8f168766963ad2e43c10ff87b52

## Appendix Reproduction and figure editing

All reported values and figures originate from the repository’s saved results. Publication-data preparation does not retrain or reevaluate the models. Tables are computed from summary_by_seed.csv and per_case.csv; direct point comparisons are retained in point_values.csv. Report equations are stored as editable Word OMML equations.

Table A1. Supplied materials and editing routes

| Material | Location |
| --- | --- |
| Experimental evidence | results/variational_ritz/ |
| Reports and slides | deliverables/reports/; deliverables/slides/ |
| Vector figures and previews | deliverables/figures/ |
| Comparison and field CSVs | deliverables/data/ |
| Publication source | scripts/publication/ |
| Reproduction notebook | notebooks/Variational_Ritz_PINO.ipynb |

Quantitative presentation charts use native PowerPoint objects with embedded workbooks, allowing values, legends, and axes to be edited. Spatial fields are supplied as SVG paths and text. Changes to color limits or resolution can be regenerated from the CSV/NPZ data and plotting script. Common color limits must be maintained across compared models.

The presentation and report share evidence.json. Full numerical reproduction and environment instructions are documented in the repository’s REPRODUCING guide. The supplied course syllabus and the original paper PDFs are not redistributed in the public repository.
