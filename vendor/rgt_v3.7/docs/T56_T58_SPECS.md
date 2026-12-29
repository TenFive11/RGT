# Tier 5.6 + regulator SPECS - UNEXECUTED build sheets (per proven BF6_SPEC pattern)
## Tier 5.6: two-vertex CW refinement (position-dependent modular law)
Extend euler_anomaly.py finite-CW PSM: refine each 2-cell into two vertices
(barycentric on edges), giving vertex-LOCAL Delta contributions Delta_v S =
kappa_v * M with kappa_v summing to -chi(Sigma). Tests: (1) refinement
invariance: total anomaly unchanged under one refinement step on S2/T2/genus2;
(2) locality: per-vertex kappa_v = signed local cell count (1 - n_e(v)/2 +
n_f(v)/k pattern -- machine decides exact weights via the Euler-residue
solver, columns = per-vertex weight unknowns); (3) torus: every kappa_v = 0
configuration exists (flat refinement); (4) convergence: two successive
refinements agree => position-dependent law = jet answer in the limit.
Reuse: euler_anomaly CW data structures, make_euler, Gauss solve.
## Regulator on shifted_symp: trace weighting in (w_Xb, w_cB, w_Ae)-space
Goal: derive (not posit) the weights of regularized_delta from a mode cutoff.
Implement heat-kernel-graded Laplacian Delta_s = sum_fam exp(-s*lambda_fam)
Delta_fam with lambda_fam = ghost-degree-graded eigenvalue surrogate (exact
rational in s via truncated exp to fixed order N -- keep exact: use
(1 - s*lam + s^2 lam^2/2 ... ) rational truncation). Tests: (1) s=0 recovers
flat (1,1,1) kernel-plane => Delta S = 0; (2) ds-derivative at s=0 gives
weight direction (lam_Xb, lam_cB, lam_Ae) => exposure coefficient
(lam_Xb + lam_cB - 2 lam_Ae) M via the certified exposure formula; (3) the
GENUINE trace weighting = AKSZ degree spectrum lam = (gh+1)-graded: machine
checks which grading reproduces -chi normalization from euler_anomaly;
(4) unimodular immunity for all s. Reuse: regularized_delta weighted
Laplacian, qme _ratio, euler_anomaly chi values as cross-check oracle.
