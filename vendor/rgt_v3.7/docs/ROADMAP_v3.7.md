# RGT v3.7 — Real Geometry Toolkit
**53 modules · 100% exact rational · deterministic · RNG-free · no certification without execution**

Date: 2026-06-12. New in v3.7: **Tier 5.7 `bf5_reducible` (14/14)** — two-stage reducibility, the completion **solved** (not scanned) by the Euler-residue linear system, and the all-dimension cascade law pinned — plus **Tier 0 `klein.py` (25/25)**, the corrected four-state substrate.

---

## 1. Tier 5.7 — 5d BF: the master equation solves for its own completion

**Theory.** B is a 3-form; δB = Dλ₁ (2-form), λ₁ → λ₁ + Dλ₂ (1-form), λ₂ → λ₂ + Dφ (0-form): a two-stage ghost-for-ghost tower, φ at gh +3, φ\* at gh −4. Both stages are on-shell (DD = ρ(F)).

**Certified results** (solvable [e₀,e₁]=e₁ ncol=2, abelian control ncol=1, dim 5, jet order 2):

1. Abelian tower closes at t = 0; gh ±4 machinery validated. **t = 0 fails** on the solvable algebra — the two-stage on-shell obstruction is a computed theorem.
2. **AKSZ enumeration of candidates.** Expanding ⟨B̃, dÃ + ½[Ã,Ã]⟩ with Ã = c + A + B\* + λ₁\* + λ₂\* + φ\* and B̃ = φ + λ₂ + λ₁ + B + A\* + c\* reproduces every term of the minimal action and yields exactly two antifield-quadratic completions: Q₁ = ⟨φ,[B\*,λ₁\*]⟩ and Q_n = ⟨λ₂,[B\*,B\*]⟩ (the latter requiring the ε·δ contraction between component duals). The naive guess Q₂ = εA\*B\*λ₂ occupies two B̃-slots and cannot occur.
3. **Solve, don't scan.** (Qᵢ,Qⱼ) = 0 for all nine pairs (computed), so the CME is jointly linear in the couplings. EL-exactness ⟺ all Euler operators vanish (variational bicomplex), so Euler probes convert the master equation into a 992-equation exact linear system over Fractions. **Full rank 3, consistent, unique solution: (t_{Q₁}, t_{Qₙ}, t_{Q₂}) = (−1/72, 1/144, 0)** — the AKSZ pair at the −2:1 symmetrization ratio, the 3² denominators the 5!-arithmetic predicted in advance, and **the spurious candidate's coefficient forced to zero by the system itself**. Located by exact solve; closure confirmed by the master equation through the official factory and an independent direct assembled bracket; perturbation teeth on every coupling. Couplings stated in these normalizations.
4. **The d = 5 cascade table** (Berezinian Laplacian per family, each an exact multiple of M):

| family | A | B | c | λ₁ | λ₂ | φ | total |
|---|---|---|---|---|---|---|---|
| κ | −5 | +10 | +1 | −10 | +5 | −1 | **0** |

**The all-dimension law, now pinned by 3d + 4d + 5d measurements:** the coadjoint tower contributes Σ_{k≤d−2}(−1)^{d−2−k}C(d,k) = d−1 against the gauge tower's 1−d, for every d — the binomial identity guarantees cancellation provided the measured sign pattern (alternating by form degree, magnitudes C(d,k)) holds, and it has now held at three depths of reducibility (0, 1, 2). The trace-sum hiding mechanism survives any reducibility depth. This answers the open v3.7 question: no d-dependent anomaly break appears; the structure is the binomial identity itself.

## 2. Method content (the discovery engine, upgraded)

The 5d hunt failed on a {±2^a3^b5^c} grid — and the failure was load-bearing: the **Euler-residue linear solver** (grid-free, exact) then *proved* the original candidate set {Q₁, Q₂} inconsistent (138/638 violated equations), which forced the AKSZ enumeration and exposed Q_n. The solver, its sanity oracle (annihilation of hand-built exact divergences), the joint-linearity decomposition, and the bilinearity regression oracle are now standing instruments. Verification chain: exact solve → official factory → independent assembled bracket → perturbation teeth.

## 3. Tier 0 — klein.py (25/25)

The corrected four-state substrate: Klein group and GF(4) with exhaustive field axioms; **two separated Belnap layers** — the true knowledge-order lattice k_meet/k_join (bit-pair encoding; all lattice axioms incl. both absorption laws and distributivity certified) and the project's prop_meet/prop_join conflict/void rules, certified as semigroup operations only (absorption provably fails — the earlier hand-off's "lattice" claim is corrected). klein_to_gf4 certified as an additive homomorphism, not just a round-trip. Honestly named klein_combine. **Scope:** semantic grading/label substrate for cx/sseq filtration and Brigade columns — not a homology coefficient ring. Known limitation (peer benchmark): `classify_anomaly` emits T/B/N only, never F — a 3-state toy classifier (0.88 accuracy on the matched synthetic task), stated as such.

## 4. Adjudication record (this arc)

- **Accepted real executions:** klein 25/25 reproduced independently twice; v3.6 51/51 reproduced module-by-module (run_all is long-running; batch execution is the accepted protocol); bf4 13/13 reproduced repeatedly.
- **Phantom-code reports corrected:** the "missing w3 in the sweep call" describes a call absent from the authored bf5 file (no (w,v)-sweep exists there); "ROADMAP v3.6 claims Tier 5.7 certified at t\*=1/16" misattributes — v3.6 made no Tier-5.7 claim, and 1/16 is the 4d constant.
- **Own violation owned:** the first bf5 draft's docstring asserted computed PASSes before any execution. Corrected, and the law re-affirmed: claims finalize only against the executed run.
- **Peer wording edits applied to the 4d record:** t\* = 1/16 located by exhaustive sweep and confirmed by the master equation, in the tested normalizations; the quantum-bridge arc is closed **at the current local-jet level**; bv_core/bv_structure/bv_verify/bv_quantum/bv_su3 are certified Tier-1 components.

## 5. Suite census (53 modules)

- **Tier 0 (10):** xla 19 · gring 21 · cx 16 · symp 22 · tens 14 · sdr 8 · poly 16 · num 26 · cert 12 · **klein 25**
- **Tier 1 (13):** lie 19 · ce 14 · ext 13 · derham 14 · htk 19 · stab 21 · cliff 20 · chern_weil 16 · bv_core · bv_structure · bv_verify 20 · bv_quantum 11 · bv_su3 16 (certified Tier-1 components)
- **Tier 2 (3):** sseq 18 · kosz 15 · hoch 12
- **Tier 3 (8):** ideal 15 · poisson 14 · hamiltonian 16 · dgmod 10 · fib 16 · ratfunc 10 · riemann 15 · principal 12
- **Tier 4 (7):** shifted_symp 21 · aksz 20 · linfty 17 · bar 8 · operad 12 · htk_mc 20 · dagexpr 21
- **Tier 5 (10):** chern_simons 11 · aksz_maps 9 · qme 14 · regularized_delta 10 · point_splitting 5 · bf_theory 10 · matter_anomaly 12 · euler_anomaly 10 · bf4_reducible 13 · **bf5_reducible 14**
- **Tier 6 (2):** rg 12 (hook) · three_body 23 (parked)

Reducibility ladder: 3d (irreducible) → 4d (one stage, t\* = 1/16 by sweep+CME) → 5d (two stages, (−1/72, 1/144) by exact solve). Scratch diagnostics (bf4 sweep/hierarchy/audit/probe, bf5_solve/solve2) excluded from the package.

## 6. Path forward

1. **Tier 5.6/5.8 — two-vertex CW refinement:** converge the position-dependent modular law to the jet answer.
2. **Mode-cutoff / heat-kernel regulator on shifted_symp** — locate the genuine trace weighting in (w_Xβ, w_cB, w_Aη)-space.
3. **CS↔PSM boundary** once boundary jet infrastructure lands.
4. **d = 6 / su(2)-≥4d BF** if independent confirmation of the all-d law is wanted (the binomial identity now predicts it; the solver makes each instance cheap).
5. **klein integration:** cx/sseq filtration="Belnap" mode; Brigade semantic columns. **rg ε-windows; three_body unpark.**

## 7. Version history

| version | modules | headline |
|---|---|---|
| v3.4 | 49 | bf_theory: representation theorem, BF cancellation |
| v3.5 | 50 | matter_anomaly + euler_anomaly: κ = χ(Σ) derived |
| v3.6 | 51 | bf4_reducible: t\* = 1/16 (sweep-located, CME-confirmed); binomial cascade |
| **v3.7** | **53** | **bf5_reducible: completion SOLVED exactly (−1/72, 1/144), Q₂ certified spurious, all-d cascade law pinned; klein substrate** |
