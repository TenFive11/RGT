#!/usr/bin/env python3
from __future__ import annotations
"""chern_simons.py - TIER-5: Chern-Simons as a BV theory on 3d jets (exact, over Q).
=========================================================================
The first theory built on the dimension-general gauge BV factory
(bv_core.build_gauge_bv): SO(3)/su(2) Chern-Simons on a 3-dimensional base,

    S_CS = int eps^{mu nu rho} [ (1/2) A^a_mu d_nu A^a_rho
                                + (1/6) f_{abc} A^a_mu A^b_nu A^c_rho ],
    S    = S_CS + int A*^mu_a (D_mu c)^a + (1/2) int c*_a f^a_{bc} c^b c^c,

with the SAME ghost sector as Yang-Mills (gauge structure is theory-independent
-- reused from the factory, not rebuilt).  In d=3 with gauge group su(2) the
spacetime epsilon and the color structure constants are the SAME tensor eps3.

WHAT IS PROVED (each a computed PASS on the jet ring):
  * CLASSICAL MASTER EQUATION  (S,S) = 0  EL-exactly, at max_order 2 AND 3
    (truncation-window stability) -- Chern-Simons is a consistent BV theory;
  * the ghost sector alone closes: (S_gh, S_gh) = 0 EL-exactly in d=3;
  * EOM ORACLE: the variational derivative of S_CS equals the INDEPENDENTLY
    built (1/2) eps^{mu nu rho} F^a_{nu rho} for all 9 components -- the
    equations of motion are FLATNESS, F = 0 (eps-contraction is invertible
    in d=3: each mu pairs with a unique (nu, rho));
  * LEVEL FREEDOM: lambda * S_CS + S_gh satisfies the CME for ANY level lambda
    (classically the level is free; its quantization is a global/topological
    statement about large gauge transformations, invisible to -- and honestly
    out of scope for -- local jet calculus);
  * TEETH: the RATIO is forced.  Cubic coefficient 1/4 instead of 1/6, or
    kinetic 1 instead of 1/2, each BREAKS the CME: gauge invariance locks
    kinetic : cubic = 3 : 1.  The failures are detected, not assumed;
  * QUANTUM MASTER EQUATION: Delta S = 0 identically (su(2) is traceless),
    so (S,S) = 0 and Delta S = 0 give the QME  (S,S) - 2 i hbar Delta S = 0
    exactly, to all orders in hbar;
  * cross-module normalization: the Killing-lowered structure constants used
    by aksz.cs_target satisfy f_{abc} = -2 eps3(a,b,c) on the nose (computed
    from lie.su2().killing_form()) -- the AKSZ target g[1] and this jet-space
    theory carry the same cubic tensor, as the AKSZ correspondence demands.

Depends on bv_core (build_gauge_bv), lie.  Run `python3 chern_simons.py`.
"""

from fractions import Fraction
from typing import Dict, List

from bv_core import (build_gauge_bv, eps3, CorrectBVBracket, CohomologicalFactory,
                     LocalFunctional, OddSymplecticPairing, BerezinianBVLaplacian,
                     VariationalDerivative)
import lie as liemod

F = Fraction
NCOL = 3            # su(2)/so(3)
DIM = 3             # Chern-Simons lives in three dimensions


# ---------------------------------------------------------------------------
# the Chern-Simons density on the jet ring of build_gauge_bv(3)
# ---------------------------------------------------------------------------
def cs_density(ring, bA, ca, kin=F(1, 2), cub=F(1, 6)):
    """eps^{mu nu rho} [ kin * A^a_mu d_nu A^a_rho + cub * f_{abc} A A A ]."""
    S = ring.zero()
    for mu in range(DIM):
        for nu in range(DIM):
            for rho in range(DIM):
                e = eps3(mu, nu, rho)
                if not e:
                    continue
                for a in range(NCOL):
                    S += (ring.var(bA.get(ca(a, mu)))
                          * ring.var(bA.get(ca(a, rho), (nu,)))).scale(kin * e)
                for a in range(NCOL):
                    for b in range(NCOL):
                        for c in range(NCOL):
                            f = eps3(a, b, c)
                            if f:
                                S += (ring.var(bA.get(ca(a, mu)))
                                      * ring.var(bA.get(ca(b, nu)))
                                      * ring.var(bA.get(ca(c, rho)))).scale(cub * e * f)
    return S


def curvature(ring, bA, ca, a, nu, rho):
    """F^a_{nu rho} = d_nu A^a_rho - d_rho A^a_nu + f^a_{bc} A^b_nu A^c_rho,
    built INDEPENDENTLY of any variational machinery (the oracle side)."""
    Fa = ring.var(bA.get(ca(a, rho), (nu,))) - ring.var(bA.get(ca(a, nu), (rho,)))
    for b in range(NCOL):
        for c in range(NCOL):
            f = eps3(a, b, c)
            if f:
                Fa += (ring.var(bA.get(ca(b, nu))) * ring.var(bA.get(ca(c, rho)))).scale(f)
    return Fa


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("chern_simons.py  -  TIER-5: Chern-Simons BV theory on 3d jets")
    print("=" * 84)

    print("\n--- build on the dimension-general factory (max_order = 2) ---")
    ring, bundles, D, _Sym, Sgh, pairs, ca = build_gauge_bv(DIM, NCOL, 2)
    bA = bundles["A"]
    bvc = CorrectBVBracket(pairs, bundles, D)
    fac = CohomologicalFactory(bundles, D, pairs)
    Scs = cs_density(ring, bA, ca)
    S = LocalFunctional(Scs + Sgh.density)
    T("S_CS is even with no antifields; the ghost sector is reused from the factory",
      Scs.parity() == 0)

    print("\n--- the master equations ---")
    T("ghost sector closes alone: (S_gh, S_gh) = 0 EL-exact in d=3",
      fac.create(bvc.bracket(Sgh, Sgh).density).is_zero())
    T("*** CLASSICAL MASTER EQUATION: (S_CS + S_gh, S_CS + S_gh) = 0 EL-exact ***",
      fac.create(bvc.bracket(S, S).density).is_zero())

    print("\n--- EOM ORACLE: variational derivative == (1/2) eps F  (flatness) ---")
    eom_ok = True
    for a in range(NCOL):
        for sg in range(DIM):
            vd = VariationalDerivative("A", ca(a, sg), bA, D)
            lhs = vd.apply(Scs, side='left')
            rhs = ring.zero()
            for nu in range(DIM):
                for rho in range(DIM):
                    e = eps3(sg, nu, rho)
                    if e:
                        rhs += curvature(ring, bA, ca, a, nu, rho).scale(F(1, 2) * e)
            if not (lhs - rhs).is_zero():
                eom_ok = False
    T("delta S_CS / delta A^a_mu == (1/2) eps^{mu nu rho} F^a_{nu rho}  "
      "(all 9 components; two independent constructions)", eom_ok)
    print("      eps-contraction is invertible in d=3  =>  EOM = 0  <=>  F = 0:")
    print("      the classical moduli space is FLAT connections, as it must be.")

    print("\n--- LEVEL FREEDOM and the FORCED RATIO (teeth) ---")
    S7 = LocalFunctional(Scs.scale(F(7)) + Sgh.density)
    T("lambda = 7: (7 S_CS + S_gh) still satisfies the CME (the level is free "
      "classically)", fac.create(bvc.bracket(S7, S7).density).is_zero())
    S_bad1 = LocalFunctional(cs_density(ring, bA, ca, cub=F(1, 4)) + Sgh.density)
    T("teeth: cubic 1/4 instead of 1/6 BREAKS the CME (ratio locked by gauge "
      "invariance)", not fac.create(bvc.bracket(S_bad1, S_bad1).density).is_zero())
    S_bad2 = LocalFunctional(cs_density(ring, bA, ca, kin=F(1)) + Sgh.density)
    T("teeth: kinetic 1 instead of 1/2 BREAKS the CME (kinetic : cubic = 3 : 1)",
      not fac.create(bvc.bracket(S_bad2, S_bad2).density).is_zero())

    print("\n--- QUANTUM MASTER EQUATION ---")
    delta = BerezinianBVLaplacian(OddSymplecticPairing(bundles))
    dS = delta.apply(S)
    T("Delta S = 0 identically (su(2) traceless: f^a_{ab} = 0)",
      dS.density.is_zero())
    T("*** QME: (S,S) = 0 and Delta S = 0  =>  (S,S) - 2 i hbar Delta S = 0 "
      "to ALL orders in hbar ***",
      fac.create(bvc.bracket(S, S).density).is_zero() and dS.density.is_zero())

    print("\n--- truncation-window stability (the guard discipline) ---")
    ring3, bundles3, D3, _S3, Sgh3, pairs3, ca3 = build_gauge_bv(DIM, NCOL, 3)
    S3 = LocalFunctional(cs_density(ring3, bundles3["A"], ca3) + Sgh3.density)
    bvc3 = CorrectBVBracket(pairs3, bundles3, D3)
    fac3 = CohomologicalFactory(bundles3, D3, pairs3)
    T("CME holds at max_order = 3 as well (stable across the jet window)",
      fac3.create(bvc3.bracket(S3, S3).density).is_zero())

    print("\n--- cross-module normalization: the AKSZ target carries the same tensor ---")
    su2 = liemod.su2()
    K = su2.killing_form()
    lowered_ok = all(
        sum(F(su2.f[a][b][d]) * F(K[d][c]) for d in range(3)) == F(-2) * eps3(a, b, c)
        for a in range(3) for b in range(3) for c in range(3))
    T("Killing-lowered f_{abc} = -2 eps3(a,b,c) exactly: aksz.cs_target's cubic "
      "Theta and this jet theory share one structure tensor", lowered_ok)
    print("      AKSZ correspondence: target (g[1], kappa, Theta = -(1/6) f c c c)")
    print("      <-> source-jet theory with cubic (1/6) f A A A.  Same f, on chip.")

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  CHERN-SIMONS TIER-5 THEORY CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
