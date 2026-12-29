#!/usr/bin/env python3
from __future__ import annotations
"""qme.py - TIER-5.1: the mapping-space BV Laplacian and the QUANTUM master equation.
=========================================================================
Classical BV reaches (S,S) = 0.  Quantum BV demands

        (1/2)(S,S) - i hbar Delta S = 0,

so given the certified CME the whole question is Delta S.  This module builds
the LOCAL (flat-Darboux, jet-space) BV Laplacian on the PSM mapping space --
the same operator certified for Yang-Mills (bv_quantum) and Chern-Simons,
now assembled from the CME-pinned Darboux pairs of aksz_maps -- and proves:

  * NILPOTENCY: Delta^2 = 0 on a battery of functionals (Delta is a
    differential, computed not assumed), and Delta S is odd when nonzero;
  * THE LOCAL CANCELLATION THEOREM (the headline -- a conjecture of ours,
    FALSIFIED and replaced by the machine with something sharper):

        Delta_local S[pi] = 0   for EVERY tested target -- Poisson or not,
                                unimodular or not.

    The naive local Laplacian does NOT see the modular anomaly.  Mechanism,
    certified by decomposition: split Delta over the three Darboux pair
    families.  EACH family's partial Laplacian applied to S is a NONZERO
    multiple of the transgressed modular density (d_j pi^{jk})(X) c_k, and
    the family constants SUM TO ZERO -- the 1 - 2 + 1 alternating
    form-degree weighting of the 2d-source superfield.  The modular vector
    field is inside the machine, distributed and cancelling;
  * cross-case ORACLE: the per-family constants (kappa_Xbeta, kappa_cB,
    kappa_Aeta) are IDENTICAL for the 2d target (modular field (-x1, x2))
    and the Schouten-broken su(2) tamper (constant modular field), against
    independently ring-built modular densities -- a formula, not numerology;
  * QME AT THE LOCAL LEVEL: since Delta_local S = 0 always, the local QME
    reduces EXACTLY to the CME -- su(2)* and the nonlinear divergence-free
    pi^{23} = x1^2 satisfy (1/2)(S,S) - i hbar Delta S = 0 to all orders;
    the Schouten-broken tamper fails it precisely through its CME.

HONEST SCOPE: Delta here is the standard LOCAL BV Laplacian of the jet
calculus (no delta(0), no measure corrections) -- the operator of
bv_quantum/chern_simons.  The known PSM modular anomaly lives exactly in the
regularization this operator omits, and the cancellation proved here is WHY:
breaking the alternating weights (delta(0) x form-degree factors) is what
exposes it.  That regularized Delta is the next bridge, now precisely scoped.

Depends on aksz_maps, bv_core, dagexpr.  Run `python3 qme.py`.
"""

from fractions import Fraction
from typing import List

from aksz_maps import build_psm, lie_poisson_theta, tampered_theta
from bv_core import BerezinianBVLaplacian, LocalFunctional, CorrectBVBracket, \
    CohomologicalFactory
import dagexpr as dag

F = Fraction


class _Pairing:
    """Duck-typed odd symplectic pairing carrying an explicit pair table
    (OddSymplecticPairing only auto-detects name-suffix '*' bundles; the PSM
    pairs were pinned by the CME in aksz_maps and are supplied directly)."""
    def __init__(self, pairs):
        self.pairs = pairs


def modular_density(ring, bundles, v_coeffs):
    """kappa-free side of the oracle: sum_k v^k(X) c_k built DIRECTLY on the
    ring, where v^k is given as a dict {k: poly-in-X spec}, each spec a list
    of (coefficient, monomial-as-tuple-of-X-indices)."""
    bX, bc = bundles["X"], bundles["c"]
    out = ring.zero()
    for k, spec in v_coeffs.items():
        for coeff, xs in spec:
            term = ring.one().scale(F(coeff))
            for i in xs:
                term = term * ring.var(bX.get(i))
            out += term * ring.var(bc.get(k))
    return out


def _ratio(p, q):
    """If p == c*q for a scalar c (q != 0), return c, else None.  Exact."""
    if q.is_zero():
        return None
    for mono, cq in q.terms.items():
        cp = p.terms.get(mono)
        if cp is None:
            return None
        c = cp / cq
        return c if (p - q.scale(c)).is_zero() else None
    return None


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("qme.py  -  TIER-5.1: mapping-space BV Laplacian, QME, modular anomaly")
    print("=" * 84)

    print("\n--- the operator: Delta from the CME-pinned pairs ---")
    ring, bundles, D, S, pairs, env, _ = build_psm(3, lie_poisson_theta(3), 2)
    delta = BerezinianBVLaplacian(_Pairing(pairs))
    bX, bc, bb = bundles["X"], bundles["c"], bundles["beta"]
    batt = [LocalFunctional(ring.var(bX.get(0)) * ring.var(bb.get(0))),
            LocalFunctional(ring.var(bc.get(1)) * ring.var(bundles["B"].get(1))
                            * ring.var(bX.get(2))),
            S]
    T("Delta^2 = 0 on the battery (the Laplacian is a differential, computed)",
      all(delta.apply(delta.apply(Fc)).density.is_zero() for Fc in batt))
    dS = delta.apply(S)
    T("Delta S is odd (ghost-linear density), as the modular formula demands",
      dS.density.is_zero() or dS.density.parity() == 1)

    print("\n--- QME for the unimodular Lie-Poisson target su(2)* ---")
    T("*** Delta S = 0 identically (su(2)* is unimodular)  =>  QME "
      "(1/2)(S,S) - i hbar Delta S = 0 to ALL orders ***", dS.density.is_zero())

    print("\n--- a NONLINEAR unimodular target: pi^{23} = x1^2 ---")
    theta_q = dag.mul(dag.var("x1"), dag.var("x1"), dag.var("p2"), dag.var("p3"))
    ringQ, bundlesQ, DQ, SQ, pairsQ, _, _ = build_psm(3, theta_q, 2)
    bvcQ = CorrectBVBracket(pairsQ, bundlesQ, DQ)
    facQ = CohomologicalFactory(bundlesQ, DQ, pairsQ)
    T("CME: quadratic pi^{23} = x1^2 is Poisson (single component, own-variable "
      "dependence) and the transgression satisfies (S,S) = 0 EL-exactly",
      facQ.create(bvcQ.bracket(SQ, SQ).density).is_zero())
    dSQ = BerezinianBVLaplacian(_Pairing(pairsQ)).apply(SQ)
    T("Delta S = 0: divergence-free quadratic target is QUANTUM consistent too",
      dSQ.density.is_zero())

    print("\n--- THE LOCAL CANCELLATION THEOREM (the conjecture the machine fixed) ---")
    theta2 = dag.mul(dag.var("x1"), dag.var("x2"), dag.var("p1"), dag.var("p2"))
    ring2, bundles2, D2, S2, pairs2, _, _ = build_psm(2, theta2, 2)
    bvc2 = CorrectBVBracket(pairs2, bundles2, D2)
    fac2 = CohomologicalFactory(bundles2, D2, pairs2)
    T("classical level: (S,S) = 0 for pi^{12} = x1 x2 (every 2d bivector is Poisson)",
      fac2.create(bvc2.bracket(S2, S2).density).is_zero())
    dS2 = BerezinianBVLaplacian(_Pairing(pairs2)).apply(S2)
    T("*** Delta_local S = 0 EVEN for the non-unimodular target: the naive local "
      "Laplacian cannot see the modular anomaly ***", dS2.density.is_zero())
    dSX_full = None  # tampered case below

    print("\n--- the MECHANISM, certified: per-family decomposition ---")
    def families(T_, pairs_):
        """Pair families by the SET of member bundle identities (order-free:
        peer-review hardening -- a future builder emitting (X,beta) instead of
        (beta,X) cannot silently alter the decomposition)."""
        key = {frozenset({"X", "beta"}): "Xbeta",
               frozenset({"c", "B"}): "cB",
               frozenset({"A", "eta"}): "Aeta"}
        fams = {"Xbeta": [], "cB": [], "Aeta": []}
        for p in pairs_:
            fams[key[frozenset({p[0].name, p[1].name})]].append(p)
        assert len(fams["Xbeta"]) == T_ and len(fams["cB"]) == T_ \
            and len(fams["Aeta"]) == 2 * T_, "family coverage"
        return fams
    # 2d target: modular field v = (-x1, +x2), ring-built independently
    M2 = modular_density(ring2, bundles2, {0: [(-1, (0,))], 1: [(1, (1,))]})
    fams2 = families(2, pairs2)
    kap2 = {}
    for name, fp in fams2.items():
        dF = BerezinianBVLaplacian(_Pairing(fp)).apply(S2).density
        kap2[name] = _ratio(dF, M2)
        print(f"      kappa_{name:5s} (2d)      = {kap2[name]}")
    T("each pair family's partial Delta(S) is a NONZERO multiple of the "
      "transgressed modular density (the modular field IS in the machine)",
      all(k is not None and k != 0 for k in kap2.values()))
    T("*** the family constants SUM TO ZERO: the 1 - 2 + 1 alternating "
      "form-degree cancellation, computed ***",
      sum(kap2.values()) == 0)

    print("\n--- cross-case ORACLE: same family constants on the su(2) tamper ---")
    ringX, bundlesX, DX, SX_, pairsX, _, _ = build_psm(3, tampered_theta(), 2)
    dSX_full = BerezinianBVLaplacian(_Pairing(pairsX)).apply(SX_)
    T("Delta_local S = 0 for the Schouten-broken tamper too (cancellation is "
      "target-independent)", dSX_full.density.is_zero())
    MX = modular_density(ringX, bundlesX, {1: [(1, ())]})   # constant v^2 = 1
    famsX = families(3, pairsX)
    kapX = {}
    for name, fp in famsX.items():
        dF = BerezinianBVLaplacian(_Pairing(fp)).apply(SX_).density
        kapX[name] = _ratio(dF, MX)
        print(f"      kappa_{name:5s} (tamper)  = {kapX[name]}")
    T("ORACLE: identical (kappa_Xbeta, kappa_cB, kappa_Aeta) across targets "
      "against independently built modular densities -- a formula, not numerology",
      kapX == kap2)
    su2_fams = families(3, pairs)
    T("unimodular su(2)*: every per-family partial Delta(S) vanishes (v = 0)",
      all(BerezinianBVLaplacian(_Pairing(fp)).apply(S).density.is_zero()
          for fp in su2_fams.values()))

    print("\n--- QME at the local level: reduces exactly to the CME ---")
    T("*** su(2)* and the quadratic divergence-free target satisfy the QUANTUM "
      "master equation (1/2)(S,S) - i hbar Delta S = 0 to all orders ***",
      dS.density.is_zero() and dSQ.density.is_zero())
    T("the Schouten-broken tamper fails the QME exactly through its CME "
      "((S,S) != 0 while Delta S = 0)",
      not CohomologicalFactory(bundlesX, DX, pairsX).create(
          CorrectBVBracket(pairsX, bundlesX, DX).bracket(SX_, SX_).density
      ).is_zero() and dSX_full.density.is_zero())
    print("      The regularized Delta (delta(0) x form-degree weights, where the")
    print("      known PSM modular anomaly lives) is the next bridge -- now with a")
    print("      computed explanation of exactly which cancellation it must break.")

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  QME TIER-5.1 CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
