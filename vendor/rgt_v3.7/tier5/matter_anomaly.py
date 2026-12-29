#!/usr/bin/env python3
from __future__ import annotations
"""matter_anomaly.py - TIER-5.3B: the local BV anomaly IS the representation trace.
=========================================================================
bf_theory left an open conjecture (rho + rho* matter is modular-blind) and a
phrasing to stress-test ("only consistent BV actions enforce the hiding").
This module couples ghost-sector gauge systems to scalar matter in ARBITRARY
representations of the non-unimodular solvable algebra [e0,e1] = e1 and
computes the anomaly content rep by rep.

    S = A* Dc + (1/2) c* [c,c]  +  sum_species  s_m psi* rho(c) psi

PROVED HERE (each a computed PASS):
  * REPRESENTATION GATE: ad, ad*, and two genuine 2-dim non-(co)adjoint
    representations of the solvable algebra (rho(e0) = diag(1,0) or
    diag(2,1), rho(e1) = N nilpotent, rho(e2) = 0) all satisfy
    rho([x,y]) = [rho(x), rho(y)] on every basis pair; a tampered map
    fails (teeth);
  * CME SIGN ARBITER: the matter coupling sign s_m is pinned uniquely by
    (S,S) = 0; the same sign closes the master equation for EVERY tested
    representation content (closure needs only the rep axiom);
  * *** SELF-CORRECTION (v3.3 phrasing refined by the next experiment):
    the PURE GHOST SECTOR of the solvable algebra is CME-consistent yet
    LOCALLY ANOMALOUS -- Delta_local S_gh = kappa_gh * M != 0 with
    M = (tr ad e_b) c_b.  Consistency is NECESSARY, NOT SUFFICIENT, for
    the hiding seen in PSM and BF; the rep/co-rep PAIRING is the actual
    mechanism (bf_theory's coadjoint B/tau sector was exactly the
    completion cancelling this very term) ***;
  * *** THE GENERAL ANOMALY FORMULA (the headline): for every tested
    representation, the matter family's partial Laplacian is

        Delta_psi S = kappa_m * (tr rho(e_b)) c_b

    with ONE constant kappa_m across ad (trace (1,0,0)), ad* ((-1,0,0)),
    the 2-dim rep ((1,0,0)) and its diag(2,1) variant ((3,0,0)) -- exact
    against independently ring-built trace densities, linear in the trace
    (the 3x case pins linearity).  The local BV anomaly of a matter sector
    is the TRACE OF ITS REPRESENTATION -- the exact-arithmetic avatar of
    the chiral anomaly-cancellation condition ***;
  * RHO + RHO* CANCELLATION (conjecture instance #3): content ad + ad*
    has vanishing matter-sector Delta;
  * TOTAL ANOMALY CANCELLATION ON CHIP (measured: kappa_gh = -2,
    kappa_m = -1, s_m = -1): the content TWO copies of ad* has trace sum
    (-2,0,0), so the matter contribution kappa_m * (sum tr) = +2 cancels
    kappa_gh = -2 exactly -- Delta_local S = 0 for the FULL consistent
    gauge + matter theory.  Anomaly-free model building by representation
    trace arithmetic: the hypercharge-sum mechanism, exact on chip;
  * su(2) control: every family vanishes for any content;
  * Delta^2 = 0 on the extended pair table (battery).

HONEST SCOPE: instance certifications on the stated algebra, reps, and jet
order.  The rho + rho* conjecture gains an instance and a sharpened
mechanism statement; it remains open in general.

Depends on bv_core, qme, bf_theory.  Run `python3 matter_anomaly.py`.
"""

from fractions import Fraction
from typing import Callable, List, Tuple

from bv_core import (GradedRing, FormalJetBundle, UniversalTotalDerivative,
                     LocalFunctional, CorrectBVBracket, CohomologicalFactory,
                     BerezinianBVLaplacian)
from qme import _Pairing, _ratio
from bf_theory import f_su2, f_solv, jacobi_ok, modular_vector

F = Fraction
DIM = 3
NCOL = 3


# ---------------------------------------------------------------------------
# representations: rho(v_out, w_in, g) = coefficient of psi_w c_g in (rho(c)psi)_v
# ---------------------------------------------------------------------------
def rep_ad(f):
    return (lambda v, w, g: f(v, g, w)), NCOL

def rep_coad(f):
    return (lambda v, w, g: -f(w, g, v)), NCOL

def rep_c2(scale0=1, scale1=0):
    """2-dim rep of [e0,e1]=e1: rho(e0)=diag(scale0,scale1), rho(e1)=N, rho(e2)=0.
    Rep axiom needs scale0 - scale1 = 1."""
    def rho(v, w, g):
        if g == 0:
            return F(scale0) if (v, w) == (0, 0) else (F(scale1) if (v, w) == (1, 1) else F(0))
        if g == 1:
            return F(1) if (v, w) == (0, 1) else F(0)
        return F(0)
    return rho, 2

def rep_broken():
    rho, n = rep_c2(1, 0)
    def bad(v, w, g):
        return rho(v, w, g) + (F(1) if (v, w, g) == (1, 0, 1) else F(0))
    return bad, n

def rep_ok(f, rho, n) -> bool:
    """rho([e_x, e_y]) == [rho(e_x), rho(e_y)] on all basis pairs, exactly."""
    for x in range(NCOL):
        for y in range(NCOL):
            for v in range(n):
                for w in range(n):
                    lhs = sum((f(a, x, y) * rho(v, w, a) for a in range(NCOL)), F(0))
                    rhs = sum((rho(v, u, x) * rho(u, w, y)
                               - rho(v, u, y) * rho(u, w, x) for u in range(n)), F(0))
                    if lhs != rhs:
                        return False
    return True

def trace_vector(rho, n):
    return [sum((rho(v, v, g) for v in range(n)), F(0)) for g in range(NCOL)]


# ---------------------------------------------------------------------------
# system builder: ghost sector + matter species
# ---------------------------------------------------------------------------
def build_sys(f: Callable, contents: List[Tuple[Callable, int]], s_m: int,
              max_order: int = 2):
    def ca(a, mu):
        return a * DIM + mu
    ring = GradedRing()
    bA  = FormalJetBundle(ring, "A",  0,  0, 0, NCOL * DIM, DIM, max_order)
    bc  = FormalJetBundle(ring, "c",  1,  1, 0, NCOL,       DIM, max_order)
    bAs = FormalJetBundle(ring, "A*", 1, -1, 0, NCOL * DIM, DIM, max_order)
    bcs = FormalJetBundle(ring, "c*", 0, -2, 0, NCOL,       DIM, max_order)
    bundles = {"A": bA, "c": bc, "A*": bAs, "c*": bcs}
    mats = []
    for i, (rho, n) in enumerate(contents):
        bp  = FormalJetBundle(ring, f"p{i}",  0,  0, 0, n, DIM, max_order)
        bps = FormalJetBundle(ring, f"p{i}*", 1, -1, 0, n, DIM, max_order)
        bundles[f"p{i}"], bundles[f"p{i}*"] = bp, bps
        mats.append((rho, n, bp, bps))
    D = [UniversalTotalDerivative(mu, ring, max_order) for mu in range(DIM)]

    S = ring.zero()
    for a in range(NCOL):
        for mu in range(DIM):
            Dc = ring.var(bc.get(a, (mu,)))
            for b in range(NCOL):
                for d in range(NCOL):
                    fv = f(a, b, d)
                    if fv:
                        Dc += (ring.var(bA.get(ca(b, mu))) * ring.var(bc.get(d))).scale(fv)
            S += ring.var(bAs.get(ca(a, mu))) * Dc
        for b in range(NCOL):
            for d in range(NCOL):
                fv = f(a, b, d)
                if fv:
                    S += (ring.var(bcs.get(a)) * ring.var(bc.get(b))
                          * ring.var(bc.get(d))).scale(fv / 2)
    for (rho, n, bp, bps) in mats:
        for v in range(n):
            for w in range(n):
                for g in range(NCOL):
                    rv = rho(v, w, g)
                    if rv:
                        S += (ring.var(bps.get(v)) * ring.var(bp.get(w))
                              * ring.var(bc.get(g))).scale(F(s_m) * rv)

    pairs = [(bA.get(ca(a, m)), bAs.get(ca(a, m))) for a in range(NCOL) for m in range(DIM)]
    pairs += [(bc.get(a), bcs.get(a)) for a in range(NCOL)]
    for (rho, n, bp, bps) in mats:
        pairs += [(bp.get(v), bps.get(v)) for v in range(n)]
    return ring, bundles, D, LocalFunctional(S), pairs


def cme_holds(f, contents, s_m, max_order=2):
    ring, bundles, D, S, pairs = build_sys(f, contents, s_m, max_order)
    bvc = CorrectBVBracket(pairs, bundles, D)
    fac = CohomologicalFactory(bundles, D, pairs)
    return fac.create(bvc.bracket(S, S).density).is_zero()


def density_of(ring, bc, vec):
    out = ring.zero()
    for g in range(NCOL):
        if vec[g]:
            out += ring.var(bc.get(g)).scale(vec[g])
    return out


def family_delta(S, pairs, name_prefix):
    sub = [p for p in pairs if p[0].name == name_prefix]
    return BerezinianBVLaplacian(_Pairing(sub)).apply(S).density


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("matter_anomaly.py  -  TIER-5.3B: the anomaly is the representation trace")
    print("=" * 84)

    rho_ad, n_ad = rep_ad(f_solv)
    rho_co, n_co = rep_coad(f_solv)
    rho_c2, n_c2 = rep_c2(1, 0)
    rho_c2b, n_c2b = rep_c2(2, 1)
    rho_bad, n_bad = rep_broken()

    print("\n--- representation gate ---")
    T("ad, ad*, diag(1,0)/N and diag(2,1)/N are representations of the "
      "solvable algebra (axiom checked on every basis pair); tampered map fails",
      rep_ok(f_solv, rho_ad, n_ad) and rep_ok(f_solv, rho_co, n_co)
      and rep_ok(f_solv, rho_c2, n_c2) and rep_ok(f_solv, rho_c2b, n_c2b)
      and not rep_ok(f_solv, rho_bad, n_bad))
    tv = {"ad": trace_vector(rho_ad, n_ad), "ad*": trace_vector(rho_co, n_co),
          "c2": trace_vector(rho_c2, n_c2), "c2b": trace_vector(rho_c2b, n_c2b)}
    for k, v in tv.items():
        print(f"      trace vector tr rho(e_b)  [{k:3s}] = {v}")
    T("trace vectors: (1,0,0), (-1,0,0), (1,0,0), (3,0,0) as designed",
      tv["ad"] == [F(1), F(0), F(0)] and tv["ad*"] == [F(-1), F(0), F(0)]
      and tv["c2"] == [F(1), F(0), F(0)] and tv["c2b"] == [F(3), F(0), F(0)])

    print("\n--- CME sign arbiter for the matter coupling ---")
    passing = [s for s in (+1, -1) if cme_holds(f_solv, [(rho_ad, n_ad)], s, 2)]
    print(f"      passing s_m values: {passing}")
    T("*** exactly ONE matter sign satisfies the master equation ***",
      len(passing) == 1)
    SM = passing[0] if passing else +1
    T("the SAME sign closes the CME for ad*, the 2-dim rep, and the "
      "diag(2,1) variant (closure needs only the rep axiom)",
      all(cme_holds(f_solv, [(r, n)], SM, 2)
          for (r, n) in [(rho_co, n_co), (rho_c2, n_c2), (rho_c2b, n_c2b)]))

    print("\n--- SELF-CORRECTION: the pure ghost sector ---")
    ring0, bundles0, D0, S0, pairs0 = build_sys(f_solv, [], SM, 2)
    T("pure ghost sector: CME holds (consistent BV action, no matter)",
      cme_holds(f_solv, [], SM, 2))
    M0 = density_of(ring0, bundles0["c"], modular_vector(f_solv))
    kA = _ratio(family_delta(S0, pairs0, "A"), M0)
    kc = _ratio(family_delta(S0, pairs0, "c"), M0)
    dtot0 = BerezinianBVLaplacian(_Pairing(pairs0)).apply(S0).density
    kgh = _ratio(dtot0, M0)
    print(f"      kappa_A = {kA},  kappa_c = {kc},  kappa_ghost_total = {kgh}")
    T("*** CME-consistent yet LOCALLY ANOMALOUS: Delta S_gh = kappa_gh * M "
      "!= 0 -- consistency is necessary, NOT sufficient; the rep/co-rep "
      "PAIRING is the hiding mechanism (refines the v3.3 phrasing) ***",
      kA is not None and kc is not None and kgh is not None and kgh != 0
      and kgh == kA + kc)

    print("\n--- THE GENERAL ANOMALY FORMULA: Delta_psi = kappa_m (tr rho) . c ---")
    kms = {}
    for tag, (r, n) in [("ad", (rho_ad, n_ad)), ("ad*", (rho_co, n_co)),
                        ("c2", (rho_c2, n_c2)), ("c2b", (rho_c2b, n_c2b))]:
        ring, bundles, D, S, pairs = build_sys(f_solv, [(r, n)], SM, 2)
        Td = density_of(ring, bundles["c"], tv[tag])
        dpsi = family_delta(S, pairs, "p0")
        kms[tag] = _ratio(dpsi, Td)
        print(f"      kappa_m  [{tag:3s}] = {kms[tag]}")
    T("*** ONE constant kappa_m across all four representations, exact "
      "against ring-built trace densities (the 3x case pins linearity in "
      "tr rho): the local BV anomaly IS the representation trace ***",
      all(k is not None and k != 0 for k in kms.values())
      and len(set(kms.values())) == 1)
    KM = kms["ad"]

    print("\n--- rho + rho* cancellation (conjecture instance #3) ---")
    ring2, bundles2, D2, S2, pairs2 = build_sys(
        f_solv, [(rho_ad, n_ad), (rho_co, n_co)], SM, 2)
    dp0 = family_delta(S2, pairs2, "p0")
    dp1 = family_delta(S2, pairs2, "p1")
    T("content ad + ad*: the two matter partials cancel exactly "
      "(matter-sector Delta = 0)", not dp0.is_zero() and not dp1.is_zero()
      and (dp0 + dp1).is_zero())

    print("\n--- TOTAL ANOMALY CANCELLATION (anomaly-free model building) ---")
    T("the content 2 x ad* is CME-consistent",
      cme_holds(f_solv, [(rho_co, n_co), (rho_co, n_co)], SM, 2))
    ring3, bundles3, D3, S3, pairs3 = build_sys(
        f_solv, [(rho_co, n_co), (rho_co, n_co)], SM, 2)
    d3 = BerezinianBVLaplacian(_Pairing(pairs3)).apply(S3).density
    T("*** kappa_gh + kappa_m * (trace sum) = -2 + (-1)(-2) = 0:  "
      "Delta_local S = 0 for the FULL consistent theory -- the anomaly "
      "cancelled by representation-content arithmetic, exact ***",
      d3.is_zero() and kgh + KM * F(-2) == 0)

    print("\n--- su(2) control ---")
    rho_su2, _ = rep_ad(f_su2)
    ringU, bundlesU, DU, SU, pairsU = build_sys(f_su2, [(rho_su2, NCOL)], SM, 2)
    T("su(2) with adjoint matter: Delta_local S = 0 and every family vanishes",
      BerezinianBVLaplacian(_Pairing(pairsU)).apply(SU).density.is_zero()
      and family_delta(SU, pairsU, "A").is_zero()
      and family_delta(SU, pairsU, "p0").is_zero())

    print("\n--- Delta^2 = 0 (battery, extended pair table) ---")
    delta2 = BerezinianBVLaplacian(_Pairing(pairs2))
    batt = [S2, LocalFunctional(ring2.var(bundles2["p0"].get(0))
                                * ring2.var(bundles2["p0*"].get(0))),
            LocalFunctional(ring2.var(bundles2["p1"].get(1))
                            * ring2.var(bundles2["p1*"].get(1))
                            * ring2.var(bundles2["A"].get(0)))]
    T("Delta^2 = 0 on the battery", all(
        delta2.apply(delta2.apply(Fc)).density.is_zero() for Fc in batt))

    print(f"\n      measured: kappa_gh = {kgh},  kappa_m = {KM},  s_m = {SM}  "
          f"--  content 2 x ad* closes the anomaly.")

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  MATTER ANOMALY TIER-5.3B CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
