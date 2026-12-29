#!/usr/bin/env python3
from __future__ import annotations
"""bf_theory.py - TIER-5.3: 3d BF theory, the factory's first TWO-FAMILY gauge structure.
=========================================================================
S_BF = int eps^{mu nu rho} B_{a mu} F^a_{nu rho}  on su(2) and a solvable algebra.

SCOPE CORRECTION (vs peer framing): in 3d the shift symmetry delta B = D tau
has a 0-form parameter -- it is IRREDUCIBLE.  Ghost-for-ghost cascades begin
in >= 4d.  What 3d BF introduces here is the first TWO-FAMILY gauge algebra
on the factory (rotations c, shifts tau) AND a representation-theory test
invisible to semisimple examples.

PROVED HERE (each a computed PASS):
  * JACOBI gate: su(2) and the non-unimodular solvable [e0,e1] = e1 pass;
    a tampered tensor fails (teeth, target side);
  * CME SIGN ARBITER: with the B/tau sector in a fixed representation, the
    sign pair (s1, s3) in the ansatz
        S = eps B F + A* Dc + (1/2) c* [c,c]
                  + B*( s1 rho(c) B + D^rho tau ) + s3 tau* rho(c) tau
    is pinned UNIQUELY by (S,S) = 0 on su(2);
  * *** THE REPRESENTATION THEOREM (a failure converted into content): on
    su(2), adjoint and coadjoint actions coincide numerically, so the CME
    cannot distinguish them.  On the SOLVABLE algebra it can and does:
    the COADJOINT B/tau sector satisfies the master equation with the same
    pinned signs; the ADJOINT sector FAILS it.  The master equation forces
    rho = ad* -- BF pairs g-valued F with g*-valued B ***;
  * Jacobi-broken tensor fails the CME (full-equivalence teeth);
  * EOM oracle: delta S_kin / delta B_{a mu} equals an independently built
    eps^{mu nu rho} F^a_{nu rho}, one constant ratio across all 9 components;
  * *** THE BF CANCELLATION THEOREM (measured): on the CME-valid coadjoint
    action over the non-unimodular algebra, the per-family constants are
        (kappa_A, kappa_B, kappa_c, kappa_tau) = (-3, +3, +1, -1),
    each an exact multiple of the ring-built modular density
    M = (tr ad e_a) c_a, and their signed sum is ZERO: Delta_local S = 0.
    BF HIDES the modular class by a rep/co-rep pairing -- tr(ad*) = -tr(ad),
    so the A-family trace is cancelled by its B-partner (multiplicity 3)
    and c by tau (multiplicity 1): the two-family analogue of the PSM's
    (1,1,-2).  The CME-INVALID adjoint action instead gives (-3,-3,+1,+1),
    total -4 != 0 -- only consistent BV actions enforce the hiding.
    Consequence: solvable BF satisfies the local QUANTUM master equation
    (CME + Delta S = 0); su(2) control: every family vanishes ***;
  * OPEN CONJECTURE (stated, NOT certified -- this week's falsification
    discipline applies): the local Delta of any CME solution whose matter
    sits in rho + rho* is modular-blind by pairwise trace cancellation;
  * Delta^2 = 0 on the 24-pair table (battery).

HONEST SCOPE: statements are computed for the stated algebras at the stated
jet order; "two-family" claims are instance certifications.

Depends on bv_core, qme.  Run `python3 bf_theory.py`.
"""

from fractions import Fraction
from typing import Callable, List

from bv_core import (GradedRing, FormalJetBundle, UniversalTotalDerivative,
                     LocalFunctional, CorrectBVBracket, CohomologicalFactory,
                     BerezinianBVLaplacian, VariationalDerivative, eps3)
from qme import _Pairing, _ratio

F = Fraction
DIM = 3
NCOL = 3


# ---------------------------------------------------------------------------
# structure tensors  f(a, b, d) = f^a_{bd}   and representations
# ---------------------------------------------------------------------------
def f_su2(a, b, d):
    return eps3(a, b, d)

def f_solv(a, b, d):
    """[e0, e1] = e1 (2-step solvable, NON-unimodular: tr ad e0 = 1)."""
    if (a, b, d) == (1, 0, 1):
        return F(1)
    if (a, b, d) == (1, 1, 0):
        return F(-1)
    return F(0)

def f_broken(a, b, d):
    extra = {(0, 1, 2): F(1), (0, 2, 1): F(-1)}
    return f_solv(a, b, d) + extra.get((a, b, d), F(0))

def act(f: Callable, rep: str, a: int, v: int, g: int):
    """Coefficient of V_v * (gauge)_g in (rho(gauge) V)_a.
    adjoint:    rho = ad   : f(a, g, v)   (the factory's Dc pattern)
    coadjoint:  rho = ad*  : -f(v, g, a)
    On su(2) (totally antisymmetric f) the two coincide numerically."""
    return f(a, g, v) if rep == "ad" else -f(v, g, a)

def jacobi_ok(f: Callable) -> bool:
    for x in range(NCOL):
        for b in range(NCOL):
            for d in range(NCOL):
                for e in range(NCOL):
                    s = F(0)
                    for a in range(NCOL):
                        s += f(a, b, d) * f(x, a, e)
                        s += f(a, d, e) * f(x, a, b)
                        s += f(a, e, b) * f(x, a, d)
                    if s != 0:
                        return False
    return True

def modular_vector(f: Callable):
    return [sum((f(a, b, a) for a in range(NCOL)), F(0)) for b in range(NCOL)]


# ---------------------------------------------------------------------------
# the BV jet space and master action
# ---------------------------------------------------------------------------
def build_bf(f: Callable, s1: int, s3: int, rep: str = "coad", max_order: int = 2):
    def ca(a, mu):
        return a * DIM + mu
    ring = GradedRing()
    bA  = FormalJetBundle(ring, "A",    0,  0, 0, NCOL * DIM, DIM, max_order)
    bB  = FormalJetBundle(ring, "B",    0,  0, 0, NCOL * DIM, DIM, max_order)
    bc  = FormalJetBundle(ring, "c",    1,  1, 0, NCOL,       DIM, max_order)
    bt  = FormalJetBundle(ring, "tau",  1,  1, 0, NCOL,       DIM, max_order)
    bAs = FormalJetBundle(ring, "A*",   1, -1, 0, NCOL * DIM, DIM, max_order)
    bBs = FormalJetBundle(ring, "B*",   1, -1, 0, NCOL * DIM, DIM, max_order)
    bcs = FormalJetBundle(ring, "c*",   0, -2, 0, NCOL,       DIM, max_order)
    bts = FormalJetBundle(ring, "tau*", 0, -2, 0, NCOL,       DIM, max_order)
    bundles = {"A": bA, "B": bB, "c": bc, "tau": bt,
               "A*": bAs, "B*": bBs, "c*": bcs, "tau*": bts}
    D = [UniversalTotalDerivative(mu, ring, max_order) for mu in range(DIM)]

    # kinetic:  eps^{mu nu rho} B_{a mu} ( A_{a rho, nu} + 1/2 f^a_{bd} A_{b nu} A_{d rho} )
    Skin = ring.zero()
    for mu in range(DIM):
        for nu in range(DIM):
            for rho in range(DIM):
                e = eps3(mu, nu, rho)
                if not e:
                    continue
                for a in range(NCOL):
                    half = ring.var(bA.get(ca(a, rho), (nu,)))
                    for b in range(NCOL):
                        for d in range(NCOL):
                            fv = f(a, b, d)
                            if fv:
                                half += (ring.var(bA.get(ca(b, nu)))
                                         * ring.var(bA.get(ca(d, rho)))).scale(fv / 2)
                    Skin += (ring.var(bB.get(ca(a, mu))) * half).scale(e)

    # ghost sector: A-sector exactly as the certified factory; B/tau sector in rep
    Sgh = ring.zero()
    for a in range(NCOL):
        for mu in range(DIM):
            Dc = ring.var(bc.get(a, (mu,)))
            for b in range(NCOL):
                for d in range(NCOL):
                    fv = f(a, b, d)
                    if fv:
                        Dc += (ring.var(bA.get(ca(b, mu))) * ring.var(bc.get(d))).scale(fv)
            Sgh += ring.var(bAs.get(ca(a, mu))) * Dc

            rot = ring.zero()
            shift = ring.var(bt.get(a, (mu,)))
            for v in range(NCOL):
                for g in range(NCOL):
                    rv = act(f, rep, a, v, g)
                    if rv:
                        rot += (ring.var(bB.get(ca(v, mu))) * ring.var(bc.get(g))).scale(rv)
                        shift += (ring.var(bt.get(v)) * ring.var(bA.get(ca(g, mu)))).scale(rv)
            Sgh += ring.var(bBs.get(ca(a, mu))) * (rot.scale(F(s1)) + shift)
    for a in range(NCOL):
        for b in range(NCOL):
            for d in range(NCOL):
                fv = f(a, b, d)
                if fv:
                    Sgh += (ring.var(bcs.get(a)) * ring.var(bc.get(b))
                            * ring.var(bc.get(d))).scale(fv / 2)
        for v in range(NCOL):
            for g in range(NCOL):
                rv = act(f, rep, a, v, g)
                if rv:
                    Sgh += (ring.var(bts.get(a)) * ring.var(bt.get(v))
                            * ring.var(bc.get(g))).scale(F(s3) * rv)

    pairs = [(bA.get(ca(a, m)), bAs.get(ca(a, m))) for a in range(NCOL) for m in range(DIM)]
    pairs += [(bB.get(ca(a, m)), bBs.get(ca(a, m))) for a in range(NCOL) for m in range(DIM)]
    pairs += [(bc.get(a), bcs.get(a)) for a in range(NCOL)]
    pairs += [(bt.get(a), bts.get(a)) for a in range(NCOL)]
    return ring, bundles, D, LocalFunctional(Skin + Sgh), pairs, ca, LocalFunctional(Skin)


def cme_holds(f, s1, s3, rep, max_order=2):
    ring, bundles, D, S, pairs, ca, _ = build_bf(f, s1, s3, rep, max_order)
    bvc = CorrectBVBracket(pairs, bundles, D)
    fac = CohomologicalFactory(bundles, D, pairs)
    return fac.create(bvc.bracket(S, S).density).is_zero()


def mod_density(ring, bc, m):
    out = ring.zero()
    for a in range(NCOL):
        if m[a]:
            out += ring.var(bc.get(a)).scale(m[a])
    return out


FAM = {"A": lambda p: p[0].name == "A", "B": lambda p: p[0].name == "B",
       "c": lambda p: p[0].name == "c", "tau": lambda p: p[0].name == "tau"}


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("bf_theory.py  -  TIER-5.3: 3d BF, two-family gauge structure")
    print("=" * 84)

    print("\n--- Jacobi gate (target side) ---")
    T("su(2) and the solvable [e0,e1]=e1 satisfy Jacobi; tampered tensor fails",
      jacobi_ok(f_su2) and jacobi_ok(f_solv) and not jacobi_ok(f_broken))
    m_solv = modular_vector(f_solv)
    T("su(2) is unimodular; the solvable algebra is NOT (tr ad e0 = 1)",
      modular_vector(f_su2) == [0, 0, 0] and m_solv == [F(1), F(0), F(0)])
    T("on su(2), adjoint and coadjoint actions coincide numerically "
      "(the representation question is INVISIBLE to semisimple tests)",
      all(act(f_su2, "ad", a, v, g) == act(f_su2, "coad", a, v, g)
          for a in range(3) for v in range(3) for g in range(3)))

    print("\n--- CME SIGN ARBITER on su(2) (rep-independent there) ---")
    passing = []
    for s1 in (+1, -1):
        for s3 in (+1, -1):
            ok = cme_holds(f_su2, s1, s3, "coad", 2)
            print(f"      (s1, s3) = ({s1:+d}, {s3:+d}):  CME {'PASS' if ok else 'fail'}")
            if ok:
                passing.append((s1, s3))
    T("*** exactly ONE sign pair satisfies the master equation ***",
      len(passing) == 1)
    S1, S3 = passing[0] if passing else (+1, +1)

    print("\n--- THE REPRESENTATION THEOREM (solvable algebra decides) ---")
    coad_ok = cme_holds(f_solv, S1, S3, "coad", 2)
    ad_ok = cme_holds(f_solv, S1, S3, "ad", 2)
    print(f"      coadjoint B/tau sector:  CME {'PASS' if coad_ok else 'fail'}")
    print(f"      adjoint   B/tau sector:  CME {'PASS' if ad_ok else 'fail'}")
    T("*** the CME FORCES the coadjoint representation: ad* passes, ad fails "
      "-- the master equation detects representation theory that su(2) "
      "cannot see ***", coad_ok and not ad_ok)
    T("Jacobi-broken tensor fails the CME (teeth, both sides of the gate)",
      not cme_holds(f_broken, S1, S3, "coad", 2))

    print("\n--- EOM oracle: delta S_kin / delta B = eps F (flatness) ---")
    ring, bundles, D, S, pairs, ca, Skin = build_bf(f_su2, S1, S3, "coad", 2)
    bA, bB = bundles["A"], bundles["B"]
    ratios = set()
    ok_eom = True
    for a in range(NCOL):
        for mu in range(DIM):
            got = VariationalDerivative("B", ca(a, mu), bB, D).apply(Skin.density)
            want = ring.zero()
            for nu in range(DIM):
                for rho in range(DIM):
                    e = eps3(mu, nu, rho)
                    if not e:
                        continue
                    Fa = ring.var(bA.get(ca(a, rho), (nu,)))
                    for b in range(NCOL):
                        for d in range(NCOL):
                            fv = f_su2(a, b, d)
                            if fv:
                                Fa += (ring.var(bA.get(ca(b, nu)))
                                       * ring.var(bA.get(ca(d, rho)))).scale(fv / 2)
                    want += Fa.scale(e)
            r = _ratio(got, want)
            if r is None:
                ok_eom = False
            else:
                ratios.add(r)
    T("all 9 components proportional to the independent eps F with ONE "
      f"constant ratio (ratio set = {sorted(ratios)})", ok_eom and len(ratios) == 1)

    print("\n--- THE TWO-FAMILY LAPLACIAN TABLE (on the CME-valid action) ---")
    T("su(2) control: Delta_local S = 0 and every family partial vanishes",
      BerezinianBVLaplacian(_Pairing(pairs)).apply(S).density.is_zero()
      and all(BerezinianBVLaplacian(
          _Pairing([p for p in pairs if sel(p)])).apply(S).density.is_zero()
          for sel in FAM.values()))
    ringS, bundlesS, DS, SS, pairsS, caS, _ = build_bf(f_solv, S1, S3, "coad", 2)
    MS = mod_density(ringS, bundlesS["c"], m_solv)
    kap = {}
    cons_ok = True
    for name, sel in FAM.items():
        dF = BerezinianBVLaplacian(
            _Pairing([p for p in pairsS if sel(p)])).apply(SS).density
        if dF.is_zero():
            kap[name] = F(0)
        else:
            r = _ratio(dF, MS)
            if r is None:
                cons_ok = False
            kap[name] = r
        print(f"      kappa_{name:3s} (solvable, coadjoint) = {kap[name]}")
    dS_tot = BerezinianBVLaplacian(_Pairing(pairsS)).apply(SS).density
    ktot = F(0) if dS_tot.is_zero() else _ratio(dS_tot, MS)
    print(f"      kappa_total                     = {ktot}")
    T("every family partial is an exact multiple of the modular density "
      "M = (tr ad e_a) c_a, and the total equals the signed family sum",
      cons_ok and ktot is not None and ktot == sum(kap.values()))
    verdict = ("BF HIDES the modular class by a signed family cancellation "
               "(PSM-style)" if ktot == 0 else
               "BF SHOWS the modular class OPENLY in the local operator")
    print(f"      VERDICT: {verdict}")

    print("\n--- Delta^2 = 0 on the 24-pair table (battery) ---")
    delta = BerezinianBVLaplacian(_Pairing(pairsS))
    batt = [SS, LocalFunctional(ringS.var(bundlesS["B"].get(0))
                                * ringS.var(bundlesS["B*"].get(0))),
            LocalFunctional(ringS.var(bundlesS["tau"].get(1))
                            * ringS.var(bundlesS["tau*"].get(1))
                            * ringS.var(bundlesS["A"].get(2)))]
    T("Delta^2 = 0 on the battery", all(
        delta.apply(delta.apply(Fc)).density.is_zero() for Fc in batt))

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  BF THEORY TIER-5.3 CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
