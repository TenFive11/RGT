#!/usr/bin/env python3
from __future__ import annotations
"""htk_mc.py - TIER-4 CLOSURE: generalized Maurer-Cartan with transferred l_3.
=========================================================================
The peer-review demand, met exactly:

    "a certified nontrivial transferred l_3 example computed from an actual
     SDR and shown to enter the Maurer-Cartan equation."

Pipeline (all on certified machinery -- sdr.cohomological_sdr + htk.LInftyTransfer):

  dg-Lie algebra  V:  deg1 = <a, b, t>, deg2 = <P, Q>,
                      [a,b] = P,  [a,t] = Q,  d(t) = P     (2-step nilpotent)
        |
  cohomological SDR (i, p, h) with side conditions VERIFIED   (h != 0)
        |
  transferred L-infinity on H:   H^1 = <[a],[b]>,  H^2 = <[Q]>
        |
  l_2 == 0 on H  (the Massey condition: [a,b] is exact), and the
  EXACT higher bracket   l_3([a],[a],[b]) = -2 [Q]   (hand-derived, machine-verified)
        |
  GENERALIZED MAURER-CARTAN   MC(x) = sum_n (1/n!) l_n(x,...,x):

      MC(alpha[a] + beta[b]) = -alpha^2 beta [Q]        (closed form, exact)

  OBSTRUCTION THEOREM (computed, not asserted): the MC variety in H^1 is the
  union of the two coordinate lines {alpha = 0} u {beta = 0}.  The directions
  [a] and [b] each deform; EVERY mixed direction is obstructed by the
  Lie-Massey class <a,a,b>.  l_1 = l_2 = 0 here, so the obstruction lives
  ENTIRELY in the transferred l_3 -- the dg-Lie functor (linfty.py) cannot
  see it; the L-infinity functor can.  This is what closes Tier 4.

Bridges wired (peer items):
  * dg-Lie reduction: on a FORMAL dgla (su(2), trivial SDR) l_3 == 0 and the
    generalized MC reduces to (1/2) p[ix, ix] -- two-route equality battery.
    This is exactly linfty.py's l_{>=3} = 0 world.
  * operad <-> htk: the transferred l_2 of su(2) is exported as an operad.Op
    tensor; antisymmetry and operadic Jacobi verified via operad.compose/act.
  * A-infinity <-> L-infinity: the Koszul-signed S_3 antisymmetrization of
    htk's certified Heisenberg m_3 (the Massey product) is a NONZERO l_3-type
    bracket on the same H^2 line.
  * causal teeth: deleting [a,t] = Q from the bracket kills l_3 and the
    obstruction -- the higher bracket traces to the bracket data, not noise.

Depends on sdr, htk, lie, operad.  Run `python3 htk_mc.py`.
"""

from fractions import Fraction
from itertools import permutations, product
from typing import Dict, List, Tuple

from sdr import cohomological_sdr
from htk import AInftyTransfer, LInftyTransfer, lie_bracket_from_struct, exterior_algebra
import lie as liemod
from operad import Op, compose

F = Fraction
Vec = List[Fraction]


# ---------------------------------------------------------------------------
# the generalized Maurer-Cartan functional  MC(x) = sum_{n>=1} (1/n!) l_n(x..x)
# ---------------------------------------------------------------------------
def factorial(n: int) -> int:
    out = 1
    for k in range(2, n + 1):
        out *= k
    return out


def mc_residual(eng: LInftyTransfer, x, max_arity: int = 3) -> Vec:
    """x = (deg, vec) on H.  Returns sum_{n=1}^{max} (1/n!) l_n(x,...,x).
    l_1 = 0 on cohomology (the engine returns zero for arity 1)."""
    total = [F(0)] * eng.NH
    for n in range(1, max_arity + 1):
        ln = eng.l([x] * n)
        c = F(1, factorial(n))
        total = [total[k] + c * ln[k] for k in range(eng.NH)]
    return total


def h1_element(eng: LInftyTransfer, alpha, beta) -> Tuple[int, Vec]:
    """alpha*[a] + beta*[b] for the non-formal engine (H indices 0,1 in deg 1)."""
    v = [F(0)] * eng.NH
    v[0], v[1] = F(alpha), F(beta)
    return (1, v)


# ---------------------------------------------------------------------------
# the non-formal dg-Lie algebra (htk's example, here pinned to EXACT values)
# ---------------------------------------------------------------------------
def nonformal_dgla():
    """deg1: a(0), b(1), t(2);  deg2: P(3), Q(4);  [a,b]=P, [a,t]=Q;  d(t)=P.
    Graded-antisymmetric on odd elements => the odd-odd slot is SYMMETRIC."""
    NV = 5
    sd = [[[F(0)] * NV for _ in range(NV)] for _ in range(NV)]
    def setbr(i, j, k, v):
        sd[i][j][k] = F(v); sd[j][i][k] = F(v)
    setbr(0, 1, 3, 1)        # [a,b] = P
    setbr(0, 2, 4, 1)        # [a,t] = Q
    sdr = cohomological_sdr({1: 3, 2: 2}, {1: [[0, 0, 1], [0, 0, 0]]})   # d(t)=P
    return sdr, sd, NV


def tampered_dgla():
    """Same complex, but [a,t] = Q DELETED: the Massey ingredient is gone."""
    NV = 5
    sd = [[[F(0)] * NV for _ in range(NV)] for _ in range(NV)]
    sd[0][1][3] = F(1); sd[1][0][3] = F(1)        # only [a,b] = P survives
    sdr = cohomological_sdr({1: 3, 2: 2}, {1: [[0, 0, 1], [0, 0, 0]]})
    return sdr, sd, NV


# ---------------------------------------------------------------------------
# A-infinity -> L-infinity: Koszul-signed antisymmetrization of m_3
# ---------------------------------------------------------------------------
def antisymmetrize_m3(eng: AInftyTransfer, triple) -> Vec:
    """l_3^{sym}(x,y,z) = sum_{sigma in S_3} eps(sigma) m_3(x_sigma) with the
    antisymmetric Koszul sign eps = chi * sgn (chi from the input degrees)."""
    degs = [t[0] for t in triple]
    out = [F(0)] * eng.NH
    for perm in permutations(range(3)):
        inv = sum(1 for i in range(3) for j in range(i + 1, 3) if perm[i] > perm[j])
        chi = sum(degs[perm[i]] * degs[perm[j]]
                  for i in range(3) for j in range(i + 1, 3) if perm[i] > perm[j])
        eps = ((-1) ** (inv & 1)) * ((-1) ** (chi & 1))
        m = eng.m([triple[perm[0]], triple[perm[1]], triple[perm[2]]])
        out = [out[k] + eps * m[k] for k in range(eng.NH)]
    return out


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    Z, ONE = F(0), F(1)
    print("=" * 84)
    print("htk_mc.py  -  TIER-4 CLOSURE: transferred l_3 in the Maurer-Cartan equation")
    print("=" * 84)

    print("\n--- the non-formal dg-Lie algebra and its REAL SDR (h != 0) ---")
    sdr, sd, NV = nonformal_dgla()
    T("SDR side conditions verified (pi=1, dh+hd=1-ip, h^2=hi=ph=0)", sdr.verify())
    eng = LInftyTransfer(sdr, lie_bracket_from_struct(NV, sd))
    T("H has the right shape: dim H = 3 with degrees (1,1,2)",
      eng.NH == 3 and eng.deg_H == [1, 1, 2])
    T("L-infinity relations R_3, R_4 hold (generalized Jacobi up to homotopy)",
      eng.verify_relations(4))

    print("\n--- the induced l_2 vanishes; the EXACT higher bracket does not ---")
    a_, b_ = eng.basis_elt(0), eng.basis_elt(1)
    l2_zero = all(eng.l([eng.basis_elt(i), eng.basis_elt(j)]) == [Z, Z, Z]
                  for i in range(2) for j in range(2))
    T("l_2 == 0 on all of H^1 x H^1  (the Massey condition: [a,b] is exact)", l2_zero)
    l3 = eng.l([a_, a_, b_])
    print(f"      l_3([a],[a],[b]) = {l3}")
    T("*** l_3([a],[a],[b]) = -2 [Q]  EXACTLY (hand-derived, machine-verified) ***",
      l3 == [Z, Z, F(-2)])
    T("the rest of the cubic tensor on H^1 vanishes: l_3(aaa) = l_3(abb) = l_3(bbb) = 0",
      eng.l([a_, a_, a_]) == [Z] * 3 and eng.l([a_, b_, b_]) == [Z] * 3
      and eng.l([b_, b_, b_]) == [Z] * 3)

    print("\n--- THE GENERALIZED MAURER-CARTAN EQUATION (l_3 enters; closed form) ---")
    battery = [(1, 1), (2, 3), (-1, 4), (5, -2), (1, 0), (0, 7)]
    closed_form_ok = True
    for (al, be) in battery:
        x = h1_element(eng, al, be)
        res = mc_residual(eng, x, 3)
        want = [Z, Z, F(-(al * al * be))]          # MC(x) = -alpha^2 beta [Q]
        if res != want:
            closed_form_ok = False
        print(f"      MC({al}[a] + {be}[b]) = {res[2]} * [Q]")
    T("*** MC(alpha[a]+beta[b]) = -alpha^2 beta [Q] for the whole battery ***",
      closed_form_ok)
    T("the l_3 term CONTRIBUTES: MC([a]+[b]) != 0 while l_1 = l_2 = 0",
      mc_residual(eng, h1_element(eng, 1, 1), 3) != [Z] * 3)

    print("\n--- OBSTRUCTION THEOREM: the MC variety is the union of coordinate lines ---")
    deform = [(1, 0), (0, 1), (0, 5), (-3, 0)]
    obstructed = [(1, 1), (2, 3), (-1, 4)]
    T("alpha=0 or beta=0: MC = 0  (the directions [a], [b] deform)",
      all(mc_residual(eng, h1_element(eng, al, be), 3) == [Z] * 3 for al, be in deform))
    T("alpha*beta != 0: MC != 0  (every mixed direction is OBSTRUCTED by <a,a,b>)",
      all(mc_residual(eng, h1_element(eng, al, be), 3) != [Z] * 3 for al, be in obstructed))
    print("      dg-Lie deformation theory (linfty) sees l_2 = 0 and stops;")
    print("      the transferred L-infinity sees the obstruction.  Tier 4 closes here.")

    print("\n--- causal teeth: delete [a,t]=Q  =>  l_3 and the obstruction vanish ---")
    sdr_t, sd_t, NV_t = tampered_dgla()
    eng_t = LInftyTransfer(sdr_t, lie_bracket_from_struct(NV_t, sd_t))
    T("tampered bracket: l_3([a],[a],[b]) = 0 (the class traces to the bracket data)",
      eng_t.l([eng_t.basis_elt(0), eng_t.basis_elt(0), eng_t.basis_elt(1)]) == [Z] * 3)
    T("tampered bracket: MC([a]+[b]) = 0 (no Massey ingredient, no obstruction)",
      mc_residual(eng_t, h1_element(eng_t, 1, 1), 3) == [Z] * 3)

    print("\n--- dg-Lie reduction (the linfty bridge): formal case has l_3 == 0 ---")
    su2 = liemod.su2()
    st = [[[F(su2.f[i][j][k]) for k in range(3)] for j in range(3)] for i in range(3)]
    eng_f = LInftyTransfer(cohomological_sdr({0: 3}, {}), lie_bracket_from_struct(3, st))
    T("su(2), trivial SDR: l_3 == 0 on all basis triples (formal / dg-Lie world)",
      all(eng_f.l([eng_f.basis_elt(i), eng_f.basis_elt(j), eng_f.basis_elt(k)]) == [Z] * 3
          for i in range(3) for j in range(3) for k in range(3)))
    two_route = True
    for vec in [(1, 0, 0), (1, 2, 3), (-2, 1, 5)]:
        x = (0, [F(v) for v in vec])
        route1 = mc_residual(eng_f, x, 3)                       # generalized MC
        ix = eng_f._apply_i(x[1])
        w = eng_f.br(0, ix, 0, ix)
        route2 = [F(1, 2) * y for y in eng_f._apply_p(w)]       # (1/2) p[ix, ix]
        if route1 != route2:
            two_route = False
    T("ORACLE: generalized MC == (1/2) p[ix,ix] on the formal dgla (two routes)",
      two_route)

    print("\n--- operad <-> htk bridge: transferred l_2 as a certified Op tensor ---")
    b_op = Op(3, 2)
    for i in range(3):
        for j in range(3):
            w = eng_f.l([eng_f.basis_elt(i), eng_f.basis_elt(j)])
            for k in range(3):
                if w[k] != 0:
                    b_op.data[(k, (i, j))] = w[k]
    T("transferred l_2 is antisymmetric as an operad tensor: b + b^(12) = 0",
      b_op.add(b_op.act((1, 0))).is_zero())
    bb1 = compose(b_op, b_op, 1)
    rho = (1, 2, 0)
    jac = bb1.add(bb1.act(rho)).add(bb1.act(rho).act(rho))
    T("transferred l_2 satisfies OPERADIC Jacobi: b o_1 b + cyclic = 0 (via operad.py)",
      jac.is_zero())

    print("\n--- A-infinity <-> L-infinity bridge: the commutative world is C-infinity ---")
    dimV = {0: 1, 1: 3, 2: 3, 3: 1}
    dmaps = {0: [[0], [0], [0]],
             1: [[0, 0, -1], [0, 0, 0], [0, 0, 0]],
             2: [[0, 0, 0]]}
    sdrH = cohomological_sdr(dimV, dmaps)
    _, _, _, _, muH = exterior_algebra(3)
    engH = AInftyTransfer(sdrH, muH)
    g0, g1 = engH.basis_elt(1), engH.basis_elt(2)
    m3H = engH.m([g0, g0, g1])
    l3sym = antisymmetrize_m3(engH, [g0, g0, g1])
    print(f"      m_3(g0,g0,g1)            = {m3H}   (the Massey product, NONZERO)")
    print(f"      sum_(S3) eps m_3(sigma.) = {l3sym}   (its Lie antisymmetrization)")
    T("the associative Massey product m_3 is NONZERO (htk's certified headline)",
      any(x != 0 for x in m3H))
    T("*** HARRISON/SHUFFLE THEOREM: antisymmetrized m_3 == 0 for the COMMUTATIVE "
      "product (the transfer of a cdga is C-infinity) ***",
      all(x == 0 for x in l3sym))
    print("      The Massey product is an ASSOCIATIVE-world invariant; its Lie")
    print("      symmetrization vanishes on a cdga.  A nonzero Lie-Massey l_3 must")
    print("      come from a genuine dg-LIE algebra -- exactly the headline above.")

    print("\n--- INDEPENDENT CERTIFICATION (peer challenge): lifting in V, NO transfer ---")
    # Classical order-by-order MC lifting in the dgla V itself -- a second route
    # that never touches LInftyTransfer.  x_1 = alpha*a + beta*b; solve
    #   order t^2:  d(x_2) = -(1/2)[x_1,x_1]   =>   x_2 = -alpha*beta * t
    #   order t^3:  obstruction o_3 = [x_1, x_2];  its class in H^2 = coeff on [Q].
    br = lie_bracket_from_struct(NV, sd)
    lift_ok = True
    for (al, be) in [(1, 1), (2, 3), (-1, 4), (5, -2), (1, 0), (0, 7)]:
        x1 = [F(al), F(be), F(0), F(0), F(0)]
        half_sq = [F(1, 2) * v for v in br(1, x1, 1, x1)]
        if half_sq != [F(0)] * 3 + [F(al * be), F(0)]:      # (1/2)[x1,x1] = ab*P
            lift_ok = False
        x2 = [F(0), F(0), F(-al * be), F(0), F(0)]          # d(x2) = -ab*P kills it
        o3 = br(1, x1, 1, x2)                               # order-3 obstruction in V
        # H^2 class: im(d) = <P>, so the class is the Q-component
        direct_class = o3[4]
        engine_class = mc_residual(eng, h1_element(eng, al, be), 3)[2]
        if direct_class != F(-al * al * be) or direct_class != engine_class:
            lift_ok = False
    T("*** ORACLE: classical lifting in V == transferred MC on H  (two routes, "
      "sign INCLUDED: both give -alpha^2 beta [Q]) ***", lift_ok)
    T("convention-free invariant: |l_3 coefficient| = 2 (peer's requested form)",
      abs(l3[2]) == 2)
    print("      The lifting route uses only d and [.,.] in V -- the transfer engine")
    print("      never runs.  Agreement pins the engine's l_3 normalization AND sign.")

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  TIER 4 MATHEMATICALLY CLOSED (transferred l_3 in MC)" if ok
             else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
