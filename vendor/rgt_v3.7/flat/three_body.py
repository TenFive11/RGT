#!/usr/bin/env python3
from __future__ import annotations
"""three_body.py - TIER-6 PREVIEW: the three-body problem, exact polynomial sector.
=========================================================================
Honest scope: the Newtonian 1/r flow is not polynomial and is NOT integrated
here.  What IS delivered -- every line computed exactly over Q, deterministic:

(A) EULER'S COLLINEAR QUINTIC, DERIVED FROM FIRST PRINCIPLES.
    Bodies m1,m2,m3 on a line at 0, 1, 1+x.  Newtonian accelerations are
    written down, denominators x^2(1+x)^2 are cleared, and the central-
    configuration condition (a1-a2)/(x1-x2) = (a2-a3)/(x2-x3) is reduced
    symbolically (poly in x,m1,m2,m3).  The derivation REPRODUCES the
    classical Euler quintic
        (m1+m2)x^5+(3m1+2m2)x^4+(3m1+m2)x^3-(m2+3m3)x^2-(2m2+3m3)x-(m2+m3)
    as an exact polynomial identity.  Then:
      * Newton-III self-check: m1 A1 + m2 A2 + m3 A3 = 0 identically;
      * equal masses: x = 1 is a root; exact division by (x-1) leaves the
        all-positive quartic 2x^4+7x^3+11x^2+7x+2  =>  Descartes count 0
        =>  x = 1 is THE unique positive root: a complete exact proof;
      * positive masses: coefficient signs are +++--- => exactly one sign
        change => exactly one collinear ratio per ordering (Moulton count);
      * masses (1,2,3): the unique positive root is isolated by certified
        exact bisection to width < 10^-12 (sign brackets verified).

(B) LAGRANGE'S EQUILATERAL SOLUTION -- the centrality identity.
    For ANY masses and positions:  sum_{j!=i} m_j (r_j - r_i) = M (r_cm - r_i),
    proved as an exact polynomial identity in 9 variables.  Hence if all
    mutual distances equal d, every acceleration is (GM/d^3)(r_cm - r_i):
    the equilateral triangle is a central configuration for ALL mass ratios.

(C) THE HARMONIC THREE-BODY PROBLEM IS LIOUVILLE INTEGRABLE -- certificate.
    H = 1/2 sum p^2 + 1/2 sum_{i<j} |r_i - r_j|^2  (planar, equal masses).
      * symmetries computed exactly: {H,Px}={H,Py}={H,L}=0 and the Euclidean
        algebra {L,Px}=Py, {L,Py}=-Px, {Px,Py}=0;
      * the Jacobi transformation is certified CANONICAL: M^T J M = J exactly;
      * H decouples into 6 one-dimensional modes; angular momentum is
        form-invariant; the 6 mode energies are in involution (all 15
        pairwise brackets vanish) and sum to H: a Liouville certificate.

(D) LAGRANGE-JACOBI / VIRIAL identity in the polynomial sector:
    I = sum |r_i|^2,  d^2I/dt^2 = {{I,H},H} = 4T - 4V  (degree-2 potential),
    with Euler's homogeneity sum q dV/dq = 2V verified independently.
    (For the Newtonian degree -1 potential the same machinery gives
     4T + 2V -- outside the polynomial sector; stated, not claimed.)

Depends on poly, poisson, symp, xla, shifted_symp (exact inverse).
Run `python3 three_body.py`.
"""

from fractions import Fraction
from typing import List, Tuple

from poly import Poly
from poisson import canonical
import symp
import xla
from shifted_symp import invert_QQ

F = Fraction


# ---------------------------------------------------------------------------
# (A) Euler's collinear quintic, derived
# ---------------------------------------------------------------------------
def euler_accelerations_cleared():
    """Cleared accelerations A_i = x^2(1+x)^2 * a_i as polys in (x,m1,m2,m3),
    for bodies at 0, 1, 1+x with separations r12=1, r23=x, r13=1+x (G=1)."""
    x = Poly.var(0, 4); m1 = Poly.var(1, 4); m2 = Poly.var(2, 4); m3 = Poly.var(3, 4)
    one = Poly.const(1, 4)
    u = one + x                                  # 1+x
    x2, u2 = x * x, u * u
    A1 = m2 * x2 * u2 + m3 * x2                  # a1 = m2/1 + m3/(1+x)^2
    A2 = (m1 * x2 * u2).scale(-1) + m3 * u2      # a2 = -m1 + m3/x^2
    A3 = (m1 * x2).scale(-1) + (m2 * u2).scale(-1)   # a3 = -m1/(1+x)^2 - m2/x^2
    return x, (m1, m2, m3), (A1, A2, A3)


def euler_quintic_symbolic() -> Poly:
    """Central configuration <=> (a1-a2)/(x1-x2) = (a2-a3)/(x2-x3)
    <=>  P := x (A1 - A2) - (A2 - A3) = 0   (denominators cleared)."""
    x, _, (A1, A2, A3) = euler_accelerations_cleared()
    return x * (A1 - A2) - (A2 - A3)


def classical_euler_quintic() -> Poly:
    """The literature form, built independently for the identity check."""
    x = Poly.var(0, 4); m1 = Poly.var(1, 4); m2 = Poly.var(2, 4); m3 = Poly.var(3, 4)
    x2 = x * x; x3 = x2 * x; x4 = x3 * x; x5 = x4 * x
    return (x5 * (m1 + m2)
            + x4 * (m1.scale(3) + m2.scale(2))
            + x3 * (m1.scale(3) + m2)
            - x2 * (m2 + m3.scale(3))
            - x * (m2.scale(2) + m3.scale(3))
            - (m2 + m3))


def build_quintic(m1, m2, m3) -> Poly:
    """Univariate Euler quintic for concrete rational masses (coefficients
    justified by the proven symbolic identity)."""
    m1, m2, m3 = F(m1), F(m2), F(m3)
    cs = [-(m2 + m3), -(2 * m2 + 3 * m3), -(m2 + 3 * m3),
          3 * m1 + m2, 3 * m1 + 2 * m2, m1 + m2]          # degrees 0..5
    p = Poly.const(0, 1)
    xpow = Poly.const(1, 1)
    x = Poly.var(0, 1)
    for c in cs:
        p = p + xpow.scale(c)
        xpow = xpow * x
    return p


def coeff_list(p: Poly) -> List[Fraction]:
    cs = [F(0)] * (p.total_degree() + 1)
    for mono, c in p.terms.items():
        cs[mono[0]] = F(c)
    return cs


def sign_changes(cs: List[Fraction]) -> int:
    s = [c for c in cs if c != 0]
    return sum(1 for i in range(len(s) - 1) if (s[i] > 0) != (s[i + 1] > 0))


def isolate_positive_root(p: Poly, eps: Fraction = F(1, 10 ** 12)) -> Tuple[Fraction, Fraction]:
    """Certified exact bisection: returns (lo, hi) with p(lo) < 0 < p(hi),
    hi - lo < eps.  Deterministic, no floating point in the arithmetic."""
    lo = F(0)
    assert p.evaluate([lo]) < 0, "p(0) must be negative"
    hi = F(1)
    while p.evaluate([hi]) <= 0:
        hi *= 2
    while hi - lo > eps:
        mid = (lo + hi) / 2
        v = p.evaluate([mid])
        if v == 0:
            return mid, mid
        if v < 0:
            lo = mid
        else:
            hi = mid
    return lo, hi


# ---------------------------------------------------------------------------
# (C) harmonic three-body helpers
# ---------------------------------------------------------------------------
def subst_linear(P: Poly, forms: List[Poly], nv: int) -> Poly:
    """Substitute var i -> forms[i] (linear forms in a new ring of nv vars)."""
    out = Poly.const(0, nv)
    for mono, c in P.terms.items():
        term = Poly.const(c, nv)
        for v, e in enumerate(mono):
            for _ in range(e):
                term = term * forms[v]
        out = out + term
    return out


def transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]


def mat_eq(A, B) -> bool:
    return all(F(A[i][j]) == F(B[i][j]) for i in range(len(A)) for j in range(len(A[0])))


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("three_body.py  -  TIER-6 PREVIEW: exact three-body machinery self-test")
    print("=" * 84)

    # ------------------- (A) Euler quintic -------------------
    print("\n--- (A) Euler's collinear quintic, derived from Newton's law ---")
    x4, (m1, m2, m3), (A1, A2, A3) = euler_accelerations_cleared()
    T("Newton-III self-check: m1 A1 + m2 A2 + m3 A3 = 0 identically",
      (m1 * A1 + m2 * A2 + m3 * A3).is_zero())
    P = euler_quintic_symbolic()
    T("*** DERIVATION == CLASSICAL EULER QUINTIC (exact identity in x,m1,m2,m3) ***",
      (P - classical_euler_quintic()).is_zero())
    consistent = True
    for (x0, ms) in [(F(2, 3), (1, 2, 3)), (F(5, 4), (2, 3, 7))]:
        lhs = P.evaluate([x0, F(ms[0]), F(ms[1]), F(ms[2])])
        rhs = build_quintic(*ms).evaluate([x0])
        consistent = consistent and (lhs == rhs)
    T("symbolic and univariate constructions agree at sample points", consistent)

    p111 = build_quintic(1, 1, 1)
    T("equal masses: p(1) = 0 exactly (the symmetric Euler configuration)",
      p111.evaluate([F(1)]) == 0)
    divisor = Poly.var(0, 1) + Poly.const(-1, 1)          # (x - 1)
    q, r = p111.divmod_uni(divisor)
    T("exact division: q*(x-1) + r == p and r = 0",
      (q * divisor + r - p111).is_zero() and r.is_zero())
    qc = coeff_list(q)
    T("quotient = 2x^4+7x^3+11x^2+7x+2, ALL coefficients positive",
      qc == [F(2), F(7), F(11), F(7), F(2)] and all(c > 0 for c in qc))
    T("=> Descartes count 0 on the quotient: x = 1 is the UNIQUE positive root (PROOF)",
      sign_changes(qc) == 0)

    T("positive masses (1,2,3),(2,3,7),(5,1,4): exactly ONE sign change each (Moulton)",
      all(sign_changes(coeff_list(build_quintic(*ms))) == 1
          for ms in [(1, 2, 3), (2, 3, 7), (5, 1, 4)]))

    p123 = build_quintic(1, 2, 3)
    lo, hi = isolate_positive_root(p123)
    T("masses (1,2,3): root isolated, certified  p(lo) < 0 < p(hi),  width < 10^-12",
      p123.evaluate([lo]) < 0 and p123.evaluate([hi]) > 0 and hi - lo < F(1, 10 ** 12))
    T("the (1,2,3) ratio exceeds 1 (p(1) = -14 < 0): asymmetric configuration",
      p123.evaluate([F(1)]) == F(-14) and lo > 1)
    print(f"      isolated Euler ratio r23/r12 for masses (1,2,3):  x = {float((lo+hi)/2):.12f}")

    # ------------------- (B) Lagrange equilateral identity -------------------
    print("\n--- (B) Lagrange equilateral: the centrality identity (9 variables) ---")
    # vars: x1,x2,x3 = 0..2 ; y1,y2,y3 = 3..5 ; m1,m2,m3 = 6..8
    pos = lambda i, c: Poly.var(c * 3 + i, 9)
    mm = [Poly.var(6 + k, 9) for k in range(3)]
    Mtot = mm[0] + mm[1] + mm[2]
    ident = True
    for i in range(3):
        for c in range(2):
            lhs = Poly.const(0, 9)
            for j in range(3):
                if j != i:
                    lhs = lhs + mm[j] * (pos(j, c) - pos(i, c))
            rhs = sum((mm[j] * pos(j, c) for j in range(3)), Poly.const(0, 9)) - Mtot * pos(i, c)
            ident = ident and (lhs - rhs).is_zero()
    T("*** sum_{j!=i} m_j (r_j - r_i) = M (r_cm - r_i): all 6 components, identically ***",
      ident)
    print("      => equal mutual distances d  =>  a_i = (GM/d^3)(r_cm - r_i):")
    print("         the equilateral triangle is central for ALL masses (Lagrange 1772).")
    lhs10 = sum((mm[j] * (pos(j, 0) - pos(1, 0)) for j in [0, 2]), Poly.const(0, 9))
    rhs_bad = sum((mm[j] * pos(j, 0) for j in range(3)), Poly.const(0, 9)) - (Mtot + mm[0]) * pos(1, 0)
    T("teeth: perturbing M -> M + m1 breaks the identity", not (lhs10 - rhs_bad).is_zero())

    # ------------------- (C) harmonic three-body -------------------
    print("\n--- (C) harmonic three-body (planar, equal masses): Liouville certificate ---")
    # old vars: q = (x1,x2,x3,y1,y2,y3) = 0..5 ; p = (px1..3, py1..3) = 6..11
    P1 = canonical(6)
    v = lambda i: Poly.var(i, 12)
    Tkin = sum((v(6 + k) * v(6 + k) for k in range(6)), Poly.const(0, 12)).scale(F(1, 2))
    Vpot = Poly.const(0, 12)
    for c in range(2):
        o = c * 3
        for (i, j) in [(0, 1), (0, 2), (1, 2)]:
            d = v(o + i) - v(o + j)
            Vpot = Vpot + d * d
    Vpot = Vpot.scale(F(1, 2))
    H = Tkin + Vpot
    Px = v(6) + v(7) + v(8)
    Py = v(9) + v(10) + v(11)
    L = sum((v(i) * v(9 + i) - v(3 + i) * v(6 + i) for i in range(3)), Poly.const(0, 12))
    T("{H,Px} = 0 and {H,Py} = 0 (translation symmetry)",
      P1.bracket(H, Px).is_zero() and P1.bracket(H, Py).is_zero())
    T("{H,L} = 0 (rotation symmetry)", P1.bracket(H, L).is_zero())
    T("Euclidean algebra: {L,Px}=Py, {L,Py}=-Px, {Px,Py}=0",
      (P1.bracket(L, Px) - Py).is_zero()
      and (P1.bracket(L, Py) + Px).is_zero()
      and P1.bracket(Px, Py).is_zero())

    # Jacobi transformation, certified canonical
    A = [[F(1), F(-1), F(0)], [F(-1, 2), F(-1, 2), F(1)], [F(1, 3), F(1, 3), F(1, 3)]]
    Ainv = invert_QQ(A)
    T("A A^{-1} = I exactly (Jacobi-coordinate matrix inverted over Q)",
      mat_eq(xla.matmul(A, Ainv), [[1 if i == j else 0 for j in range(3)] for i in range(3)]))
    Mbig = [[F(0)] * 12 for _ in range(12)]
    for c in range(2):                       # Q = (A (+) A) q
        for i in range(3):
            for j in range(3):
                Mbig[c * 3 + i][c * 3 + j] = A[i][j]
    for c in range(2):                       # P = ((A^{-1})^T (+) same) p
        for i in range(3):
            for j in range(3):
                Mbig[6 + c * 3 + i][6 + c * 3 + j] = Ainv[j][i]
    J = symp.standard_form(6)
    T("*** M^T J M = J exactly: the Jacobi transformation is CANONICAL ***",
      mat_eq(xla.matmul(xla.matmul(transpose(Mbig), J), Mbig), J))

    # substitution old -> new, decoupling
    forms: List[Poly] = [Poly.const(0, 12)] * 12
    for c in range(2):
        for i in range(3):
            forms[c * 3 + i] = sum((Poly.var(c * 3 + j, 12).scale(Ainv[i][j]) for j in range(3)),
                                   Poly.const(0, 12))                       # q_old = A^{-1} Q
            forms[6 + c * 3 + i] = sum((Poly.var(6 + c * 3 + j, 12).scale(A[j][i]) for j in range(3)),
                                       Poly.const(0, 12))                   # p_old = A^T P
    Hnew = subst_linear(H, forms, 12)
    hmodes: List[Poly] = []
    for c in range(2):
        o, po = c * 3, 6 + c * 3
        rho1, rho2 = v(o), v(o + 1)
        pi1, pi2, piR = v(po), v(po + 1), v(po + 2)
        hmodes += [pi1 * pi1 + (rho1 * rho1).scale(F(3, 4)),
                   (pi2 * pi2).scale(F(3, 4)) + rho2 * rho2,
                   (piR * piR).scale(F(1, 6))]
    T("*** H decouples: H' = sum of 6 one-dimensional modes (exact identity) ***",
      (Hnew - sum(hmodes, Poly.const(0, 12))).is_zero())
    T("angular momentum is FORM-INVARIANT under the Jacobi transformation",
      (subst_linear(L, forms, 12) - L).is_zero())
    P2 = canonical(6)
    T("involutive family: all 15 pairwise mode brackets vanish",
      all(P2.bracket(hmodes[a], hmodes[b]).is_zero()
          for a in range(6) for b in range(a + 1, 6)))
    T("=> 6 independent commuting integrals summing to H: LIOUVILLE INTEGRABLE",
      all(P2.bracket(Hnew, h).is_zero() for h in hmodes))

    # ------------------- (D) virial / Lagrange-Jacobi -------------------
    print("\n--- (D) Lagrange-Jacobi / virial identity (polynomial sector) ---")
    Imom = sum((v(j) * v(j) for j in range(6)), Poly.const(0, 12))
    Idot = P1.bracket(Imom, H)
    Iddot = P1.bracket(Idot, H)
    T("d^2I/dt^2 = {{I,H},H} = 4T - 4V exactly (degree-2 potential)",
      (Iddot - Tkin.scale(4) + Vpot.scale(4)).is_zero())
    T("Euler homogeneity: sum_q q dV/dq = 2V (independent check)",
      (sum((v(j) * Vpot.diff(j) for j in range(6)), Poly.const(0, 12)) - Vpot.scale(2)).is_zero())

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  THREE_BODY TIER-6 PREVIEW CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
