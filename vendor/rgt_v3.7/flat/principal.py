#!/usr/bin/env python3
from __future__ import annotations
"""principal.py - TIER-3 functor: principal G-bundles & gauge curvature (exact, over Q).
=========================================================================
A connection on a trivial principal G-bundle over R^n is a Lie-algebra-valued
1-form A = A^a_mu(x) T_a dx^mu.  Its curvature (field strength) is

    F^a_{mu nu} = d_mu A^a_nu - d_nu A^a_mu + f^a_{bc} A^b_mu A^c_nu ,

(the structure constants come from `lie`: f^a_{bc} = g.f[b][c][a], the coefficient
of e_a in [e_b, e_c]).  The Bianchi identity is the covariant exterior derivative

    (DF)^a_{rho mu nu} = d_rho F^a_{mu nu} + d_mu F^a_{nu rho} + d_nu F^a_{rho mu}
        + f^a_{bc}( A^b_rho F^c_{mu nu} + A^b_mu F^c_{nu rho} + A^b_nu F^c_{rho mu} ) = 0,

a nontrivial 3-form identity (so the SU(2) tests run in dimension >= 3).  The
Yang-Mills Lagrangian density is  1/4 sum_{a,mu,nu} (F^a_{mu nu})^2.

Verified (exact over Q, polynomial connections):
  - U(1) Maxwell: A_1 = x_0 gives a constant nonzero F_{01}, nonzero YM density;
  - pure/zero connection: F = 0, YM density 0;
  - SU(2) CONSTANT connection A^a_mu = delta^a_mu: F is nonzero (pure commutator),
    and the Bianchi identity holds;
  - SU(2) NONCONSTANT connection where BOTH d A and [A,A] are individually nonzero:
    the Bianchi identity still holds exactly (the real "teeth": not tautological);
  - tampering with one curvature component makes the Bianchi residual nonzero.

Depends on poly, lie.  Run `python3 principal.py`.
"""

from fractions import Fraction
from itertools import combinations
from typing import List

from poly import Poly
from lie import LieAlgebra, su2, abelian


def curvature(A: List[List[Poly]], g: LieAlgebra, n: int) -> List[List[List[Poly]]]:
    """F[a][mu][nu] = d_mu A^a_nu - d_nu A^a_mu + f^a_{bc} A^b_mu A^c_nu.
    A is indexed A[mu][a] (spacetime mu in 0..n-1, algebra a in 0..dim-1)."""
    d = g.dim
    F = [[[Poly.const(0, n) for _ in range(n)] for _ in range(n)] for _ in range(d)]
    for a in range(d):
        for mu in range(n):
            for nu in range(n):
                term = A[nu][a].diff(mu) - A[mu][a].diff(nu)
                for b in range(d):
                    for c in range(d):
                        f = g.f[b][c][a]
                        if f != 0:
                            term = term + (A[mu][b] * A[nu][c]).scale(f)
                F[a][mu][nu] = term
    return F


def bianchi_residual(A: List[List[Poly]], F: List[List[List[Poly]]],
                     g: LieAlgebra, n: int) -> Poly:
    """Return a nonzero residual if DF != 0 on some component triple; else zero.
    Taking F as an explicit argument lets a test tamper with it (teeth)."""
    d = g.dim
    for a in range(d):
        for rho, mu, nu in combinations(range(n), 3):
            dF = (F[a][mu][nu].diff(rho) + F[a][nu][rho].diff(mu) + F[a][rho][mu].diff(nu))
            AF = Poly.const(0, n)
            for b in range(d):
                for c in range(d):
                    f = g.f[b][c][a]
                    if f != 0:
                        AF = AF + (A[rho][b] * F[c][mu][nu]
                                   + A[mu][b] * F[c][nu][rho]
                                   + A[nu][b] * F[c][rho][mu]).scale(f)
            res = dF + AF
            if not res.is_zero():
                return res
    return Poly.const(0, n)


def yang_mills_density(F: List[List[List[Poly]]], g: LieAlgebra, n: int) -> Poly:
    """L = 1/4 sum_{a,mu,nu} (F^a_{mu nu})^2  (Euclidean metric)."""
    d = g.dim
    acc = Poly.const(0, n)
    for a in range(d):
        for mu in range(n):
            for nu in range(n):
                acc = acc + F[a][mu][nu] * F[a][mu][nu]
    return acc.scale(Fraction(1, 4))


def _zeroA(g: LieAlgebra, n: int) -> List[List[Poly]]:
    return [[Poly.const(0, n) for _ in range(g.dim)] for _ in range(n)]


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("principal.py  -  TIER-3 principal bundle / gauge curvature self-test")
    print("=" * 84)

    print("\n--- U(1) Maxwell on R^3: A_1 = x_0 ---")
    u1 = abelian(1); n = 3
    A = _zeroA(u1, n)
    A[1][0] = Poly.var(0, n)              # A^0_1 = x_0
    F = curvature(A, u1, n)
    T("F_{01} = d_0 A_1 - d_1 A_0 = 1 (constant field strength)",
      F[0][0][1] == Poly.const(1, n) and F[0][1][0] == Poly.const(-1, n))
    T("Yang-Mills density = 1/2 (nonzero)", yang_mills_density(F, u1, n) == Poly.const(Fraction(1, 2), n))
    T("Bianchi identity holds (abelian, constant F)", bianchi_residual(A, F, u1, n).is_zero())

    print("\n--- zero connection: flat ---")
    Az = _zeroA(u1, n); Fz = curvature(Az, u1, n)
    T("F = 0 for the zero connection", all(Fz[0][mu][nu].is_zero() for mu in range(n) for nu in range(n)))
    T("Yang-Mills density = 0", yang_mills_density(Fz, u1, n).is_zero())

    print("\n--- SU(2) CONSTANT connection A^a_mu = delta^a_mu on R^3 ---")
    g = su2(); n = 3
    Ac = _zeroA(g, n)
    for mu in range(3):
        Ac[mu][mu] = Poly.const(1, n)     # A^a_mu = delta^a_mu
    Fc = curvature(Ac, g, n)
    # F^a_{mu nu} = f^a_{mu nu} (pure commutator); e.g. F^2_{01} = eps_{01 2} = 1
    T("curvature is nonzero (from the commutator [A,A])",
      any(not Fc[a][mu][nu].is_zero() for a in range(3) for mu in range(3) for nu in range(3)))
    T("F^2_{01} = 1 (= structure constant eps_{012})", Fc[2][0][1] == Poly.const(1, n))
    T("*** Bianchi identity holds for the constant SU(2) connection ***",
      bianchi_residual(Ac, Fc, g, n).is_zero())

    print("\n--- SU(2) NONCONSTANT connection: both dA and [A,A] active ---")
    An = _zeroA(g, n)
    An[1][0] = Poly.var(2, n)             # A^0_1 = x_2
    An[2][1] = Poly.var(0, n)             # A^1_2 = x_0
    An[0][2] = Poly.var(1, n)             # A^2_0 = x_1
    Fn = curvature(An, g, n)
    # derivative term present: d_2 A^0_1 = 1, so the linear part of F^0_{21} is nonzero
    dA_part = An[1][0].diff(2)
    T("derivative term dA is individually nonzero (not a constant connection)",
      not dA_part.is_zero())
    # commutator term present: e.g. F^2_{01} contains f^2_{bc} A^b_0 A^c_1
    T("curvature has genuine polynomial (nonconstant) entries",
      any(Fn[a][mu][nu].total_degree() >= 1 for a in range(3) for mu in range(3) for nu in range(3)))
    T("*** Bianchi identity holds for the NONCONSTANT SU(2) connection ***",
      bianchi_residual(An, Fn, g, n).is_zero())

    print("\n--- teeth: tampering with the curvature breaks Bianchi ---")
    Ft = [[[Fn[a][mu][nu] for nu in range(n)] for mu in range(n)] for a in range(g.dim)]
    Ft[0][0][1] = Ft[0][0][1] + Poly.var(0, n) * Poly.var(0, n)   # corrupt one component
    T("tampered curvature yields a nonzero Bianchi residual",
      not bianchi_residual(An, Ft, g, n).is_zero())

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  PRINCIPAL TIER-3 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
