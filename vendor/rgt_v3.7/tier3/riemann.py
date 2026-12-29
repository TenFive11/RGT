#!/usr/bin/env python3
from __future__ import annotations
"""riemann.py - TIER-3 functor: Riemannian geometry (exact, over Q(x)).
=========================================================================
A metric g_ij(x) whose components are rational functions of the coordinates.
Computes the Levi-Civita connection and curvature EXACTLY (no floating point):

    Gamma^k_{ij} = 1/2 g^{kl} ( d_i g_{jl} + d_j g_{il} - d_l g_{ij} )
    R^r_{s mu nu} = d_mu Gamma^r_{nu s} - d_nu Gamma^r_{mu s}
                    + Gamma^r_{mu l} Gamma^l_{nu s} - Gamma^r_{nu l} Gamma^l_{mu s}
    Ric_{s nu} = R^r_{s r nu} ,   R = g^{s nu} Ric_{s nu} .

THE HEADLINE: the Poincaré half-plane metric (dx^2 + dy^2)/y^2 has, computed
exactly as rational functions, scalar curvature R = -2 (Gauss curvature -1),
is Einstein (Ric = -g), and satisfies the curvature symmetries -- the suite's
first piece of honest differential geometry on a curved space.

Verified (exact over Q(x)):
  - Euclidean metric: all curvature tensors vanish, Bianchi holds;
  - a non-diagonal CONSTANT metric [[2,1],[1,1]] is flat (exercises the inverse);
  - Poincaré half-plane: g g^{-1} = I; R = -2; Ric = -g (Einstein);
    antisymmetry R^r_{s mu nu} = -R^r_{s nu mu}; first Bianchi (cyclic sum) = 0.

Depends on ratfunc (hence poly).  Run `python3 riemann.py`.
"""

from fractions import Fraction
from typing import List

from poly import Poly
from ratfunc import RationalFunction as RF, rational_matrix_inverse


class RiemannianMetric:
    def __init__(self, n: int, g: List[List[RF]]):
        self.n = n
        self.g = g
        for i in range(n):
            for j in range(n):
                if not (g[i][j] == g[j][i]):
                    raise ValueError("metric must be symmetric")
        gi = rational_matrix_inverse(g)
        if gi is None:
            raise ValueError("metric is degenerate (non-invertible)")
        self.gi = gi
        self._Gamma = None
        self._Riem = None

    def _z(self):
        return RF.zero(self.n)

    def christoffel(self):
        """Gamma[k][i][j] = Gamma^k_{ij}."""
        if self._Gamma is not None:
            return self._Gamma
        n, g, gi = self.n, self.g, self.gi
        G = [[[self._z() for _ in range(n)] for _ in range(n)] for _ in range(n)]
        half = Fraction(1, 2)
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    s = self._z()
                    for l in range(n):
                        term = g[j][l].diff(i) + g[i][l].diff(j) - g[i][j].diff(l)
                        s = s + gi[k][l] * term
                    G[k][i][j] = s.scale(half)
        self._Gamma = G
        return G

    def riemann(self):
        """R[r][s][mu][nu] = R^r_{s mu nu}."""
        if self._Riem is not None:
            return self._Riem
        n = self.n
        G = self.christoffel()
        R = [[[[self._z() for _ in range(n)] for _ in range(n)] for _ in range(n)] for _ in range(n)]
        for r in range(n):
            for s in range(n):
                for mu in range(n):
                    for nu in range(n):
                        term = G[r][nu][s].diff(mu) - G[r][mu][s].diff(nu)
                        for l in range(n):
                            term = term + G[r][mu][l] * G[l][nu][s] - G[r][nu][l] * G[l][mu][s]
                        R[r][s][mu][nu] = term
        self._Riem = R
        return R

    def ricci(self):
        n = self.n
        R = self.riemann()
        Ric = [[self._z() for _ in range(n)] for _ in range(n)]
        for s in range(n):
            for nu in range(n):
                acc = self._z()
                for r in range(n):
                    acc = acc + R[r][s][r][nu]
                Ric[s][nu] = acc
        return Ric

    def scalar_curvature(self) -> RF:
        n = self.n
        Ric = self.ricci()
        acc = self._z()
        for s in range(n):
            for nu in range(n):
                acc = acc + self.gi[s][nu] * Ric[s][nu]
        return acc

    def first_bianchi_holds(self) -> bool:
        """R^r_{s mu nu} + R^r_{mu nu s} + R^r_{nu s mu} = 0 for all indices."""
        n = self.n
        R = self.riemann()
        for r in range(n):
            for s in range(n):
                for mu in range(n):
                    for nu in range(n):
                        if not (R[r][s][mu][nu] + R[r][mu][nu][s] + R[r][nu][s][mu]).is_zero():
                            return False
        return True

    def antisymmetry_holds(self) -> bool:
        """R^r_{s mu nu} = -R^r_{s nu mu}."""
        n = self.n
        R = self.riemann()
        for r in range(n):
            for s in range(n):
                for mu in range(n):
                    for nu in range(n):
                        if not (R[r][s][mu][nu] + R[r][s][nu][mu]).is_zero():
                            return False
        return True


# --- standard metrics ---
def euclidean(n: int) -> RiemannianMetric:
    g = [[RF.const(1 if i == j else 0, n) for j in range(n)] for i in range(n)]
    return RiemannianMetric(n, g)

def poincare_half_plane() -> RiemannianMetric:
    """(dx^2 + dy^2)/y^2, coordinates (x=0, y=1)."""
    n = 2
    y = Poly.var(1, n); one = Poly.const(1, n)
    inv_y2 = RF(one, y * y)
    g = [[inv_y2, RF.zero(n)], [RF.zero(n), inv_y2]]
    return RiemannianMetric(n, g)

def constant_nondiagonal() -> RiemannianMetric:
    """A constant non-diagonal metric [[2,1],[1,1]] -- flat, exercises the inverse."""
    n = 2
    g = [[RF.const(2, n), RF.const(1, n)], [RF.const(1, n), RF.const(1, n)]]
    return RiemannianMetric(n, g)


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("riemann.py  -  TIER-3 Riemannian geometry self-test")
    print("=" * 84)

    print("\n--- Euclidean R^2: flat ---")
    eu = euclidean(2)
    G = eu.christoffel()
    T("Christoffel symbols all vanish", all(G[k][i][j].is_zero()
        for k in range(2) for i in range(2) for j in range(2)))
    Rm = eu.riemann()
    T("Riemann tensor vanishes", all(Rm[r][s][m][n].is_zero()
        for r in range(2) for s in range(2) for m in range(2) for n in range(2)))
    T("scalar curvature = 0", eu.scalar_curvature().is_zero())
    T("first Bianchi holds", eu.first_bianchi_holds())

    print("\n--- constant non-diagonal metric [[2,1],[1,1]]: flat (exercises inverse) ---")
    cnd = constant_nondiagonal()
    # verify g g^{-1} = I
    n = 2
    prod_ok = True
    for i in range(n):
        for j in range(n):
            acc = RF.zero(n)
            for k in range(n):
                acc = acc + cnd.g[i][k] * cnd.gi[k][j]
            target = RF.one(n) if i == j else RF.zero(n)
            if not (acc == target):
                prod_ok = False
    T("g g^{-1} = I (non-diagonal inverse correct)", prod_ok)
    T("constant metric is flat: scalar curvature = 0", cnd.scalar_curvature().is_zero())

    print("\n--- THE HEADLINE: Poincaré half-plane (dx^2+dy^2)/y^2 ---")
    P = poincare_half_plane()
    n = 2
    # g g^{-1} = I
    prod_ok = True
    for i in range(n):
        for j in range(n):
            acc = RF.zero(n)
            for k in range(n):
                acc = acc + P.g[i][k] * P.gi[k][j]
            if not (acc == (RF.one(n) if i == j else RF.zero(n))):
                prod_ok = False
    T("g g^{-1} = I", prod_ok)
    # Christoffel spot-check: Gamma^x_{xy} = -1/y  (x=0,y=1)
    G = P.christoffel()
    y = Poly.var(1, n); one = Poly.const(1, n)
    T("Gamma^x_{xy} = -1/y", G[0][0][1] == RF(Poly.const(-1, n), y))
    T("Gamma^y_{xx} = 1/y",  G[1][0][0] == RF(one, y))
    T("Gamma^y_{yy} = -1/y", G[1][1][1] == RF(Poly.const(-1, n), y))
    T("*** scalar curvature R = -2 (Gauss curvature -1) ***",
      P.scalar_curvature() == RF.const(-2, n))
    # Einstein: Ric = -g  (in 2D, Ric = (R/2) g = -g)
    Ric = P.ricci()
    T("Einstein condition Ric = -g  (Ric_ij = -g_ij)",
      all(Ric[i][j] == P.g[i][j].scale(-1) for i in range(2) for j in range(2)))
    T("curvature antisymmetry R^r_{s mu nu} = -R^r_{s nu mu}", P.antisymmetry_holds())
    T("first Bianchi identity (cyclic sum) = 0", P.first_bianchi_holds())

    print("\n--- teeth: a degenerate metric is rejected ---")
    try:
        RiemannianMetric(2, [[RF.const(1, 2), RF.const(1, 2)],
                             [RF.const(1, 2), RF.const(1, 2)]])  # det 0
        T("degenerate metric rejected", False)
    except ValueError:
        T("degenerate metric rejected (det = 0)", True)

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  RIEMANN TIER-3 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
