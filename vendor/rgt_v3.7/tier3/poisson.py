#!/usr/bin/env python3
from __future__ import annotations
"""poisson.py - TIER-3 functor: Poisson geometry (exact, over Q).
=========================================================================
A Poisson structure on the polynomial algebra Q[x_0,...,x_{n-1}] is an
antisymmetric bivector  π = Σ_{i<j} π^{ij}(x) ∂_i ∧ ∂_j  giving the bracket

        {f, g} = Σ_{i,j} π^{ij}(x) · ∂_i f · ∂_j g ,

which is automatically antisymmetric and a derivation (Leibniz) in each slot.
It is a genuine Poisson bracket iff the Jacobi identity holds, equivalently iff
the Schouten-Nijenhuis self-bracket [π, π] vanishes.

Where symp handles the CONSTANT (canonical Darboux) bracket, poisson handles
GENERAL — in particular NONLINEAR — structures, foremost the LIE-POISSON
structure on the dual g* of a Lie algebra:  {x_i, x_j} = Σ_k f^k_{ij} x_k,
whose Jacobi identity is exactly the Jacobi identity of g.

Verified (exact over Q):
  - Lie-Poisson of su(2): {x_i,x_j} = ε_{ijk} x_k, antisymmetric, JACOBI holds;
  - the quadratic Casimir x_0^2+x_1^2+x_2^2 is central: {C, x_i} = 0;
  - a non-Jacobi bracket fails the Jacobi test (teeth);
  - Leibniz rule {f, gh} = {f,g}h + g{f,h};
  - canonical {q, p} = 1 reproduces Hamilton's equations; sl(2,R) Lie-Poisson + Casimir.

Depends on poly, lie.  Run `python3 poisson.py`.
"""

from fractions import Fraction
from itertools import combinations
from typing import List

from poly import Poly
from lie import LieAlgebra, su2, sl2R


class PoissonStructure:
    """Poisson bracket from an antisymmetric bivector pi[i][j] (each a Poly)."""

    def __init__(self, nvars: int, pi: List[List[Poly]]):
        self.n = nvars
        self.pi = pi

    def coord(self, i: int) -> Poly:
        return Poly.var(i, self.n)

    def bracket(self, f: Poly, g: Poly) -> Poly:
        out = Poly.const(0, self.n)
        for i in range(self.n):
            df = f.diff(i)
            if df.is_zero():
                continue
            for j in range(self.n):
                pij = self.pi[i][j]
                if pij.is_zero():
                    continue
                dg = g.diff(j)
                if dg.is_zero():
                    continue
                out = out + pij * df * dg
        return out

    def jacobiator(self, f: Poly, g: Poly, h: Poly) -> Poly:
        b = self.bracket
        return (b(b(f, g), h) + b(b(g, h), f) + b(b(h, f), g))

    def is_poisson(self) -> bool:
        """Jacobi on all coordinate triples (sufficient, by Leibniz)."""
        for i, j, k in combinations(range(self.n), 3):
            if not self.jacobiator(self.coord(i), self.coord(j), self.coord(k)).is_zero():
                return False
        return True

    def is_casimir(self, c: Poly) -> bool:
        """C is Casimir iff {C, x_i} = 0 for every coordinate."""
        return all(self.bracket(c, self.coord(i)).is_zero() for i in range(self.n))


def lie_poisson(g: LieAlgebra) -> PoissonStructure:
    """The linear Lie-Poisson structure on g*:  pi^{ij} = Σ_k f^k_{ij} x_k."""
    n = g.dim
    pi = [[Poly.const(0, n) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            term = Poly.const(0, n)
            for k in range(n):
                c = g.f[i][j][k]
                if c != 0:
                    term = term + Poly.var(k, n).scale(c)
            pi[i][j] = term
    return PoissonStructure(n, pi)


def canonical(n_pairs: int) -> PoissonStructure:
    """Canonical (Darboux) structure on (q_0..,p_0..): {q_i, p_i} = 1, constant."""
    n = 2 * n_pairs
    pi = [[Poly.const(0, n) for _ in range(n)] for _ in range(n)]
    for i in range(n_pairs):
        pi[i][n_pairs + i] = Poly.const(1, n)
        pi[n_pairs + i][i] = Poly.const(-1, n)
    return PoissonStructure(n, pi)


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("poisson.py  -  TIER-3 Poisson geometry self-test")
    print("=" * 84)

    print("\n--- Lie-Poisson structure on su(2)* ---")
    P = lie_poisson(su2())
    x0, x1, x2 = P.coord(0), P.coord(1), P.coord(2)
    # {x_0, x_1} = x_2  (structure constants ε_{012}=1)
    T("{x_0, x_1} = x_2", P.bracket(x0, x1) == x2)
    T("{x_1, x_2} = x_0", P.bracket(x1, x2) == x0)
    T("antisymmetry {x_0,x_1} = -{x_1,x_0}", P.bracket(x0, x1) == P.bracket(x1, x0).scale(-1))
    T("*** JACOBI identity holds (⇔ su(2) is a Lie algebra) ***", P.is_poisson())

    print("\n--- the quadratic Casimir is central ---")
    C = x0 * x0 + x1 * x1 + x2 * x2
    T("{C, x_i} = 0 for all i  (C = x_0^2+x_1^2+x_2^2 is Casimir)", P.is_casimir(C))
    T("a non-Casimir (x_0) is NOT central", not P.is_casimir(x0))

    print("\n--- Leibniz rule (derivation property) ---")
    f, g, h = x0, x1, x2
    lhs = P.bracket(f, g * h)
    rhs = P.bracket(f, g) * h + g * P.bracket(f, h)
    T("{f, gh} = {f,g}h + g{f,h}", lhs == rhs)

    print("\n--- teeth: a non-Jacobi bracket fails the Jacobi test ---")
    fake = LieAlgebra.from_structure_constants(
        3, [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 0, 1)], "non-Jacobi")
    T("non-Jacobi Lie-Poisson structure fails Jacobi", not lie_poisson(fake).is_poisson())

    print("\n--- canonical (Darboux) structure {q,p} = 1 ---")
    K = canonical(1)                  # vars: q=0, p=1
    q, p = K.coord(0), K.coord(1)
    T("{q, p} = 1", K.bracket(q, p) == Poly.const(1, 2))
    T("Jacobi holds for the canonical structure", K.is_poisson())
    half = Fraction(1, 2)
    H = (p * p + q * q).scale(half)
    T("{H, q} = -p  (Hamilton: dq/dt = ∂H/∂p)", K.bracket(H, q) == p.scale(-1))
    T("{H, p} =  q  (Hamilton: dp/dt = -∂H/∂q)", K.bracket(H, p) == q)

    print("\n--- sl(2,R) Lie-Poisson + Casimir ---")
    Ps = lie_poisson(sl2R())
    T("sl(2,R) Lie-Poisson satisfies Jacobi", Ps.is_poisson())
    # sl(2,R) basis e=0,f=1,h=2; Casimir = h^2/4 + (ef+fe)/2 ~ on g* : (x_2)^2 + 4 x_0 x_1 (a Casimir)
    e_, f_, h_ = Ps.coord(0), Ps.coord(1), Ps.coord(2)
    Cas = h_ * h_ + (e_ * f_).scale(4)
    T("sl(2,R) Casimir x_2^2 + 4 x_0 x_1 is central", Ps.is_casimir(Cas))

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  POISSON TIER-3 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
