#!/usr/bin/env python3
from __future__ import annotations
"""ce.py - TIER-1 functor: Chevalley-Eilenberg Lie algebra cohomology.
=========================================================================
The first Tier-1 functor built entirely on the Tier-0 substrate, proving the
shared IR carries a second functor as rigorously as it carries BV:

        lie  ->  gring (exterior algebra + GradedDerivation)  ->  cx  ->  xla

For a Lie algebra g with trivial coefficients, the CE cochain complex is the
exterior algebra on the dual,  C^k = Lambda^k(g^*),  with differential

        d theta^c = -1/2  sum_{a,b} f^c_{ab}  theta^a theta^b      (extended as an
                                                                    odd derivation)

and H^*(g) = H^*(CE).  Nilpotency d^2 = 0 is exactly the Jacobi identity for g.

The algebra is built over Q (the 1/2 is exact); the *homology* coefficient ring
is selectable -- 'QQ' (default; Betti numbers), 'ZZ' (Betti + torsion of the
integer CE complex), or ('GF', p) -- since the canonical-monomial coefficients
come out integral (the antisymmetric double sum cancels the 1/2).

Depends on lie, gring, cx (hence xla).  Run `python3 ce.py`.
"""

from fractions import Fraction
from itertools import combinations
from typing import Dict, List, Optional, Tuple, Union

import cx
from gring import GradedAlgebra, GradedDerivation, Poly, QQ
from lie import LieAlgebra, abelian, su2, sl2R, A2_sl3R

Coeff = Union[str, Tuple[str, int]]


class CEComplex:
    """Chevalley-Eilenberg cochain complex of a Lie algebra (trivial coefficients)."""

    def __init__(self, g: LieAlgebra, coeff: Coeff = 'QQ'):
        self.g = g
        self.coeff = coeff
        n = g.dim
        self.alg = GradedAlgebra(QQ, n_deg=1)          # over Q so the 1/2 is exact
        self.theta = [self.alg.register(f"th{a}", parity=1, degree=(1,), index=(a,))
                      for a in range(n)]
        # CE differential seed on the generators
        seed: Dict[int, Poly] = {}
        for c in range(n):
            expr = self.alg.zero()
            for a in range(n):
                for b in range(n):
                    fc = g.f[a][b][c]
                    if fc:
                        expr = expr + (self.alg.var(self.theta[a]) *
                                       self.alg.var(self.theta[b])).scale(Fraction(-1, 2) * fc)
            seed[self.theta[c].gid] = expr
        self.d = GradedDerivation(self.alg, seed, parity=1)
        # wedge-monomial bases for each degree 0..n
        self.bases: Dict[int, List[Poly]] = {0: [self.alg.one()]}
        for k in range(1, n + 1):
            self.bases[k] = [self._wedge(combo) for combo in combinations(range(n), k)]
        self.complex = cx.complex_from_differential(
            self.alg, self.d.apply, self.bases, direction=+1, coeff=coeff, strict=True)

    def _wedge(self, combo: Tuple[int, ...]) -> Poly:
        p = self.alg.one()
        for a in combo:
            p = p * self.alg.var(self.theta[a])
        return p

    def is_valid(self) -> bool:
        """d^2 = 0  <=>  the Jacobi identity holds for g."""
        return self.complex.is_complex()

    def cohomology(self) -> Dict[int, cx.Homology]:
        return self.complex.all_homology()

    def betti_numbers(self) -> Dict[int, int]:
        return self.complex.betti_numbers()

    def poincare_polynomial(self) -> List[int]:
        """[b_0, b_1, ..., b_n] (coefficients of the Poincare polynomial in t)."""
        b = self.betti_numbers()
        return [b.get(k, 0) for k in range(self.g.dim + 1)]

    def euler_characteristic(self) -> int:
        return self.complex.euler_characteristic()


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("ce.py  -  TIER-1 Chevalley-Eilenberg cohomology self-test")
    print("=" * 84)

    # abelian: H*(R^n) = exterior algebra -> Betti numbers are binomial(n,k)
    print("\n--- abelian Lie algebras: H* = exterior algebra (binomial Betti numbers) ---")
    ce2 = CEComplex(abelian(2))
    T("abelian(2): valid complex (d=0)", ce2.is_valid())
    T("abelian(2): Poincare (1,2,1)", ce2.poincare_polynomial() == [1, 2, 1])
    ce3 = CEComplex(abelian(3))
    T("abelian(3): Poincare (1,3,3,1)", ce3.poincare_polynomial() == [1, 3, 3, 1])
    T("abelian(3): Euler characteristic 0", ce3.euler_characteristic() == 0)

    # su(2): simple -> H* = exterior algebra on one degree-3 class -> (1,0,0,1)
    print("\n--- simple Lie algebras (Whitehead: H^1 = H^2 = 0) ---")
    su = CEComplex(su2())
    T("su(2): nilpotent d  <=>  Jacobi", su.is_valid())
    T("su(2): Poincare (1,0,0,1)  [generator in degree 3]",
      su.poincare_polynomial() == [1, 0, 0, 1])
    T("su(2): H^1 = H^2 = 0 (Whitehead lemmas)",
      su.betti_numbers()[1] == 0 and su.betti_numbers()[2] == 0)
    sl = CEComplex(sl2R())
    T("sl(2,R): Poincare (1,0,0,1)", sl.poincare_polynomial() == [1, 0, 0, 1])

    # A2 = sl(3,R): rank-2 simple -> H* = Lambda(x_3, x_5),  (1+t^3)(1+t^5)
    print("\n--- A2 = sl(3,R): the rank-2 test, H* = Lambda(x_3, x_5) ---")
    a2 = CEComplex(A2_sl3R())
    T("A2: nilpotent d  <=>  Jacobi", a2.is_valid())
    T("A2: Poincare (1+t^3)(1+t^5) = 1 + t^3 + t^5 + t^8",
      a2.poincare_polynomial() == [1, 0, 0, 1, 0, 1, 0, 0, 1])
    T("A2: Euler characteristic 0", a2.euler_characteristic() == 0)

    # coefficient flexibility: abelian over GF(2) (d = 0 -> still binomial dims)
    print("\n--- coefficient flexibility ---")
    ce2_f2 = CEComplex(abelian(2), coeff=('GF', 2))
    T("abelian(2) over GF(2): dims (1,2,1)", ce2_f2.poincare_polynomial() == [1, 2, 1])

    # teeth: a non-Jacobi antisymmetric bracket fails d^2 = 0
    print("\n--- teeth: Jacobi failure is detected as d^2 != 0 ---")
    fake = LieAlgebra.from_structure_constants(
        3, [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 0, 1)], "non-Jacobi")
    T("fake algebra violates Jacobi", not fake.satisfies_jacobi())
    fake_ce = CEComplex(fake)
    T("CE detects it: d^2 != 0 (is_valid False)", not fake_ce.is_valid())

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  CE TIER-1 FUNCTOR CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
