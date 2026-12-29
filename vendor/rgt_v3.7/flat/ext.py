#!/usr/bin/env python3
from __future__ import annotations
"""ext.py - TIER-1 kernel: exterior algebra and Cartan calculus on R^n.
==========================================================================
Differential forms on R^n built on gring: even coordinate generators x_0..x_{n-1}
and odd 1-form generators dx_0..dx_{n-1}.  Provides the Cartan calculus, all as
exact gring graded derivations:

    wedge            : the gring product (graded-commutative)
    d                : exterior derivative,  d = GradedDerivation{x_i -> dx_i, dx_i -> 0}
    interior(v, .)   : interior product i_v (contraction),  GradedDerivation{dx_i -> v_i}
    lie(v, .)        : Lie derivative via Cartan's magic formula  L_v = i_v d + d i_v

Verified identities: d^2 = 0, i_v^2 = 0, the graded anti-derivation (Leibniz) rules
for d and i_v, and that Cartan's formula reproduces the directional-derivative
action L_v x_i = v_i, L_v dx_i = 0.

Depends only on gring.  Run `python3 ext.py`.
"""

from fractions import Fraction
from typing import List, Sequence, Union

from gring import GradedAlgebra, GradedDerivation, Poly, QQ

Scalar = Union[int, Fraction]


class Forms:
    """The algebra of differential forms on R^n (polynomial coefficients).

    coords=False gives the constant-coefficient exterior algebra Lambda(R^n)
    (only the dx_i; d = 0) -- the model for forms on the flat torus."""

    def __init__(self, n: int, coords: bool = True):
        self.n = n
        self.coords = coords
        self.alg = GradedAlgebra(QQ, n_deg=1)
        self.x = ([self.alg.register(f"x{i}", parity=0, degree=(0,), index=(i,))
                   for i in range(n)] if coords else [])
        self.xi = [self.alg.register(f"dx{i}", parity=1, degree=(1,), index=(i,))
                   for i in range(n)]
        # exterior derivative
        seed = {}
        if coords:
            for i in range(n):
                seed[self.x[i].gid] = self.alg.var(self.xi[i])
                seed[self.xi[i].gid] = self.alg.zero()
        self.d_op = GradedDerivation(self.alg, seed, parity=1)

    # --- generators ---
    def coord(self, i: int) -> Poly:
        return self.alg.var(self.x[i])
    def dx(self, i: int) -> Poly:
        return self.alg.var(self.xi[i])
    def one(self) -> Poly:
        return self.alg.one()
    def zero(self) -> Poly:
        return self.alg.zero()

    # --- Cartan calculus ---
    def d(self, form: Poly) -> Poly:
        return self.d_op.apply(form)

    def interior(self, v: Sequence[Scalar], form: Poly) -> Poly:
        """Interior product i_v (contraction by the constant vector v)."""
        seed = {self.xi[i].gid: self.alg.one().scale(v[i]) for i in range(self.n)}
        if self.coords:
            for i in range(self.n):
                seed[self.x[i].gid] = self.alg.zero()
        return GradedDerivation(self.alg, seed, parity=1).apply(form)

    def lie(self, v: Sequence[Scalar], form: Poly) -> Poly:
        """Lie derivative via Cartan's magic formula  L_v = i_v d + d i_v."""
        return self.interior(v, self.d(form)) + self.d(self.interior(v, form))


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 80)
    print("ext.py  -  TIER-1 exterior algebra & Cartan calculus self-test")
    print("=" * 80)

    F = Forms(3, coords=True)
    x0, x1, x2 = F.coord(0), F.coord(1), F.coord(2)
    d0, d1, d2 = F.dx(0), F.dx(1), F.dx(2)

    print("\n--- exterior derivative d ---")
    T("d(x_i) = dx_i", F.d(x0) == d0 and F.d(x1) == d1)
    T("d(dx_i) = 0", F.d(d0).is_zero())
    sample = [x0, x0 * x1, d0, x0 * d1, x0 * x1 * d2, (x0 * x0) * d1]
    T("d^2 = 0 on sample forms", all(F.d(F.d(f)).is_zero() for f in sample))
    # graded Leibniz: d(a^b) = da^b + (-1)^|a| a^db,  a = x0 (even), b = x1 dx2
    a, b = x0, x1 * d2
    T("d Leibniz: d(a b) = da b + (-1)^|a| a db",
      F.d(a * b) == (F.d(a) * b + (a * F.d(b)).scale((-1) ** a.parity())))

    print("\n--- interior product i_v ---")
    v = [Fraction(2), Fraction(3), Fraction(5)]
    T("i_v(dx_i) = v_i", F.interior(v, d0) == F.one().scale(2)
      and F.interior(v, d1) == F.one().scale(3))
    T("i_v(dx_i dx_j) = v_i dx_j - v_j dx_i",
      F.interior(v, d0 * d1) == (d1.scale(2) - d0.scale(3)))
    T("i_v^2 = 0", F.interior(v, F.interior(v, d0 * d1 * d2)).is_zero())
    # anti-derivation: i_v(a^b) = i_v(a)^b + (-1)^|a| a^i_v(b),  a = dx0, b = dx1 dx2
    aa, bb = d0, d1 * d2
    T("i_v anti-derivation rule",
      F.interior(v, aa * bb) ==
      (F.interior(v, aa) * bb + (aa * F.interior(v, bb)).scale((-1) ** aa.parity())))

    print("\n--- Lie derivative (Cartan's magic formula) ---")
    T("L_v(x_i) = v_i", F.lie(v, x0) == F.one().scale(2) and F.lie(v, x2) == F.one().scale(5))
    T("L_v(x_i x_j) = v_i x_j + v_j x_i  (Leibniz of directional derivative)",
      F.lie(v, x0 * x1) == (x1.scale(2) + x0.scale(3)))
    T("L_v(dx_i) = 0  (constant vector field)", F.lie(v, d0).is_zero())
    T("L_v(x_i dx_j) = v_i dx_j", F.lie(v, x0 * d1) == d1.scale(2))
    # commutes with d: L_v d = d L_v  (a standard consequence)
    T("L_v commutes with d on a sample form",
      F.lie(v, F.d(x0 * x1)) == F.d(F.lie(v, x0 * x1)))

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 80)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  EXT TIER-1 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 80)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
