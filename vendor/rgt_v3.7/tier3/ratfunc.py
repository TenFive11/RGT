#!/usr/bin/env python3
from __future__ import annotations
"""ratfunc.py - TIER-3 substrate: exact rational functions over Q(x_0,...,x_{n-1}).
=========================================================================
A rational function is a quotient num/den of two `poly.Poly` polynomials over Q.
Equality is decided by cross-multiplication (a/b == c/d  iff  a*d == c*b as
polynomials), so NO multivariate gcd is needed and the result is always exact;
denominators may grow but every value stays an exact element of Q(x).

Provides:
    RationalFunction(num, den)         with + - * / , scale, diff (quotient rule)
    rational_matrix_inverse(M)         exact inverse via Cramer/Laplace (small M)

This is the function-field substrate for riemann.py (curvature of metrics whose
components are rational functions, e.g. the Poincaré metric (dx^2+dy^2)/y^2).

Verified (exact over Q):
  - 1/y^2 + 1/x^2 = (x^2+y^2)/(x^2 y^2);  reciprocals: (a/b)*(b/a)=1;
  - quotient rule d/dy (1/y^2) = -2/y^3;  d/dx(x/y) = 1/y;
  - matrix inverse: M M^{-1} = I for a rational-function matrix (incl. non-diagonal).

Depends on poly.  Run `python3 ratfunc.py`.
"""

from fractions import Fraction
from typing import List, Optional

from poly import Poly


class RationalFunction:
    """Exact quotient num/den of poly.Poly over Q (den != 0)."""

    def __init__(self, num: Poly, den: Optional[Poly] = None):
        if den is None:
            den = Poly.const(1, num.nvars)
        assert not den.is_zero(), "zero denominator"
        self.num = num
        self.den = den
        self.nvars = num.nvars

    # --- constructors ---
    @staticmethod
    def const(c, nvars):
        return RationalFunction(Poly.const(c, nvars), Poly.const(1, nvars))

    @staticmethod
    def zero(nvars):
        return RationalFunction(Poly.const(0, nvars), Poly.const(1, nvars))

    @staticmethod
    def one(nvars):
        return RationalFunction(Poly.const(1, nvars), Poly.const(1, nvars))

    @staticmethod
    def from_poly(p: Poly):
        return RationalFunction(p, Poly.const(1, p.nvars))

    # --- algebra ---
    def is_zero(self) -> bool:
        return self.num.is_zero()

    def __add__(self, o: "RationalFunction") -> "RationalFunction":
        return RationalFunction(self.num * o.den + o.num * self.den, self.den * o.den)

    def __radd__(self, o):
        if o == 0:
            return self
        return NotImplemented

    def __neg__(self) -> "RationalFunction":
        return RationalFunction(-self.num, self.den)

    def __sub__(self, o: "RationalFunction") -> "RationalFunction":
        return self + (-o)

    def __mul__(self, o: "RationalFunction") -> "RationalFunction":
        return RationalFunction(self.num * o.num, self.den * o.den)

    def __truediv__(self, o: "RationalFunction") -> "RationalFunction":
        assert not o.num.is_zero(), "division by zero rational function"
        return RationalFunction(self.num * o.den, self.den * o.num)

    def scale(self, c) -> "RationalFunction":
        return RationalFunction(self.num.scale(c), self.den)

    def diff(self, var: int) -> "RationalFunction":
        """Quotient rule: (a/b)' = (a' b - a b') / b^2."""
        a, b = self.num, self.den
        return RationalFunction(a.diff(var) * b - a * b.diff(var), b * b)

    def __eq__(self, o) -> bool:
        if not isinstance(o, RationalFunction):
            return NotImplemented
        # a/b == c/d  iff  a d == c b
        return self.num * o.den == o.num * self.den

    def __repr__(self) -> str:
        return f"({self.num})/({self.den})"


def _det(M: List[List[RationalFunction]]) -> RationalFunction:
    """Determinant via Laplace expansion (exact, small matrices)."""
    n = len(M)
    nv = M[0][0].nvars
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    total = RationalFunction.zero(nv)
    for c in range(n):
        minor = [[M[i][j] for j in range(n) if j != c] for i in range(1, n)]
        term = M[0][c] * _det(minor)
        total = total + (term if c % 2 == 0 else -term)
    return total


def rational_matrix_inverse(M: List[List[RationalFunction]]) -> Optional[List[List[RationalFunction]]]:
    """Exact inverse of a square rational-function matrix via the adjugate; None if singular."""
    n = len(M)
    nv = M[0][0].nvars
    D = _det(M)
    if D.is_zero():
        return None
    # adjugate: adj[j][i] = (-1)^{i+j} det(minor_ij)
    inv = [[RationalFunction.zero(nv) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            minor = [[M[r][c] for c in range(n) if c != j] for r in range(n) if r != i]
            cof = _det(minor) if minor else RationalFunction.one(nv)
            if (i + j) % 2 == 1:
                cof = -cof
            inv[j][i] = cof / D          # transpose + divide
    return inv


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("ratfunc.py  -  TIER-3 exact rational function field self-test")
    print("=" * 84)
    RF = RationalFunction
    n = 2
    x = Poly.var(0, n); y = Poly.var(1, n); one = Poly.const(1, n)

    print("\n--- arithmetic ---")
    inv_y2 = RF(one, y * y)          # 1/y^2
    inv_x2 = RF(one, x * x)          # 1/x^2
    s = inv_y2 + inv_x2
    T("1/y^2 + 1/x^2 = (x^2+y^2)/(x^2 y^2)",
      s == RF(x * x + y * y, x * x * y * y))
    T("(1/y^2)*(y^2/1) = 1 (reciprocal)", inv_y2 * RF(y * y, one) == RF.one(n))
    T("a/b - a/b = 0", (inv_y2 - inv_y2).is_zero())
    T("(x/y)/(x/y) = 1", (RF(x, y) / RF(x, y)) == RF.one(n))

    print("\n--- differentiation (quotient rule) ---")
    T("d/dy (1/y^2) = -2/y^3", inv_y2.diff(1) == RF(Poly.const(-2, n), y * y * y))
    T("d/dx (x/y) = 1/y", RF(x, y).diff(0) == RF(one, y))
    T("d/dx (1/y^2) = 0 (no x dependence)", inv_y2.diff(0).is_zero())

    print("\n--- exact matrix inverse over the function field ---")
    # diagonal Poincaré-like metric diag(1/y^2, 1/y^2): inverse is diag(y^2, y^2)
    g = [[RF(one, y * y), RF.zero(n)], [RF.zero(n), RF(one, y * y)]]
    gi = rational_matrix_inverse(g)
    T("inverse of diag(1/y^2,1/y^2) = diag(y^2,y^2)",
      gi[0][0] == RF(y * y, one) and gi[1][1] == RF(y * y, one)
      and gi[0][1].is_zero() and gi[1][0].is_zero())
    # non-diagonal constant matrix [[2,1],[1,1]] (det 1): check M M^{-1} = I
    M = [[RF.const(2, n), RF.const(1, n)], [RF.const(1, n), RF.const(1, n)]]
    Mi = rational_matrix_inverse(M)
    prod = [[sum((M[i][k] * Mi[k][j] for k in range(2)), RF.zero(n)) for j in range(2)] for i in range(2)]
    T("M M^{-1} = I for non-diagonal [[2,1],[1,1]]",
      prod[0][0] == RF.one(n) and prod[1][1] == RF.one(n)
      and prod[0][1].is_zero() and prod[1][0].is_zero())
    # singular matrix -> None
    Sg = [[RF.const(1, n), RF.const(2, n)], [RF.const(2, n), RF.const(4, n)]]
    T("singular matrix returns None", rational_matrix_inverse(Sg) is None)

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  RATFUNC TIER-3 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
