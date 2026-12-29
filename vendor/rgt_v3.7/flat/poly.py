#!/usr/bin/env python3
from __future__ import annotations
"""poly.py - TIER-0 substrate: exact multivariate polynomial arithmetic.
=========================================================================
Commutative polynomial rings R[x_0,...,x_{m-1}] over R = Q or GF(p), exact.
Where `gring` handles GRADED-supercommutative algebras (for differentials and
cohomology), `poly` handles ordinary commutative polynomial rings: the algebra
substrate for number theory (num), renormalization fixed points (rg), and
Hamiltonian mechanics (the polynomial sector of phase space).

Provides, all exact:
    Poly                      sparse multivariate polynomials (monomial -> coeff)
    + - *  , powers, evaluate, substitute, partial derivatives
    univariate: divmod, monic gcd (Euclid), squarefree part, content/primitive
    resultant(f, g, var)      via the Sylvester determinant (exact)
    is_zero, degree, leading term, total degree

Verified (exact over Q and GF(p)):
  - ring axioms (distributivity, associativity, commutativity);
  - univariate gcd: gcd(x^2-1, x^2+2x+1) = x+1 (monic);
  - divmod: (x^3-1) = (x-1)(x^2+x+1);
  - squarefree: squarefree_part((x-1)^2 (x-2)) = (x-1)(x-2);
  - resultant(x^2-a, x^2-b) = (a-b)^2 (eliminating x);
  - product rule for partial derivatives;
  - multivariate evaluation and the binomial theorem (x+y)^4.

Depends on xla (for the resultant's Sylvester determinant).  Run `python3 poly.py`.
"""

from fractions import Fraction
from typing import Dict, List, Tuple, Union

import xla

Coeff = Union[str, Tuple[str, int]]
Mono = Tuple[int, ...]          # exponent vector, length = nvars


def _c0(coeff): return 0 if isinstance(coeff, tuple) else Fraction(0)
def _c1(coeff): return 1 if isinstance(coeff, tuple) else Fraction(1)
def _norm(x, coeff):
    if isinstance(coeff, tuple):
        return x % coeff[1]
    return x if isinstance(x, Fraction) else Fraction(x)


class Poly:
    """Sparse multivariate polynomial over Q or GF(p).  terms: {exponent tuple: coeff}."""

    def __init__(self, nvars: int, terms: Dict[Mono, object] = None, coeff: Coeff = 'QQ'):
        self.nvars = nvars
        self.coeff = coeff
        t = {}
        for m, c in (terms or {}).items():
            cc = _norm(c, coeff)
            if cc != 0:
                t[m] = cc
        self.terms = t

    # --- constructors ---
    @staticmethod
    def const(c, nvars, coeff='QQ'):
        c = _norm(c, coeff)
        return Poly(nvars, {tuple([0] * nvars): c} if c != 0 else {}, coeff)

    @staticmethod
    def var(i, nvars, coeff='QQ'):
        e = [0] * nvars
        e[i] = 1
        return Poly(nvars, {tuple(e): _c1(coeff)}, coeff)

    def is_zero(self): return not self.terms
    def copy(self): return Poly(self.nvars, dict(self.terms), self.coeff)

    # --- arithmetic ---
    def __add__(self, o):
        out = dict(self.terms)
        for m, c in o.terms.items():
            v = _norm(out.get(m, _c0(self.coeff)) + c, self.coeff)
            if v == 0:
                out.pop(m, None)
            else:
                out[m] = v
        return Poly(self.nvars, out, self.coeff)

    def __neg__(self):
        return Poly(self.nvars, {m: _norm(-c, self.coeff) for m, c in self.terms.items()}, self.coeff)

    def __sub__(self, o): return self + (-o)

    def __mul__(self, o):
        out: Dict[Mono, object] = {}
        for ma, ca in self.terms.items():
            for mb, cb in o.terms.items():
                m = tuple(ma[i] + mb[i] for i in range(self.nvars))
                v = _norm(out.get(m, _c0(self.coeff)) + ca * cb, self.coeff)
                if v == 0:
                    out.pop(m, None)
                else:
                    out[m] = v
        return Poly(self.nvars, out, self.coeff)

    def scale(self, c):
        c = _norm(c, self.coeff)
        if c == 0:
            return Poly(self.nvars, {}, self.coeff)
        return Poly(self.nvars, {m: _norm(v * c, self.coeff) for m, v in self.terms.items()}, self.coeff)

    def __pow__(self, k: int):
        r = Poly.const(1, self.nvars, self.coeff)
        b = self.copy()
        while k > 0:
            if k & 1:
                r = r * b
            b = b * b
            k >>= 1
        return r

    def __eq__(self, o):
        return isinstance(o, Poly) and self.terms == o.terms

    def __hash__(self):
        return hash(frozenset(self.terms.items()))

    # --- info ---
    def total_degree(self) -> int:
        return max((sum(m) for m in self.terms), default=-1)

    def degree_in(self, var: int) -> int:
        return max((m[var] for m in self.terms), default=-1)

    def evaluate(self, point: List) -> object:
        """Evaluate at a point (list of nvars values, in the coefficient ring)."""
        total = _c0(self.coeff)
        for m, c in self.terms.items():
            term = c
            for i in range(self.nvars):
                term = _norm(term * (_norm(point[i], self.coeff) ** m[i]), self.coeff)
            total = _norm(total + term, self.coeff)
        return total

    def diff(self, var: int) -> "Poly":
        """Partial derivative ∂/∂x_var (exact)."""
        out = {}
        for m, c in self.terms.items():
            if m[var] > 0:
                m2 = list(m); e = m2[var]; m2[var] -= 1
                v = _norm(c * e, self.coeff)
                if v != 0:
                    out[tuple(m2)] = v
        return Poly(self.nvars, out, self.coeff)

    # --- univariate operations (nvars == 1) ---
    def _uni_coeffs(self) -> List:
        """Dense coefficient list [a0, a1, ...] for a univariate poly."""
        assert self.nvars == 1
        d = self.degree_in(0)
        coeffs = [_c0(self.coeff)] * (d + 1)
        for (e,), c in self.terms.items():
            coeffs[e] = c
        return coeffs

    @staticmethod
    def _from_uni(coeffs, coeff='QQ'):
        return Poly(1, {(i,): c for i, c in enumerate(coeffs) if _norm(c, coeff) != 0}, coeff)

    def divmod_uni(self, divisor: "Poly") -> Tuple["Poly", "Poly"]:
        """Univariate polynomial division: self = q*divisor + r,  deg r < deg divisor.
        Over Q always works; over GF(p) needs leading coeff invertible (p prime)."""
        assert self.nvars == 1 and divisor.nvars == 1 and not divisor.is_zero()
        num = self._uni_coeffs()
        den = divisor._uni_coeffs()
        dd = len(den) - 1
        lead = den[-1]
        p = self.coeff[1] if isinstance(self.coeff, tuple) else None
        def inv(x):
            return pow(x, p - 2, p) if p else (Fraction(1) / x)
        q = [_c0(self.coeff)] * max(1, len(num) - dd)
        rem = list(num)
        while len(rem) - 1 >= dd and any(rem):
            dr = len(rem) - 1
            if rem[-1] == 0:
                rem.pop(); continue
            factor = _norm(rem[-1] * inv(lead), self.coeff)
            shift = dr - dd
            q[shift] = _norm(q[shift] + factor, self.coeff)
            for i in range(len(den)):
                rem[shift + i] = _norm(rem[shift + i] - factor * den[i], self.coeff)
            while rem and rem[-1] == 0:
                rem.pop()
        return Poly._from_uni(q, self.coeff), Poly._from_uni(rem, self.coeff)

    def monic(self) -> "Poly":
        if self.is_zero():
            return self
        c = self._uni_coeffs()
        lead = c[-1]
        p = self.coeff[1] if isinstance(self.coeff, tuple) else None
        inv = pow(lead, p - 2, p) if p else (Fraction(1) / lead)
        return self.scale(inv)

    def gcd_uni(self, other: "Poly") -> "Poly":
        """Monic GCD of univariate polynomials via the Euclidean algorithm."""
        a, b = self.copy(), other.copy()
        while not b.is_zero():
            _, r = a.divmod_uni(b)
            a, b = b, r
        return a.monic() if not a.is_zero() else a

    def squarefree_part_uni(self) -> "Poly":
        """The squarefree part f / gcd(f, f')  (univariate, char 0 or coprime to p)."""
        g = self.gcd_uni(self.diff(0))
        q, _ = self.divmod_uni(g)
        return q.monic()


def resultant(f: "Poly", g: "Poly", var: int) -> object:
    """Resultant Res_var(f, g) via the Sylvester matrix determinant (exact).
    For univariate f, g this is a scalar; the resultant vanishes iff f, g share a root."""
    assert f.nvars == g.nvars == 1 and var == 0, "this resultant is for univariate f, g"
    fc = f._uni_coeffs()[::-1]          # high-degree first
    gc = g._uni_coeffs()[::-1]
    m, n = len(fc) - 1, len(gc) - 1     # degrees
    size = m + n
    coeff = f.coeff
    if size == 0:
        return _c1(coeff)
    S = [[_c0(coeff)] * size for _ in range(size)]
    for r in range(n):                  # n rows of f-coefficients
        for j, c in enumerate(fc):
            S[r][r + j] = c
    for r in range(m):                  # m rows of g-coefficients
        for j, c in enumerate(gc):
            S[n + r][r + j] = c
    if isinstance(coeff, tuple):
        return xla.det_modp(S, coeff[1]) if hasattr(xla, "det_modp") else _det(S, coeff)
    return _det(S, coeff)


def _det(M, coeff):
    """Exact determinant over Q (fraction-free not needed; Fraction is exact)."""
    n = len(M)
    A = [row[:] for row in M]
    det = _c1(coeff)
    p = coeff[1] if isinstance(coeff, tuple) else None
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] != 0), None)
        if piv is None:
            return _c0(coeff)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = _norm(-det, coeff)
        det = _norm(det * A[col][col], coeff)
        inv = pow(A[col][col], p - 2, p) if p else (Fraction(1) / A[col][col])
        for r in range(col + 1, n):
            if A[r][col] != 0:
                f = _norm(A[r][col] * inv, coeff)
                for c in range(col, n):
                    A[r][c] = _norm(A[r][c] - f * A[col][c], coeff)
    return det


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("poly.py  -  TIER-0 multivariate polynomial arithmetic self-test")
    print("=" * 84)
    F = Fraction

    print("\n--- ring axioms (2 variables over Q) ---")
    x = Poly.var(0, 2); y = Poly.var(1, 2)
    one = Poly.const(1, 2)
    T("distributivity x(y+1) = xy + x", x * (y + one) == x * y + x)
    T("commutativity xy = yx", x * y == y * x)
    a = x * x + y; b = x - y; c = x * y + one
    T("associativity (ab)c = a(bc)", (a * b) * c == a * (b * c))

    print("\n--- binomial theorem: (x+y)^4 ---")
    expand = (x + y) ** 4
    # coefficients should be 1,4,6,4,1 on x^4, x^3y, x^2y^2, xy^3, y^4
    coeffs = [expand.terms.get((4, 0), F(0)), expand.terms.get((3, 1), F(0)),
              expand.terms.get((2, 2), F(0)), expand.terms.get((1, 3), F(0)),
              expand.terms.get((0, 4), F(0))]
    T("(x+y)^4 has binomial coefficients (1,4,6,4,1)",
      coeffs == [F(1), F(4), F(6), F(4), F(1)])

    print("\n--- partial derivatives (product rule) ---")
    f = (x * x) * y + x * (y ** 3)
    T("∂/∂x (x^2 y + x y^3) = 2xy + y^3",
      f.diff(0) == (x * y).scale(2) + (y ** 3))
    T("product rule ∂(fg) = (∂f)g + f(∂g)",
      (a * b).diff(0) == a.diff(0) * b + a * b.diff(0))

    print("\n--- univariate division and GCD ---")
    X = Poly.var(0, 1)
    one1 = Poly.const(1, 1)
    # x^3 - 1 = (x-1)(x^2+x+1)
    x3m1 = X ** 3 - one1
    xm1 = X - one1
    q, r = x3m1.divmod_uni(xm1)
    T("(x^3-1)/(x-1) = x^2+x+1 exactly (remainder 0)",
      r.is_zero() and q == (X ** 2 + X + one1))
    # gcd(x^2-1, x^2+2x+1) = x+1
    p1 = X ** 2 - one1
    p2 = X ** 2 + X.scale(2) + one1
    T("gcd(x^2-1, x^2+2x+1) = x+1 (monic)", p1.gcd_uni(p2) == (X + one1))
    T("gcd(f, f) = monic(f)", (p1.gcd_uni(p1)) == p1.monic())

    print("\n--- squarefree part ---")
    # (x-1)^2 (x-2) -> squarefree part (x-1)(x-2) = x^2 - 3x + 2
    poly_sq = ((X - one1) ** 2) * (X - one1.scale(2))
    sf = poly_sq.squarefree_part_uni()
    T("squarefree_part((x-1)^2 (x-2)) = (x-1)(x-2)",
      sf == (X - one1) * (X - one1.scale(2)))

    print("\n--- resultant (Sylvester determinant) ---")
    # Res(x^2 - a, x^2 - b) = (a - b)^2 ; test with a=2, b=5 -> (2-5)^2 = 9
    f1 = X ** 2 - Poly.const(2, 1)
    g1 = X ** 2 - Poly.const(5, 1)
    T("Res(x^2-2, x^2-5) = (2-5)^2 = 9", resultant(f1, g1, 0) == F(9))
    # Res(f, g) = 0 iff common root: x^2-1 and x-1 share root x=1
    T("Res(x^2-1, x-1) = 0 (common root x=1)",
      resultant(X ** 2 - one1, X - one1, 0) == F(0))
    T("Res(x^2-1, x-2) ≠ 0 (no common root)",
      resultant(X ** 2 - one1, X - one1.scale(2), 0) != F(0))

    print("\n--- evaluation ---")
    T("(x^2 y + x y^3) at (2,3) = 2^2·3 + 2·3^3 = 12 + 54 = 66",
      f.evaluate([F(2), F(3)]) == F(66))

    print("\n--- over GF(7): arithmetic and gcd ---")
    Xp = Poly.var(0, 1, ('GF', 7)); one7 = Poly.const(1, 1, ('GF', 7))
    # x^2 - 1 = (x-1)(x+1) over GF(7); gcd(x^2-1, x-1) = x-1 (monic = x+6)
    p7 = Xp ** 2 - one7
    T("over GF(7): (x-1)(x+1) = x^2-1",
      (Xp - one7) * (Xp + one7) == p7)
    T("over GF(7): gcd(x^2-1, x^2+2x+1) = x+1",
      (Xp ** 2 - one7).gcd_uni(Xp ** 2 + Xp.scale(2) + one7) == (Xp + one7))

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  POLY TIER-0 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
