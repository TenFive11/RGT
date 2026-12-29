#!/usr/bin/env python3
from __future__ import annotations
"""ideal.py - TIER-3 functor: polynomial ideals & Groebner bases (exact, over Q).
=========================================================================
Buchberger's algorithm for Groebner bases of ideals I = <f_1,...,f_s> in
Q[x_0,...,x_{n-1}], with a monomial order (lex by default; grevlex available).
This is the gr_ideal prerequisite the v0.6 review named, and the gateway to
computational algebraic geometry: ideal membership, canonical normal forms,
quotient-ring arithmetic, elimination, and the variety V(I).

Provides, all exact:
    groebner(F, order)            a Groebner basis of <F>
    reduced_groebner(F, order)    the UNIQUE reduced Groebner basis (canonical)
    reduce(f, G, order)           multivariate division -> remainder (normal form)
    in_ideal(f, GB, order)        ideal membership: f in I  <=>  reduce(f,GB)=0
    spoly(f, g, order)            S-polynomial

Verified (exact over Q):
  - multivariate division and the S-polynomial criterion;
  - ideal membership: x^2 y in <x^2, y^2> (yes),  x y in <x^2, y^2> (no);
  - the reduced Groebner basis is CANONICAL — identical for permuted generators;
  - <x-1, y-2>: normal form of any f is f evaluated at the point (1,2);
  - <y - x^2, z - x^3> (twisted cubic): reduced GB and the relation z - x*y;
  - univariate: GB of <f, g> is the gcd generator (cross-check with poly).

Depends on poly.  Run `python3 ideal.py`.
"""

from fractions import Fraction
from typing import Callable, List, Tuple

from poly import Poly

Mono = Tuple[int, ...]


# ---------------------------------------------------------------------------
# Monomial orders  (return a sort key; larger key = larger monomial)
# ---------------------------------------------------------------------------
def lex(m: Mono):
    return m

def grevlex(m: Mono):
    # graded reverse lex: by total degree, then reverse-lex (break ties by the
    # LAST variable, preferring SMALLER exponent there)
    return (sum(m),) + tuple(-e for e in reversed(m))

ORDER = Callable[[Mono], object]


# ---------------------------------------------------------------------------
# Leading data w.r.t. an order
# ---------------------------------------------------------------------------
def lead_mono(f: Poly, order: ORDER = lex) -> Mono:
    return max(f.terms, key=order)

def lead_coeff(f: Poly, order: ORDER = lex) -> Fraction:
    return f.terms[lead_mono(f, order)]

def lead_term(f: Poly, order: ORDER = lex) -> Poly:
    m = lead_mono(f, order)
    return Poly(f.nvars, {m: f.terms[m]}, f.coeff)


def _divides(a: Mono, b: Mono) -> bool:
    """a | b  (a divides b) iff every exponent of a is ≤ that of b."""
    return all(a[i] <= b[i] for i in range(len(a)))

def _lcm(a: Mono, b: Mono) -> Mono:
    return tuple(max(a[i], b[i]) for i in range(len(a)))

def _mono_div(b: Mono, a: Mono) -> Mono:
    return tuple(b[i] - a[i] for i in range(len(a)))

def _monomial_poly(m: Mono, c: Fraction, nvars: int, coeff) -> Poly:
    return Poly(nvars, {m: c}, coeff)


# ---------------------------------------------------------------------------
# Multivariate division (reduction)
# ---------------------------------------------------------------------------
def reduce(f: Poly, G: List[Poly], order: ORDER = lex) -> Poly:
    """Remainder of f on division by the list G (a normal form; canonical iff G is a GB)."""
    p = f
    r = Poly(f.nvars, {}, f.coeff)
    while not p.is_zero():
        lmp = lead_mono(p, order)
        lcp = p.terms[lmp]
        divided = False
        for g in G:
            if g.is_zero():
                continue
            lmg = lead_mono(g, order)
            if _divides(lmg, lmp):
                q = _monomial_poly(_mono_div(lmp, lmg), lcp / g.terms[lmg], f.nvars, f.coeff)
                p = p - q * g
                divided = True
                break
        if not divided:
            lt = _monomial_poly(lmp, lcp, f.nvars, f.coeff)
            r = r + lt
            p = p - lt
    return r


def spoly(f: Poly, g: Poly, order: ORDER = lex) -> Poly:
    """S-polynomial S(f,g) = (L/lt f) f - (L/lt g) g, L = lcm of leading monomials."""
    lmf, lmg = lead_mono(f, order), lead_mono(g, order)
    L = _lcm(lmf, lmg)
    cf = _monomial_poly(_mono_div(L, lmf), Fraction(1) / f.terms[lmf], f.nvars, f.coeff)
    cg = _monomial_poly(_mono_div(L, lmg), Fraction(1) / g.terms[lmg], f.nvars, f.coeff)
    return cf * f - cg * g


# ---------------------------------------------------------------------------
# Buchberger's algorithm
# ---------------------------------------------------------------------------
def groebner(F: List[Poly], order: ORDER = lex) -> List[Poly]:
    G = [f for f in F if not f.is_zero()]
    pairs = [(i, j) for i in range(len(G)) for j in range(i + 1, len(G))]
    while pairs:
        i, j = pairs.pop()
        s = reduce(spoly(G[i], G[j], order), G, order)
        if not s.is_zero():
            G.append(s)
            k = len(G) - 1
            pairs.extend([(t, k) for t in range(k)])
    return G


def reduced_groebner(F: List[Poly], order: ORDER = lex) -> List[Poly]:
    """The unique reduced Groebner basis (monic, minimal, inter-reduced, sorted)."""
    G = groebner(F, order)
    # make monic
    G = [g.scale(Fraction(1) / lead_coeff(g, order)) for g in G]
    # minimal: drop g whose leading monomial is divisible by another's
    minimal = []
    for idx, g in enumerate(G):
        lmg = lead_mono(g, order)
        if not any(h is not g and _divides(lead_mono(h, order), lmg)
                   and lead_mono(h, order) != lmg for h in G):
            # also dedupe identical leading monomials (keep first)
            if not any(lead_mono(h, order) == lmg for h in minimal):
                minimal.append(g)
    # inter-reduce each by the others
    reduced = []
    for i, g in enumerate(minimal):
        others = minimal[:i] + minimal[i + 1:]
        r = reduce(g, others, order)
        if not r.is_zero():
            reduced.append(r.scale(Fraction(1) / lead_coeff(r, order)))
    reduced.sort(key=lambda p: order(lead_mono(p, order)))
    return reduced


def in_ideal(f: Poly, GB: List[Poly], order: ORDER = lex) -> bool:
    """Ideal membership: f in <GB>  iff its normal form w.r.t. the GB is zero."""
    return reduce(f, GB, order).is_zero()


def normal_form(f: Poly, GB: List[Poly], order: ORDER = lex) -> Poly:
    return reduce(f, GB, order)


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("ideal.py  -  TIER-3 Groebner bases (Buchberger) self-test")
    print("=" * 84)
    F = Fraction

    def V(i, n): return Poly.var(i, n)
    def C(c, n): return Poly.const(c, n)

    print("\n--- multivariate division ---")
    x = V(0, 2); y = V(1, 2); one = C(1, 2)
    # divide x^2 y + 1 by {x^2 - y} -> remainder y^2 + 1
    f = x * x * y + one
    r = reduce(f, [x * x - y], lex)
    T("reduce(x^2 y + 1, {x^2 - y}) = y^2 + 1", r == y * y + one)

    print("\n--- S-polynomial ---")
    # S(x^2 - y, x y - 1) under lex (x > y): L = x^2 y
    s = spoly(x * x - y, x * y - one, lex)
    # = y*(x^2-y) - x*(xy-1) = x^2 y - y^2 - x^2 y + x = x - y^2
    T("S(x^2-y, xy-1) = x - y^2", s == x - y * y)

    print("\n--- ideal membership ---")
    GB1 = reduced_groebner([x * x, y * y], lex)     # <x^2, y^2>
    T("x^2 y ∈ <x^2, y^2>  (= y·x^2)", in_ideal(x * x * y, GB1, lex))
    T("x y ∉ <x^2, y^2>", not in_ideal(x * y, GB1, lex))
    T("x^2 + 3 y^2 ∈ <x^2, y^2>", in_ideal((x * x).scale(1) + (y * y).scale(3), GB1, lex))

    print("\n--- ideal of a point <x-1, y-2>: normal form = evaluation ---")
    GBpt = reduced_groebner([x - one, y - one.scale(2)], lex)
    # normal form of x^2 + y^2 should be the constant 1 + 4 = 5
    nf = normal_form(x * x + y * y, GBpt, lex)
    T("NF(x^2+y^2) mod <x-1,y-2> = 5 (value at the point)", nf == C(5, 2))
    T("NF(x y) mod <x-1,y-2> = 2 (= 1·2)", normal_form(x * y, GBpt, lex) == C(2, 2))

    print("\n--- reduced Groebner basis is CANONICAL (permutation-independent) ---")
    g1 = x * x - y
    g2 = x * x * x - y * x        # = x(x^2 - y), in the ideal
    GBa = reduced_groebner([g1, g2], lex)
    GBb = reduced_groebner([g2, g1], lex)            # permuted input
    T("reduced GB identical for permuted generators",
      [p.terms for p in GBa] == [p.terms for p in GBb])

    print("\n--- twisted cubic <y - x^2, z - x^3> (3 vars, lex z>y>x means order on (x,y,z)) ---")
    x3 = V(0, 3); y3 = V(1, 3); z3 = V(2, 3); one3 = C(1, 3)
    GBtc = reduced_groebner([y3 - x3 * x3, z3 - x3 * x3 * x3], lex)
    # the relation  z - x*y = (z - x^3) - x(y - x^2)  is in the ideal
    T("twisted cubic: z - x·y ∈ I", in_ideal(z3 - x3 * y3, GBtc, lex))
    # y^2 - x*z = (relation among the standard generators) is also in I
    T("twisted cubic: y^2 - x·z ∈ I", in_ideal(y3 * y3 - x3 * z3, GBtc, lex))
    T("twisted cubic: x ∉ I (the curve is positive-dimensional)",
      not in_ideal(x3, GBtc, lex))

    print("\n--- univariate cross-check: GB = gcd generator ---")
    X = Poly.var(0, 1); o1 = Poly.const(1, 1)
    # <x^2 - 1, x^2 + 2x + 1> -> gcd = x + 1, so reduced GB = {x + 1}
    GBu = reduced_groebner([X * X - o1, X * X + X.scale(2) + o1], lex)
    T("<x^2-1, x^2+2x+1> reduced GB = {x+1} (the gcd)",
      len(GBu) == 1 and GBu[0] == X + o1)
    T("x^3 - 1 ∈ <x - 1> (univariate membership)",
      in_ideal(X ** 3 - o1, reduced_groebner([X - o1], lex), lex))

    print("\n--- grevlex order also yields a valid GB (membership is order-independent) ---")
    GB1g = reduced_groebner([x * x, y * y], grevlex)
    T("x^2 y ∈ <x^2,y^2> under grevlex too", in_ideal(x * x * y, GB1g, grevlex))
    T("x y ∉ <x^2,y^2> under grevlex too", not in_ideal(x * y, GB1g, grevlex))

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  IDEAL TIER-3 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
