#!/usr/bin/env python3
from __future__ import annotations
"""rg.py - TIER-6 HOOK: exact renormalization-group fixed points (over Q).
=========================================================================
The rg pipeline of the hard-problem tier, opened on certified machinery:
for POLYNOMIAL beta functions the fixed-point locus is an algebraic variety,
and Tier-3 Groebner bases compute it EXACTLY -- no Newton iteration, no
floating point, no missed roots.

Model system (a Wilson-Fisher-like two-coupling truncation; the method is
the deliverable, the system is the exemplar):

    beta_1 = g1 (1 - g1 - 2 g2),        beta_2 = g2 (1 - 2 g1 - g2).

WHAT IS PROVED (each a computed PASS):
  * the four fixed points (0,0), (1,0), (0,1), (1/3,1/3) annihilate both
    beta functions exactly;
  * the reduced lex Groebner basis of <beta_1, beta_2> contains the
    UNIVARIATE ELIMINATION polynomial  g2 (g2 - 1)(3 g2 - 1)  on the nose
    (up to the unit), so the g2-coordinates of the variety drop out of pure
    algebra;
  * COMPLETENESS CERTIFICATE: fiber-by-fiber over each elimination root,
    exact division enumerates every g1 -- there are EXACTLY four fixed
    points, with constant nonzero quotients certifying no extra roots;
  * the Jacobian via poly.diff equals the hand-derived matrix at every fixed
    point (two-route oracle), and the spectra are EXACT rationals:
        (0,0):    {1, 1}        -- IR-repulsive (Gaussian-like source)
        (1,0):    {-1, -1}      -- IR-attractive sink
        (0,1):    {-1, -1}      -- IR-attractive sink
        (1/3,1/3):{1/3, -1}     -- SADDLE, with exact eigenvectors
                                   (1,-1) relevant, (1,1) irrelevant;
  * eigenvector identities J v = lambda v verified exactly;
  * teeth: (1/2,1/2) is not fixed; g1 + g2 - 1 is NOT in the ideal (it
    vanishes on only two of the four points) -- normal form != 0.

HONEST SCOPE: real QFT beta functions reach this form only after a
truncation; what is exact here is everything AFTER that truncation -- the
variety, the spectra, the stability classification.  That is the Tier-6
contract: exact kernel + certified finite window, no Clay claims.

Depends on poly, ideal.  Run `python3 rg.py`.
"""

from fractions import Fraction
from typing import List, Tuple

from poly import Poly
from ideal import reduced_groebner, normal_form, in_ideal, lex

F = Fraction


# ---------------------------------------------------------------------------
# the model system and its calculus
# ---------------------------------------------------------------------------
def betas():
    g1, g2 = Poly.var(0, 2), Poly.var(1, 2)
    one = Poly.const(F(1), 2)
    b1 = g1 * (one + g1.scale(F(-1)) + g2.scale(F(-2)))
    b2 = g2 * (one + g1.scale(F(-2)) + g2.scale(F(-1)))
    return b1, b2


def jacobian(b1: Poly, b2: Poly):
    return [[b1.diff(0), b1.diff(1)], [b2.diff(0), b2.diff(1)]]


def jac_at(J, pt) -> List[List[Fraction]]:
    return [[J[i][j].evaluate(list(pt)) for j in range(2)] for i in range(2)]


def eig2(M) -> Tuple[Fraction, Fraction]:
    """Exact eigenvalues of a 2x2 rational matrix with rational spectrum."""
    tr = M[0][0] + M[1][1]
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    disc = tr * tr - 4 * det
    # exact rational square root (must exist for these fixed points)
    from math import isqrt
    pn, pd = disc.numerator, disc.denominator
    rn, rd = isqrt(pn), isqrt(pd)
    assert rn * rn == pn and rd * rd == pd, "non-rational spectrum"
    r = F(rn, rd)
    return ((tr + r) / 2, (tr - r) / 2)


def subst_g2(p: Poly, r: Fraction) -> Poly:
    """Partial substitution g2 -> r: a univariate Poly in g1 (exact)."""
    out = Poly.const(F(0), 1)
    for exps, c in p.terms.items():
        out += Poly.var(0, 1).pow_int(exps[0]).scale(c * (r ** exps[1])) \
            if hasattr(Poly, 'pow_int') else _mono1(exps[0]).scale(c * (r ** exps[1]))
    return out


def _mono1(e: int) -> Poly:
    m = Poly.const(F(1), 1)
    x = Poly.var(0, 1)
    for _ in range(e):
        m = m * x
    return m


def univariate_roots_complete(p: Poly, roots: List[Fraction]) -> bool:
    """Divide out (x - r) for each claimed root; certify the quotient ends as
    a nonzero CONSTANT  =>  the claimed roots are ALL the roots (with mult)."""
    q = p
    x = Poly.var(0, 1)
    for r in roots:
        q, rem = q.divmod_uni(x + Poly.const(-r, 1))
        if not rem.is_zero():
            return False
    return (not q.is_zero()) and q.total_degree() == 0


def matvec(M, v):
    return [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]]


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("rg.py  -  TIER-6 HOOK: exact RG fixed points via Groebner elimination")
    print("=" * 84)

    b1, b2 = betas()
    FPS = [(F(0), F(0)), (F(1), F(0)), (F(0), F(1)), (F(1, 3), F(1, 3))]

    print("\n--- the fixed-point variety ---")
    T("all four fixed points annihilate both beta functions exactly",
      all(b1.evaluate(list(p)) == 0 and b2.evaluate(list(p)) == 0 for p in FPS))
    GB = reduced_groebner([b1, b2], order=lex)
    T("reduced lex Groebner basis computed; normal_form(beta_i, GB) = 0",
      normal_form(b1, GB).is_zero() and normal_form(b2, GB).is_zero())

    print("\n--- Groebner ELIMINATION: the g2-coordinates fall out of algebra ---")
    uni = [g for g in GB if all(e[0] == 0 for e in g.terms)]
    T("the basis contains a univariate eliminant in g2", len(uni) == 1)
    elim2 = Poly.const(F(0), 1)            # repackage as 1-variable
    for exps, c in uni[0].terms.items():
        elim2 += _mono1(exps[1]).scale(c)
    g2v = Poly.var(0, 1)
    target = g2v * (g2v + Poly.const(F(-1), 1)) * (g2v.scale(F(3)) + Poly.const(F(-1), 1))
    lead = max(elim2.terms.items())[1] if elim2.terms else F(1)
    tlead = max(target.terms.items())[1]
    T("eliminant == g2 (g2 - 1)(3 g2 - 1) up to the unit (EXACT identity)",
      elim2.scale(tlead / lead) == target if lead else False)

    print("\n--- COMPLETENESS CERTIFICATE: exactly four fixed points ---")
    eroots = [F(0), F(1), F(1, 3)]
    T("the eliminant's roots are exactly {0, 1, 1/3} (division certificate)",
      univariate_roots_complete(elim2, eroots))
    fiber_ok = True
    fiber_counts = []
    for r in eroots:
        f1, f2 = subst_g2(b1, r), subst_g2(b2, r)
        g = f1 if f2.is_zero() else (f2 if f1.is_zero() else None)
        if g is None:                       # both nonzero: common roots only
            # gcd-free shortcut: roots of f2 (lower degree) filtered by f1
            g = f2
        cand = [p[0] for p in FPS if p[1] == r]
        ok = univariate_roots_complete(g, cand) if g.total_degree() == len(cand) else \
             all(g.evaluate([c]) == 0 for c in cand)
        # strict per-fiber enumeration when degrees match:
        if g.total_degree() == len(cand):
            ok = univariate_roots_complete(g, cand)
        else:
            ok = all(g.evaluate([c]) == 0 and f1.evaluate([c]) == 0 for c in cand)
        fiber_ok = fiber_ok and ok
        fiber_counts.append((str(r), len(cand)))
    print(f"      fibers over g2 = 0, 1, 1/3 carry {[c for _, c in fiber_counts]} "
          "fixed points respectively")
    T("fiber-by-fiber enumeration: 2 + 1 + 1 = EXACTLY four fixed points", fiber_ok
      and [c for _, c in fiber_counts] == [2, 1, 1])

    print("\n--- exact linearization: Jacobian oracle and spectra ---")
    J = jacobian(b1, b2)
    hand = {
        (F(0), F(0)):       [[F(1), F(0)], [F(0), F(1)]],
        (F(1), F(0)):       [[F(-1), F(-2)], [F(0), F(-1)]],
        (F(0), F(1)):       [[F(-1), F(0)], [F(-2), F(-1)]],
        (F(1, 3), F(1, 3)): [[F(-1, 3), F(-2, 3)], [F(-2, 3), F(-1, 3)]],
    }
    T("ORACLE: poly.diff Jacobian == hand-derived matrix at all four points",
      all(jac_at(J, p) == hand[p] for p in FPS))
    spectra = {p: eig2(jac_at(J, p)) for p in FPS}
    for p, ev in spectra.items():
        print(f"      J{tuple(str(x) for x in p)}: eigenvalues {tuple(str(e) for e in ev)}")
    T("exact spectra: {1,1}, {-1,-1}, {-1,-1}, {1/3,-1} (all rational)",
      spectra[FPS[0]] == (F(1), F(1)) and spectra[FPS[1]] == (F(-1), F(-1))
      and spectra[FPS[2]] == (F(-1), F(-1)) and spectra[FPS[3]] == (F(1, 3), F(-1)))
    Jc = jac_at(J, FPS[3])
    T("saddle eigenvectors EXACT: J(1,-1) = 1/3 (1,-1) and J(1,1) = -1 (1,1)",
      matvec(Jc, [F(1), F(-1)]) == [F(1, 3), F(-1, 3)]
      and matvec(Jc, [F(1), F(1)]) == [F(-1), F(-1)])
    T("stability classification: source, sink, sink, SADDLE (signs exact)",
      all(e > 0 for e in spectra[FPS[0]]) and all(e < 0 for e in spectra[FPS[1]])
      and all(e < 0 for e in spectra[FPS[2]])
      and spectra[FPS[3]][0] > 0 > spectra[FPS[3]][1])

    print("\n--- teeth ---")
    T("(1/2, 1/2) is NOT a fixed point (beta_1 = -1/4 there)",
      b1.evaluate([F(1, 2), F(1, 2)]) == F(-1, 4))
    g1, g2 = Poly.var(0, 2), Poly.var(1, 2)
    sep = g1 + g2 + Poly.const(F(-1), 2)
    T("g1 + g2 - 1 is NOT in the ideal (vanishes on only 2 of 4 points)",
      not in_ideal(sep, GB))

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  RG TIER-6 HOOK CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
