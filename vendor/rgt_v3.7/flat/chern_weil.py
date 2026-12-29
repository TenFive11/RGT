#!/usr/bin/env python3
from __future__ import annotations
"""chern_weil.py - TIER-1 functor: Chern-Weil theory / characteristic classes.
=========================================================================
The Chern-Weil homomorphism sends ad-invariant polynomials on a Lie algebra g to
characteristic classes.  The simplest instance, fully realizable on chip, is the
transgression of the quadratic Casimir: an ad-invariant symmetric bilinear form B
(e.g. the Killing form) gives the totally antisymmetric CARTAN 3-FORM

        ω(x, y, z) = B([x, y], z),

which is a Chevalley-Eilenberg 3-cocycle (dω = 0) and, for a semisimple g,
generates H^3(g) ≅ R.  On the group G this is the canonical bi-invariant 3-form
generating H^3(G;R) -- the Wess-Zumino term / the level of a WZW model.  This is a
genuine characteristic class, composed from three existing kernels:

        lie  (bracket + Killing form)  →  ce  (CE differential & cohomology)  →  H^3.

Verified (exact over Q):
  - the Killing form is ad-invariant for su(2), sl(2,R), A_2 = sl(3,R);
  - the Cartan 3-form is totally antisymmetric and CE-CLOSED (dω = 0) -- a
    NONTRIVIAL check for A_2, where 3-forms are not top-degree;
  - [ω] is NONZERO in H^3(g) (it generates the degree-3 class) for su(2), sl(2,R),
    A_2;  the transgression degree-2 invariant ↦ degree-3 class is exhibited;
  - for an abelian Lie algebra ω = 0 (flat: no characteristic class);
  - a non-invariant form is rejected by the invariance checker (teeth).

Depends on lie, ce (hence gring, cx, xla).  Run `python3 chern_weil.py`.
"""

from fractions import Fraction
from itertools import combinations
from typing import List

import xla
from lie import LieAlgebra, su2, sl2R, A2_sl3R, abelian
from ce import CEComplex


def is_ad_invariant(B: List[List[Fraction]], g: LieAlgebra) -> bool:
    """B symmetric, ad-invariant:  B([x,z],y) + B(x,[z,y]) = 0  for all basis x,y,z.
    Equivalently every ad(e) is skew-symmetric with respect to B."""
    n = g.dim
    f = g.f
    for z in range(n):
        for x in range(n):
            for y in range(n):
                lhs = (sum(f[z][x][l] * B[l][y] for l in range(n))
                       + sum(f[z][y][l] * B[x][l] for l in range(n)))
                if lhs != 0:
                    return False
    return True


def cartan_3_form(g: LieAlgebra, B: List[List[Fraction]]):
    """Build ω(x,y,z) = B([x,y],z) as a CE 3-cochain in CEComplex(g)'s algebra.
    Returns (ce, omega_poly)."""
    ce = CEComplex(g)
    n = g.dim
    f = g.f
    omega = ce.alg.zero()
    for i, j, k in combinations(range(n), 3):
        # coefficient on θ^i ∧ θ^j ∧ θ^k  is  B([e_i,e_j], e_k)
        c = sum(f[i][j][l] * B[l][k] for l in range(n))
        if c != 0:
            term = ce.alg.var(ce.theta[i]) * ce.alg.var(ce.theta[j]) * ce.alg.var(ce.theta[k])
            omega = omega + term.scale(c)
    return ce, omega


def _to_vector(poly, basis):
    """Coordinate vector of a gring poly in a basis given as single-monomial polys."""
    keymap = {}
    for idx, bp in enumerate(basis):
        if bp.terms:
            keymap[next(iter(bp.terms))] = idx
    vec = [Fraction(0)] * len(basis)
    for mono, coeff in poly.terms.items():
        if mono in keymap:
            vec[keymap[mono]] = Fraction(coeff)
    return vec


def transgression_class(g: LieAlgebra, B):
    """Return (omega_nonzero, is_closed, is_nonexact) for the Cartan 3-form.
    [ω] is the transgression of the quadratic invariant B; nonzero ⇔ generates H^3."""
    ce, omega = cartan_3_form(g, B)
    cx = ce.complex
    nonzero = not omega.is_zero()

    if 3 not in ce.bases:
        return nonzero, True, False
    omega_vec = _to_vector(omega, ce.bases[3])

    # closed: d^3 · ω = 0  (d^3 : C^3 -> C^4)
    d3 = cx.maps.get(3)
    if d3 is None or cx.dim.get(4, 0) == 0:
        closed = True
    else:
        closed = all(sum(d3[r][c] * omega_vec[c] for c in range(len(omega_vec))) == 0
                     for r in range(len(d3)))

    # non-exact: ω ∉ image(d^2 : C^2 -> C^3)
    d2 = cx.maps.get(2)
    if d2 is None or cx.dim.get(2, 0) == 0:
        nonexact = nonzero            # nothing to be a boundary of
    else:
        cols = [[d2[r][c] for r in range(len(d2))] for c in range(len(d2[0]))]
        base_rank = xla.rank_QQ(cols) if cols else 0
        nonexact = xla.rank_QQ(cols + [omega_vec]) > base_rank
    return nonzero, closed, nonexact


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("chern_weil.py  -  TIER-1 characteristic classes (Cartan 3-form) self-test")
    print("=" * 84)

    print("\n--- the Killing form is ad-invariant (a Chern-Weil invariant) ---")
    for g, name in [(su2(), "su(2)"), (sl2R(), "sl(2,R)"), (A2_sl3R(), "A2 = sl(3,R)")]:
        T(f"{name}: Killing form is ad-invariant", is_ad_invariant(g.killing_form(), g))

    print("\n--- teeth: a non-invariant symmetric form is rejected ---")
    g = su2()
    bad = [[Fraction(1), Fraction(1), Fraction(0)],
           [Fraction(1), Fraction(0), Fraction(0)],
           [Fraction(0), Fraction(0), Fraction(0)]]   # not ad-invariant for su(2)
    T("su(2): a generic non-invariant form is detected", not is_ad_invariant(bad, g))

    print("\n--- the Cartan 3-form ω(x,y,z)=B([x,y],z) is a CE cocycle ---")
    for g, name in [(su2(), "su(2)"), (sl2R(), "sl(2,R)")]:
        nz, closed, nonex = transgression_class(g, g.killing_form())
        T(f"{name}: ω ≠ 0", nz)
        T(f"{name}: dω = 0 (CE-closed)", closed)
        T(f"{name}: [ω] ≠ 0 in H^3  (generates H^3(g) ≅ R)", nonex)

    print("\n--- A2 = sl(3,R): closedness is NONTRIVIAL (3-forms are not top-degree) ---")
    g = A2_sl3R()
    nz, closed, nonex = transgression_class(g, g.killing_form())
    T("A2: ω ≠ 0", nz)
    T("A2: dω = 0 (CE-closed) — nontrivial, dim Λ^4(g*) = C(8,4) = 70", closed)
    T("A2: [ω] ≠ 0 in H^3  (the degree-3 generator of (1+t^3)(1+t^5))", nonex)
    # cross-check: H^3(A2) is 1-dimensional (the t^3 term), so ω generates it
    T("A2: H^3(A2) is 1-dimensional (matches the t^3 generator)",
      CEComplex(g).betti_numbers().get(3, 0) == 1)

    print("\n--- abelian Lie algebra: flat, no characteristic class (ω = 0) ---")
    ab = abelian(3)
    nz, closed, nonex = transgression_class(ab, ab.killing_form())
    T("abelian(3): Cartan 3-form ω = 0 (zero bracket ⇒ no curvature)", not nz)

    print("\n--- transgression: degree-2 invariant (Casimir) ↦ degree-3 class ---")
    T("su(2): the quadratic Killing invariant transgresses to a nonzero H^3 class",
      all(transgression_class(su2(), su2().killing_form())))

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  CHERN_WEIL TIER-1 FUNCTOR CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
