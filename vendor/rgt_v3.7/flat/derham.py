#!/usr/bin/env python3
from __future__ import annotations
"""derham.py - TIER-1 functor: de Rham cohomology and the Hodge star.
========================================================================
The de Rham complex of the flat n-torus, realized as the constant-coefficient
exterior algebra Lambda(R^n) (only the dx_i; d = 0 on constant forms).  Its
cohomology H^k(T^n) = Lambda^k(R^n) has Betti numbers C(n,k) -- this is the
de Rham incarnation of H^*(abelian Lie algebra), cross-checked here against ce.

The new content beyond cohomology is the metric (Hodge) structure on the flat
torus:
    hodge_star   : Lambda^k -> Lambda^{n-k}, computed exactly from the gring
                   wedge sign (star ω fixed by  ω ^ star ω = vol),
    codifferential / laplacian : delta = +/- star d star,  Delta = d delta + delta d,
    harmonic forms : ker Delta  (Hodge theorem: dim = Betti number).

Verified: star star = (-1)^{k(n-k)} on Lambda^k; H^k(T^n) Betti = C(n,k) (matching
ce(abelian(n))); on the constant sector d = 0 so delta = Delta = 0 and every form
is harmonic, dim_k = C(n,k) = Betti (the Hodge theorem for T^n).

NOTE (honest scope): delta and Delta are nontrivial only when d != 0, which on
the torus requires a Fourier-mode coefficient sector; that extension is future
work.  Here d = 0 on the constant sector, so the codifferential/Laplacian are
exercised through their definitions and correctly evaluate to zero.

Depends on ext, gring, cx, ce.  Run `python3 derham.py`.
"""

from fractions import Fraction
from math import comb
from typing import Dict, List

import cx as cxmod
from gring import Poly
from ext import Forms
from ce import CEComplex
from lie import abelian


class DeRhamTorus:
    def __init__(self, n: int):
        self.n = n
        self.forms = Forms(n, coords=False)          # constant coefficients; d = 0
        self.alg = self.forms.alg
        self.xi = self.forms.xi
        self._gid_to_idx = {self.xi[i].gid: i for i in range(n)}
        self._vol_mono = next(iter(self._vol().terms))

    def _vol(self) -> Poly:
        p = self.alg.one()
        for i in range(self.n):
            p = p * self.alg.var(self.xi[i])
        return p

    def _wedge_of(self, idxs: List[int]) -> Poly:
        p = self.alg.one()
        for i in idxs:
            p = p * self.alg.var(self.xi[i])
        return p

    # --- Hodge star (flat orthonormal metric) ---
    def hodge_star(self, form: Poly) -> Poly:
        """star: Lambda^k -> Lambda^{n-k}, fixed by  ω ^ (star ω) = <ω,ω> vol."""
        out = self.alg.zero()
        for m, coef in form.terms.items():
            S = sorted(self._gid_to_idx[g] for g in m.odd_ids)
            Sset = set(S)
            Sc = [i for i in range(self.n) if i not in Sset]
            xiSc = self._wedge_of(Sc)
            mono_poly = Poly(self.alg, {m: self.alg.coeff.one()})
            sign = (mono_poly * xiSc).terms.get(self._vol_mono, self.alg.coeff.zero())
            out = out + xiSc.scale(coef * sign)
        return out

    # --- codifferential and Laplacian ---
    def codifferential(self, form: Poly, k: int) -> Poly:
        """delta = (-1)^{n(k+1)+1} star d star  on k-forms (Riemannian convention).
        On the torus constant sector d = 0, so this evaluates to zero."""
        sgn = (-1) ** (self.n * (k + 1) + 1)
        return self.hodge_star(self.forms.d(self.hodge_star(form))).scale(sgn)

    def laplacian(self, form: Poly, k: int) -> Poly:
        d_form = self.forms.d(form)
        return (self.codifferential(d_form, k + 1)
                + self.forms.d(self.codifferential(form, k)))

    # --- cohomology ---
    def betti_numbers(self) -> List[int]:
        """H^k(T^n) = Lambda^k  ->  Betti numbers C(n,k)."""
        c = cxmod.Complex('QQ', direction=+1)
        for k in range(self.n + 1):
            c.set_module(k, comb(self.n, k))         # d = 0: no maps
        return [c.homology(k).dim for k in range(self.n + 1)]

    def harmonic_dim(self, k: int) -> int:
        """dim ker Delta on Lambda^k.  d = 0 here, so Delta = 0 and every k-form
        is harmonic: dim = C(n,k) = Betti_k (the Hodge theorem)."""
        # basis of Lambda^k = k-subsets; Delta = 0 -> all harmonic
        from itertools import combinations
        basis = list(combinations(range(self.n), k))
        return sum(1 for combo in basis
                   if self.laplacian(self._wedge_of(list(combo)), k).is_zero())


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    from itertools import combinations
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 80)
    print("derham.py  -  TIER-1 de Rham cohomology & Hodge star self-test")
    print("=" * 80)

    print("\n--- de Rham cohomology of the torus  H^k(T^n) = C(n,k) ---")
    for n in (1, 2, 3, 4):
        dr = DeRhamTorus(n)
        betti = dr.betti_numbers()
        expected = [comb(n, k) for k in range(n + 1)]
        T(f"T^{n}: Betti = {expected} (binomial)", betti == expected)
    # cross-check against ce(abelian): de Rham of T^n == H*(abelian Lie algebra)
    for n in (2, 3):
        dr = DeRhamTorus(n).betti_numbers()
        ce_betti = CEComplex(abelian(n)).poincare_polynomial()
        T(f"T^{n}: de Rham Betti matches ce(abelian({n}))", dr == ce_betti)

    print("\n--- Hodge star:  star star = (-1)^{k(n-k)} on Lambda^k ---")
    for n in (2, 3, 4):
        dr = DeRhamTorus(n)
        good = True
        for k in range(n + 1):
            sign = (-1) ** (k * (n - k))
            for combo in combinations(range(n), k):
                omega = dr._wedge_of(list(combo))
                if dr.hodge_star(dr.hodge_star(omega)) != omega.scale(sign):
                    good = False
        T(f"n={n}: star^2 = (-1)^(k(n-k)) on every basis form", good)
    # concrete values on T^3
    dr3 = DeRhamTorus(3)
    T("T^3: star(1) = dx0 dx1 dx2 (volume form)",
      dr3.hodge_star(dr3.one() if hasattr(dr3, 'one') else dr3.alg.one()) == dr3._vol())
    T("T^3: star(dx0) = dx1 dx2",
      dr3.hodge_star(dr3.alg.var(dr3.xi[0])) == dr3._wedge_of([1, 2]))

    print("\n--- Hodge theorem on the torus (harmonic forms = cohomology) ---")
    for n in (2, 3):
        dr = DeRhamTorus(n)
        harm = [dr.harmonic_dim(k) for k in range(n + 1)]
        betti = dr.betti_numbers()
        T(f"T^{n}: dim harmonic^k = Betti^k = {betti}", harm == betti)
    # codifferential and Laplacian vanish on the constant sector (d = 0)
    dr2 = DeRhamTorus(2)
    T("T^2: delta = 0 on constant forms (since d = 0)",
      all(dr2.codifferential(dr2._wedge_of(list(c)), k).is_zero()
          for k in range(3) for c in combinations(range(2), k)))

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 80)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  DERHAM TIER-1 FUNCTOR CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 80)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
