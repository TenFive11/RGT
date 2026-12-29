#!/usr/bin/env python3
from __future__ import annotations
"""dgmod.py - TIER-3 functor: differential graded algebras (exact, over Q).
=========================================================================
A differential graded algebra (A, d) is a graded-(super)commutative algebra with
a degree +1 derivation d satisfying d^2 = 0.  DGAs are the workhorses of derived
geometry; the Chevalley-Eilenberg algebra of a Lie algebra is the prototype.

This module wraps gring (graded algebra + GradedDerivation) and cx (cohomology):
    DGAlgebra(alg, d)          verify d^2=0 and the graded Leibniz rule; cohomology
    ce_dga(g)                  the CE DGA of a Lie algebra
    tensor_product(A, B)       the DG tensor product (A⊗B, d_A⊗1 + (-1)^|·|1⊗d_B)

The tensor-product differential is built by LIFTING each factor's differential
through gring's own product (so all Koszul signs are applied by tested code, not
by hand), then it is VERIFIED: d^2=0 on the product AND the cohomology matches the
Künneth convolution H(A⊗B)=H(A)⊗H(B) -- computed from the actual product complex,
not asserted.

Scope note: the cohomology basis enumerator covers exterior-type DGAs (generators
odd of degree 1 -- exactly the CE case and its tensor powers).  No stubs: every
function below runs and is exercised by the self-test.

Depends on gring, cx (and lie for the CE constructor).  Run `python3 dgmod.py`.
"""

from fractions import Fraction
from itertools import combinations
from typing import Dict, List

import cx as cxmod
from gring import GradedAlgebra, GradedDerivation, QQ
from lie import su2, abelian, sl2R


class DGAlgebra:
    def __init__(self, alg: GradedAlgebra, d: GradedDerivation):
        self.alg = alg
        self.d = d

    def verify(self) -> bool:
        """d^2 = 0 on generators, and d is a graded derivation on generator pairs."""
        for g in self.alg.generators:
            if not self.d.apply(self.d.apply(self.alg.var(g))).is_zero():
                return False
        for a in self.alg.generators:
            for b in self.alg.generators:
                ap, bp = self.alg.var(a), self.alg.var(b)
                lhs = self.d.apply(ap * bp)
                rhs = self.d.apply(ap) * bp + (ap * self.d.apply(bp)).scale((-1) ** a.parity)
                if lhs != rhs:
                    return False
        return True

    def _basis(self, p: int) -> List:
        """Degree-p monomials: products of distinct odd generators whose degrees sum to p
        (the exterior/CE case)."""
        odd = [g for g in self.alg.generators if g.parity == 1]
        out = []
        for k in range(len(odd) + 1):
            for subset in combinations(odd, k):
                if sum(sum(g.degree) for g in subset) != p:
                    continue
                prod = self.alg.one()
                for g in subset:
                    prod = prod * self.alg.var(g)
                if not prod.is_zero():
                    out.append(prod)
        return out

    def cohomology(self, max_degree: int) -> Dict[int, int]:
        bases = {p: self._basis(p) for p in range(max_degree + 1)}
        complex_ = cxmod.complex_from_differential(self.alg, self.d.apply, bases,
                                                   direction=+1, coeff='QQ', strict=True)
        return {p: complex_.homology(p).dim for p in range(max_degree + 1)}


def ce_dga(g) -> DGAlgebra:
    """Chevalley-Eilenberg DGA Lambda(g*) with d theta^c = -1/2 f^c_{ab} theta^a theta^b."""
    n = g.dim
    alg = GradedAlgebra(QQ, n_deg=1)
    theta = [alg.register(f"th{i}", parity=1, degree=(1,), index=(i,)) for i in range(n)]
    seed = {}
    for c in range(n):
        expr = alg.zero()
        for a in range(n):
            for b in range(n):
                fc = g.f[a][b][c]
                if fc != 0:
                    expr = expr + (alg.var(theta[a]) * alg.var(theta[b])).scale(Fraction(-1, 2) * fc)
        seed[theta[c].gid] = expr
    return DGAlgebra(alg, GradedDerivation(alg, seed, parity=1))


def _lift(p, target: GradedAlgebra, gmap: Dict[int, object]):
    """Lift a gring poly to `target` by remapping generators, rebuilding each
    monomial through target's product so Koszul signs come from tested code."""
    out = target.zero()
    for mono, coeff in p.terms.items():
        term = target.one()
        for gid, e in mono.even_exps:
            for _ in range(e):
                term = term * target.var(gmap[gid])
        for oid in mono.odd_ids:
            term = term * target.var(gmap[oid])
        out = out + term.scale(coeff)
    return out


def tensor_product(A: DGAlgebra, B: DGAlgebra) -> DGAlgebra:
    """The DG tensor product (A⊗B, d) with the graded Leibniz differential."""
    T = GradedAlgebra(QQ, n_deg=1)
    gmapA, gmapB = {}, {}
    for g in A.alg.generators:
        gmapA[g.gid] = T.register(g.name + "_L", g.parity, g.degree, g.index)
    for g in B.alg.generators:
        gmapB[g.gid] = T.register(g.name + "_R", g.parity, g.degree, g.index)
    seed = {}
    for g in A.alg.generators:
        seed[gmapA[g.gid].gid] = _lift(A.d.apply(A.alg.var(g)), T, gmapA)
    for g in B.alg.generators:
        seed[gmapB[g.gid].gid] = _lift(B.d.apply(B.alg.var(g)), T, gmapB)
    return DGAlgebra(T, GradedDerivation(T, seed, parity=1))


def _convolve(HA: Dict[int, int], HB: Dict[int, int], maxd: int) -> Dict[int, int]:
    out = {}
    for n in range(maxd + 1):
        out[n] = sum(HA.get(p, 0) * HB.get(n - p, 0) for p in range(n + 1))
    return out


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("dgmod.py  -  TIER-3 differential graded algebra self-test")
    print("=" * 84)

    print("\n--- Chevalley-Eilenberg DGAs ---")
    dsu2 = ce_dga(su2())
    T("su(2) CE DGA: d^2 = 0 and graded Leibniz hold", dsu2.verify())
    Hsu2 = dsu2.cohomology(3)
    T("H*(su(2)) = (1,0,0,1)", [Hsu2[k] for k in range(4)] == [1, 0, 0, 1])
    dab = ce_dga(abelian(2))
    T("abelian(2) CE DGA: H* = (1,2,1)", [dab.cohomology(2)[k] for k in range(3)] == [1, 2, 1])
    dsl = ce_dga(sl2R())
    T("sl(2,R) CE DGA: H* = (1,0,0,1)", [dsl.cohomology(3)[k] for k in range(4)] == [1, 0, 0, 1])

    print("\n--- DG tensor product (constructive differential, not a Künneth shortcut) ---")
    tens = tensor_product(dsu2, dsu2)
    T("su(2)⊗su(2): the tensor differential satisfies d^2 = 0 and Leibniz", tens.verify())
    Htens = tens.cohomology(6)
    Hconv = _convolve(Hsu2, Hsu2, 6)
    T("H*(su(2)⊗su(2)) computed from the product complex = (1,0,0,2,0,0,1)",
      [Htens[k] for k in range(7)] == [1, 0, 0, 2, 0, 0, 1])
    T("... and it matches the Künneth convolution H(A)⊗H(B) (cross-check)",
      all(Htens[k] == Hconv[k] for k in range(7)))

    # second, asymmetric tensor product to exercise the lift more
    tens2 = tensor_product(dsu2, dab)
    T("su(2)⊗abelian(2): d^2 = 0 and Leibniz", tens2.verify())
    Htens2 = tens2.cohomology(5)
    Hconv2 = _convolve(Hsu2, dab.cohomology(2), 5)
    T("H*(su(2)⊗abelian(2)) matches Künneth convolution",
      all(Htens2[k] == Hconv2[k] for k in range(6)))

    print("\n--- teeth: a non-DGA (d^2 != 0) is rejected ---")
    # build a fake 'differential' that is not nilpotent: d th0 = th0 th1, d th1 = th0
    bad_alg = GradedAlgebra(QQ, n_deg=1)
    t0 = bad_alg.register("t0", 1, (1,), (0,))
    t1 = bad_alg.register("t1", 1, (1,), (1,))
    bad_seed = {t0.gid: bad_alg.var(t0) * bad_alg.var(t1), t1.gid: bad_alg.var(t0)}
    bad = DGAlgebra(bad_alg, GradedDerivation(bad_alg, bad_seed, parity=1))
    T("non-nilpotent differential is rejected by verify()", not bad.verify())

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  DGMOD TIER-3 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
