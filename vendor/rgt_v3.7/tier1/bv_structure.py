#!/usr/bin/env python3
from __future__ import annotations
"""bv_structure.py - LAYER 2 of the SGT BV kernel: the Homological Structure.
================================================================
Builds, on top of Layer 1 (bv_core), the differentials of the SO(3) Yang-Mills
BV complex, graded by antighost (antifield) number:

    s = delta + gamma          (the full BV differential s = (S,.) on the jet algebra)
    delta : antighost-degree -1   Koszul-Tate differential (resolves the EOM)
    gamma : antighost-degree  0   longitudinal / gauge differential along orbits

Canonical seeds (uniquely fixed by raw nilpotency; verified in Layer 3):
    delta A = delta c = 0
    delta A*^mu_a = dS_kin/dA^a_mu                       (Koszul map = Euler-Lagrange EOM)
    delta c*_a    = antighost-1 part of dS/dc^a          (Tate map = covariant divergence -D_mu A*^mu)
    gamma A^a_mu  = (D_mu c)^a
    gamma c^a     = -1/2 f^a_bd c^b c^d
    gamma A*^mu_a = + f^b_ad A*^mu_b c^d                 (coadjoint)
    gamma c*_a    = - f^b_ad c*_b c^d                    (coadjoint)

A differential is fixed by its seed on order-0 generators, prolonged to jets by
[d, D_mu] = 0, and extended by the GRADED LEIBNIZ rule with the full Koszul sign
(-1)^{ sum of parities of factors preceding the one being hit }.  That Koszul sign
is essential: omitting it (as naive field-only BRST code does) silently breaks
gamma^2 = 0 and delta gamma + gamma delta = 0 on multi-Grassmann monomials.

This layer carries NO enumeration and NO SDR/homotopy-retract machinery.  The only
homological data here are delta, gamma, s, defined symbolically on generators.
Pure stdlib, exact fractions.Fraction, deterministic.
"""

from fractions import Fraction
from typing import Dict, Callable

from bv_core import (
    Generator, Monomial, GradedRing, Poly, FormalJetBundle,
    UniversalTotalDerivative, VariationalDerivative, LocalFunctional,
    eps3, DIM, NCOL, ca, build_ym_bv,
)

# --- antighost (antifield) grading -----------------------------------------
ANTIGH: Dict[str, int] = {"A": 0, "c": 0, "A*": 1, "c*": 2}


def antigh_of(gen: Generator) -> int:
    return ANTIGH[gen.name]


def monomial_antigh(ring: GradedRing, m: Monomial) -> int:
    t = 0
    for gid, e in m.even_exps:
        t += ANTIGH[ring.generators[gid].name] * e
    for oid in m.odd_ids:
        t += ANTIGH[ring.generators[oid].name]
    return t


def split_by_antigh(ring: GradedRing, poly: Poly) -> Dict[int, Poly]:
    """Decompose a polynomial into homogeneous components by total antighost number."""
    buckets: Dict[int, Dict[Monomial, Fraction]] = {}
    for m, c in poly.terms.items():
        buckets.setdefault(monomial_antigh(ring, m), {})[m] = c
    return {k: Poly(ring, t) for k, t in buckets.items()}


class GradedDerivation:
    """Odd graded derivation fixed by its seed on order-0 generators.

    Prolongation to jets:    d(D_alpha z) := D_alpha(d z)        ([d, D_mu] = 0)
    Extension to products:   graded Leibniz with the full Koszul sign
                             d(f_1 ... f_n) = sum_k (-1)^{|f_1|+...+|f_{k-1}|}
                                               f_1 ... (d f_k) ... f_n
    """
    def __init__(self, ring: GradedRing, D, s0: Dict[int, Poly]):
        self.ring = ring
        self.D = D
        self.s0 = dict(s0)
        self._cache: Dict[int, Poly] = {}

    def s_gen(self, gen: Generator) -> Poly:
        gid = self.ring.gen_to_id[gen]
        if gid in self._cache:
            return self._cache[gid]
        comp, alpha = gen.index[0], gen.index[1:]
        base = None
        for g0id, sp in self.s0.items():
            g0 = self.ring.generators[g0id]
            if g0.name == gen.name and g0.index == (comp,):
                base = sp
                break
        res = self.ring.zero() if base is None else base
        for mu in alpha:                       # prolong: d(D_alpha z) = D_alpha(d z)
            res = self.D[mu].apply(res)
        self._cache[gid] = res
        return res

    def apply(self, P: Poly) -> Poly:
        out = self.ring.zero()
        for m, coef in P.terms.items():
            factors = []
            for gid, e in m.even_exps:
                factors += [gid] * e
            factors += list(m.odd_ids)
            for k, gk in enumerate(factors):
                sg = self.s_gen(self.ring.generators[gk])
                if sg.is_zero():
                    continue
                sigma = sum(self.ring.generators[factors[j]].parity for j in range(k)) % 2
                term = self.ring.one()
                for j, gj in enumerate(factors):
                    term = term * (sg if j == k else self.ring.var(self.ring.generators[gj]))
                out = out + term.scale(coef * ((-1) ** sigma))
        return out


def build_differentials(max_order: int = 4):
    """Construct (delta, gamma, s) with the canonical verified seeds.

    Returns: ring, bundles, D, S, Skin, pairs, delta, gamma, s
    """
    ring, bundles, D, Skin, Sgh, pairs = build_ym_bv(max_order)
    S = LocalFunctional(Skin.density + Sgh.density)
    bA, bc, bAs, bcs = bundles["A"], bundles["c"], bundles["A*"], bundles["c*"]
    V = lambda g: ring.var(g)
    agh = lambda P: split_by_antigh(ring, P)

    s0_delta: Dict[int, Poly] = {}
    s0_gamma: Dict[int, Poly] = {}

    for a in range(NCOL):
        # ---- gamma on the ghost: -1/2 f c c ----
        cc = ring.zero()
        for b in range(NCOL):
            for d in range(NCOL):
                f = eps3(a, b, d)
                if f:
                    cc += (V(bc.get(b)) * V(bc.get(d))).scale(-Fraction(1, 2) * f)
        s0_gamma[ring.gen_to_id[bc.get(a)]] = cc
        s0_delta[ring.gen_to_id[bc.get(a)]] = ring.zero()

        # ---- gamma on c*: -(coadjoint) ;  delta on c*: covariant divergence ----
        coad_cs = ring.zero()
        for b in range(NCOL):
            for d in range(NCOL):
                f = eps3(b, a, d)
                if f:
                    coad_cs += (V(bcs.get(b)) * V(bc.get(d))).scale(f)
        s0_gamma[ring.gen_to_id[bcs.get(a)]] = coad_cs.scale(-1)
        dSdc = VariationalDerivative("c", a, bc, D).apply(S.density, 'left')
        s0_delta[ring.gen_to_id[bcs.get(a)]] = agh(dSdc).get(1, ring.zero())

        for mu in range(DIM):
            # ---- gamma on A: D_mu c ;  delta on A: 0 ----
            Dc = V(bc.get(a, (mu,)))
            for b in range(NCOL):
                for d in range(NCOL):
                    f = eps3(a, b, d)
                    if f:
                        Dc += (V(bA.get(ca(b, mu))) * V(bc.get(d))).scale(f)
            s0_gamma[ring.gen_to_id[bA.get(ca(a, mu))]] = Dc
            s0_delta[ring.gen_to_id[bA.get(ca(a, mu))]] = ring.zero()

            # ---- gamma on A*: +(coadjoint) ;  delta on A*: Euler-Lagrange EOM ----
            coad_As = ring.zero()
            for b in range(NCOL):
                for d in range(NCOL):
                    f = eps3(b, a, d)
                    if f:
                        coad_As += (V(bAs.get(ca(b, mu))) * V(bc.get(d))).scale(f)
            s0_gamma[ring.gen_to_id[bAs.get(ca(a, mu))]] = coad_As
            s0_delta[ring.gen_to_id[bAs.get(ca(a, mu))]] = \
                VariationalDerivative("A", ca(a, mu), bA, D).apply(Skin.density, 'left')

    s0_s = {gid: s0_delta[gid] + s0_gamma[gid] for gid in s0_delta}
    delta = GradedDerivation(ring, D, s0_delta)
    gamma = GradedDerivation(ring, D, s0_gamma)
    s = GradedDerivation(ring, D, s0_s)
    return ring, bundles, D, S, Skin, pairs, delta, gamma, s


if __name__ == "__main__":
    import sys
    ring, bundles, D, S, Skin, pairs, delta, gamma, s = build_differentials(3)
    bA, bc, bAs, bcs = bundles["A"], bundles["c"], bundles["A*"], bundles["c*"]
    V = lambda g: ring.var(g)
    print("=" * 76)
    print("bv_structure.py  -  LAYER 2: Homological Structure (delta, gamma, s)")
    print("=" * 76)
    print("delta A*^0_0 (Koszul map = Yang-Mills EOM):")
    print("   ", delta.apply(V(bAs.get(ca(0, 0)))))
    print("delta c*_0  (Tate map = covariant divergence -D_mu A*^mu):")
    print("   ", delta.apply(V(bcs.get(0))))
    print("gamma A^0_0 = D_0 c^0 :", gamma.apply(V(bA.get(ca(0, 0)))))
    print("gamma c^0   = -1/2 f c c :", gamma.apply(V(bc.get(0))))
    base = ([bA.get(ca(a, mu)) for a in range(NCOL) for mu in range(DIM)]
            + [bc.get(a) for a in range(NCOL)]
            + [bAs.get(ca(a, mu)) for a in range(NCOL) for mu in range(DIM)]
            + [bcs.get(a) for a in range(NCOL)])
    d2 = all(delta.apply(delta.apply(V(g))).is_zero() for g in base)
    g2 = all(gamma.apply(gamma.apply(V(g))).is_zero() for g in base)
    print(f"\nquick self-check on 30 base generators: delta^2=0 -> {d2} ; gamma^2=0 -> {g2}")
    print("(full exhaustive verification is Layer 3: bv_verify.py)")
    sys.exit(0 if (d2 and g2) else 1)
