#!/usr/bin/env python3
from __future__ import annotations
"""bv_core.py - LAYER 1 of the SGT BV kernel: the BV Core Algebra.
================================================================
Exact-rational graded-supercommutative jet algebra for SO(3) Yang-Mills:
  graded ring | symmetric jet bundles | total derivative D_mu |
  variational (Euler-Lagrange) derivative | odd-symplectic antibracket |
  Berezinian BV Laplacian | horizontal differential | local-functional cohomology
  | the SO(3) Yang-Mills BV master action S.

This layer is DEFINITIONAL.  It carries no homotopy/SDR machinery and no
enumeration; it just builds the algebra and the action, and exposes
verify_master_equation() so any caller can confirm (S,S)=0.  Layers 2 (homological
differentials) and 3 (finite verification) build on top of it.
Pure stdlib, exact fractions.Fraction, deterministic.
"""

#!/usr/bin/env python3
"""
sgt_v2_9.py — SGT v2.9  (Locked Production Kernel with Phase 3b)
=================================================================
Version: 2.9  ·  June 5, 2026  ·  Ready for v3 / Phase 3
Author: Joshua Endsley Klein · June 2026
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Tuple, List, Optional, Callable
import itertools
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# =============================================================================
# 1. GRADED SUPERCOMMUTATIVE POLYNOMIAL RING (SPARSE, EXACT, BIGRADED)
# =============================================================================
@dataclass(frozen=True, order=True)
class Generator:
    name: str
    parity: int          # total parity: (ghost + form_degree) % 2
    ghost: int
    form_degree: int = 0  # horizontal form degree (0 for fields, 1 for dx^mu)
    index: Tuple[int, ...] = ()   # (component,) + symmetric jet multi-index

    def label(self) -> str:
        if self.index:
            comp = self.index[0]
            mi = ",".join(map(str, self.index[1:])) if len(self.index) > 1 else ""
            return f"{self.name}^{{{comp}}}{{{mi}}}"
        return self.name


class Monomial:
    __slots__ = ('even_exps', 'odd_ids', '_parity', '_hash')

    def __init__(self, even_exps: Tuple[Tuple[int, int], ...], odd_ids: Tuple[int, ...]):
        self.even_exps = even_exps
        self.odd_ids = odd_ids
        self._parity = len(odd_ids) & 1
        self._hash = hash((self.even_exps, self.odd_ids))

    def parity(self) -> int:
        return self._parity

    def __eq__(self, other) -> bool:
        if not isinstance(other, Monomial): return False
        return self.even_exps == other.even_exps and self.odd_ids == other.odd_ids

    def __hash__(self) -> int:
        return self._hash


class GradedRing:
    def __init__(self):
        self.generators: List[Generator] = []
        self.gen_to_id: Dict[Generator, int] = {}
        self.even_gens: List[Generator] = []
        self.odd_gens: List[Generator] = []

    def register(self, gen: Generator) -> Generator:
        if gen in self.gen_to_id: return gen
        gid = len(self.generators)
        self.gen_to_id[gen] = gid
        self.generators.append(gen)
        if gen.parity == 0:
            self.even_gens.append(gen)
        else:
            self.odd_gens.append(gen)
        return gen

    def zero_monomial(self) -> Monomial:
        return Monomial((), ())

    def one(self) -> 'Poly':
        return Poly(self, {self.zero_monomial(): Fraction(1)})

    def zero(self) -> 'Poly':
        return Poly(self, {})

    def var(self, gen: Generator) -> 'Poly':
        gid = self.gen_to_id[gen]
        if gen.parity == 0:
            return Poly(self, {Monomial(((gid, 1),), ()): Fraction(1)})
        return Poly(self, {Monomial((), (gid,)): Fraction(1)})


class Poly:
    def __init__(self, ring: GradedRing, terms: Optional[Dict[Monomial, Fraction]] = None):
        self.ring = ring
        self.terms: Dict[Monomial, Fraction] = {}
        if terms:
            for m, c in terms.items():
                if c != 0:
                    self.terms[m] = Fraction(c)
        self._canonicalize()

    def _canonicalize(self):
        new_terms: Dict[Monomial, Fraction] = {}
        for m, c in self.terms.items():
            odd = tuple(sorted(m.odd_ids))
            if len(odd) != len(set(odd)): continue
            new_m = Monomial(m.even_exps, odd)
            new_terms[new_m] = new_terms.get(new_m, Fraction(0)) + c
        self.terms = {m: c for m, c in new_terms.items() if c != 0}

    def is_zero(self) -> bool: return len(self.terms) == 0

    def parity(self) -> int:
        if not self.terms: return 0
        ps = {m.parity() for m in self.terms}
        return next(iter(ps)) if len(ps) == 1 else 0

    def scale(self, s: int | Fraction) -> 'Poly':
        return Poly(self.ring, {m: Fraction(s) * c for m, c in self.terms.items()})

    def __add__(self, other: 'Poly') -> 'Poly':
        out = dict(self.terms)
        for m, c in other.terms.items():
            out[m] = out.get(m, Fraction(0)) + c
        return Poly(self.ring, out)

    def __sub__(self, other: 'Poly') -> 'Poly':
        out = dict(self.terms)
        for m, c in other.terms.items():
            out[m] = out.get(m, Fraction(0)) - c
        return Poly(self.ring, out)

    def __mul__(self, other: 'Poly') -> 'Poly':
        out: Dict[Monomial, Fraction] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                even = self._merge_even(m1.even_exps, m2.even_exps)
                sign, odd = self._merge_odds(m1.odd_ids, m2.odd_ids)
                if sign == 0: continue
                mon = Monomial(even, odd)
                out[mon] = out.get(mon, Fraction(0)) + sign * c1 * c2
        return Poly(self.ring, out)

    @staticmethod
    def _merge_even(a, b):
        d = {}
        for gid, e in a: d[gid] = d.get(gid, 0) + e
        for gid, e in b: d[gid] = d.get(gid, 0) + e
        return tuple(sorted((g, e) for g, e in d.items() if e > 0))

    @staticmethod
    def _merge_odds(a, b):
        merged = []
        sign = 1
        i = j = 0
        while i < len(a) and j < len(b):
            if a[i] == b[j]: return 0, ()
            if a[i] < b[j]:
                merged.append(a[i]); i += 1
            else:
                merged.append(b[j]); sign *= (-1) ** (len(a) - i); j += 1
        merged.extend(a[i:]); merged.extend(b[j:])
        return sign, tuple(merged)

    def left_derivative(self, gen: Generator) -> 'Poly':
        gid = self.ring.gen_to_id[gen]
        out = {}
        if gen.parity == 0:
            for m, c in self.terms.items():
                for idx, (mg, exp) in enumerate(m.even_exps):
                    if mg == gid:
                        new_exps = list(m.even_exps)
                        if exp == 1: del new_exps[idx]
                        else: new_exps[idx] = (gid, exp - 1)
                        mon = Monomial(tuple(new_exps), m.odd_ids)
                        out[mon] = out.get(mon, Fraction(0)) + c * exp
                        break
            return Poly(self.ring, out)
        for m, c in self.terms.items():
            for pos, oid in enumerate(m.odd_ids):
                if oid == gid:
                    sign = (-1) ** pos
                    new_odds = m.odd_ids[:pos] + m.odd_ids[pos + 1:]
                    mon = Monomial(m.even_exps, new_odds)
                    out[mon] = out.get(mon, Fraction(0)) + sign * c
                    break
        return Poly(self.ring, out)

    def right_derivative(self, gen: Generator) -> 'Poly':
        if gen.parity == 0:
            return self.left_derivative(gen)
        gid = self.ring.gen_to_id[gen]
        out = {}
        for m, c in self.terms.items():
            n = len(m.odd_ids)
            for pos, oid in enumerate(m.odd_ids):
                if oid == gid:
                    sign = (-1) ** (n - pos - 1)
                    new_odds = m.odd_ids[:pos] + m.odd_ids[pos + 1:]
                    mon = Monomial(m.even_exps, new_odds)
                    out[mon] = out.get(mon, Fraction(0)) + sign * c
                    break
        return Poly(self.ring, out)

    def __repr__(self) -> str:
        if not self.terms: return "0"
        parts = []
        for m, c in sorted(self.terms.items(), key=lambda kv: (len(kv[0].even_exps), len(kv[0].odd_ids))):
            term = str(c) if c != 1 else ""
            for gid, e in m.even_exps:
                term += f" {self.ring.generators[gid].label()}^{e}" if e > 1 else f" {self.ring.generators[gid].label()}"
            for oid in m.odd_ids:
                term += f" {self.ring.generators[oid].label()}"
            parts.append(term.strip())
        return " + ".join(p for p in parts if p)

    def __eq__(self, other):
        if not isinstance(other, Poly): return False
        return self.terms == other.terms


# =============================================================================
# 2. SYMMETRIC JET BUNDLE WITH TENSOR INDEX SEPARATION
# =============================================================================
class FormalJetBundle:
    def __init__(self, ring: GradedRing, base_name: str, parity: int, ghost: int,
                 form_degree: int, rank: int, dim: int, max_order: int):
        self.generators: Dict[Tuple[int, Tuple[int, ...]], Generator] = {}
        for comp in range(rank):
            for order in range(max_order + 1):
                for alpha in itertools.combinations_with_replacement(range(dim), order):
                    gen = Generator(base_name, parity, ghost, form_degree, (comp,) + alpha)
                    ring.register(gen)
                    self.generators[(comp, alpha)] = gen

    def get(self, comp: int, alpha: Tuple[int, ...] = ()) -> Generator:
        sorted_alpha = tuple(sorted(alpha))
        return self.generators[(comp, sorted_alpha)]


# =============================================================================
# 3. UNIVERSAL TOTAL DERIVATIVE (ring-global)
# =============================================================================
class UniversalTotalDerivative:
    """D_mu acting on every registered jet generator."""
    def __init__(self, mu: int, ring: GradedRing, max_order: int):
        self.mu = mu
        self.ring = ring
        self.max_order = max_order
        self._shift: Optional[Dict[Generator, Generator]] = None

    def _build_shift(self):
        self._shift = {}
        for gen in self.ring.generators:
            if not gen.index: continue
            comp = gen.index[0]
            alpha = gen.index[1:]
            if len(alpha) >= self.max_order: continue
            new_alpha = tuple(sorted(alpha + (self.mu,)))
            for candidate in self.ring.generators:
                if candidate.name == gen.name and candidate.index == (comp,) + new_alpha:
                    self._shift[gen] = candidate
                    break

    def apply(self, poly: Poly) -> Poly:
        if self._shift is None:
            self._build_shift()
        total = poly.ring.zero()
        for gen, next_gen in self._shift.items():
            df = poly.left_derivative(gen)
            if not df.is_zero():
                total += poly.ring.var(next_gen) * df
        return total


# =============================================================================
# 4. VARIATIONAL DERIVATIVE (EULER-LAGRANGE)
# =============================================================================
class VariationalDerivative:
    """delta/delta phi^a = sum_alpha (-D)_alpha d/d phi^a_alpha, implemented exactly."""
    def __init__(self, base_name: str, comp: int, bundle: FormalJetBundle,
                 D: List[UniversalTotalDerivative]):
        self.base_name = base_name
        self.comp = comp
        self.bundle = bundle
        self.D = D

    def apply(self, density: Poly, side: str = 'left') -> Poly:
        result = density.ring.zero()
        for (c, alpha), gen in self.bundle.generators.items():
            if c != self.comp: continue
            dL = density.left_derivative(gen) if side == 'left' else density.right_derivative(gen)
            if dL.is_zero(): continue
            term = dL
            for mu in reversed(alpha):
                term = self.D[mu].apply(term)
            result += term.scale((-1) ** len(alpha))
        return result


# =============================================================================
# 5. LOCAL FUNCTIONAL & VARIATIONAL BV BRACKET
# =============================================================================
class LocalFunctional:
    def __init__(self, density: Poly):
        self.density = density

    def parity(self) -> int:
        return self.density.parity()

    def scale(self, s):
        return LocalFunctional(self.density.scale(s))

    def __add__(self, other):
        return LocalFunctional(self.density + other.density)

    def __mul__(self, other):
        return LocalFunctional(self.density * other.density)

    def __repr__(self) -> str:
        return f"int[{self.density}]"


class VariationalBVBracket:
    """Genuine local functional BV bracket using variational derivatives."""
    def __init__(self, pairs: List[Tuple[Generator, Generator]],
                 bundles: Dict[str, FormalJetBundle],
                 D: List[UniversalTotalDerivative]):
        self.pairs = pairs
        self.bundles = bundles
        self.D = D
        self.var_derivs: Dict[Generator, VariationalDerivative] = {}
        for phi, phistar in pairs:
            for gen in (phi, phistar):
                base = gen.name
                comp = gen.index[0]
                bundle = bundles.get(gen.name)
                if bundle:
                    self.var_derivs[gen] = VariationalDerivative(base, comp, bundle, D)

    def bracket(self, F: LocalFunctional, G: LocalFunctional) -> LocalFunctional:
        total = F.density.ring.zero()
        for phi, phistar in self.pairs:
            eps = phi.parity
            dRF_phi   = self.var_derivs[phi].apply(F.density, side='right')
            dLG_phistar = self.var_derivs[phistar].apply(G.density, side='left')
            dRF_phistar = self.var_derivs[phistar].apply(F.density, side='right')
            dLG_phi   = self.var_derivs[phi].apply(G.density, side='left')
            term1 = dRF_phi * dLG_phistar
            sign = (-1) ** (eps + 1)
            term2 = dRF_phistar * dLG_phi
            total = total + term1 - term2.scale(sign)
        return LocalFunctional(total)


# =============================================================================
# 6. BEREZINIAN BV LAPLACIAN & ODD SYMPLECTIC PAIRING
# =============================================================================
class OddSymplecticPairing:
    def __init__(self, bundles: Dict[str, FormalJetBundle], suffix: str = "*"):
        self.pairs: List[Tuple[Generator, Generator]] = []
        for name, bundle in bundles.items():
            af_name = name + suffix
            if af_name not in bundles: continue
            af = bundles[af_name]
            for (comp, alpha), phi in bundle.generators.items():
                phis = af.generators.get((comp, alpha))
                if phis:
                    self.pairs.append((phi, phis))


class BerezinianBVLaplacian:
    """Delta F = sum (-1)^{eps_A} d/d phi^A (dF/d phi*_A) in flat Darboux chart."""
    def __init__(self, omega: OddSymplecticPairing):
        self.omega = omega

    def apply(self, F: LocalFunctional) -> LocalFunctional:
        total = F.density.ring.zero()
        for phi, phistar in self.omega.pairs:
            eps = phi.parity
            d1 = F.density.left_derivative(phistar)
            d2 = LocalFunctional(d1).density.left_derivative(phi)
            total += d2.scale((-1) ** eps)
        return LocalFunctional(total)


# =============================================================================
# 7. HORIZONTAL DERIVATIVE d_H (true nilpotent)
# =============================================================================
class HorizontalDerivative:
    """d_H f = sum_mu (D_mu f) dx^mu, with dx^mu odd anticommuting."""
    def __init__(self, dim: int, ring: GradedRing, D: List[UniversalTotalDerivative]):
        self.dim = dim
        self.ring = ring
        self.D = D
        self.dx_vars: List[Poly] = []
        for mu in range(dim):
            gen = Generator("dx", parity=1, ghost=0, form_degree=1, index=(mu,))
            ring.register(gen)
            self.dx_vars.append(ring.var(gen))

    def apply(self, p: Poly) -> Poly:
        total = p.ring.zero()
        for mu in range(self.dim):
            d_mu_p = self.D[mu].apply(p)
            if not d_mu_p.is_zero():
                total += d_mu_p * self.dx_vars[mu]
        return total


# =============================================================================
# 8. COHOMOLOGICAL LOCAL FUNCTIONAL (quotient closed under addition)
# =============================================================================
class CohomologicalLocalFunctional:
    def __init__(self, density: Poly, factory: 'CohomologicalFactory'):
        self.density = density
        self.factory = factory
        self._el_derivs: Optional[Dict[Generator, Poly]] = None

    def _ensure_el(self):
        if self._el_derivs is None:
            self._el_derivs = {}
            for gen, op in self.factory.el_ops.items():
                self._el_derivs[gen] = op.apply(self.density, side='left')

    def is_zero(self) -> bool:
        self._ensure_el()
        return all(d.is_zero() for d in self._el_derivs.values())

    def __add__(self, other: 'CohomologicalLocalFunctional') -> 'CohomologicalLocalFunctional':
        new_density = self.density + other.density
        return CohomologicalLocalFunctional(new_density, self.factory)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CohomologicalLocalFunctional):
            return False
        self._ensure_el()
        other._ensure_el()
        if set(self._el_derivs.keys()) != set(other._el_derivs.keys()):
            return False
        for gen, d1 in self._el_derivs.items():
            d2 = other._el_derivs[gen]
            if d1 != d2:
                return False
        return True

    def __repr__(self) -> str:
        return f"[{self.density}]"


class CohomologicalFactory:
    def __init__(self, bundles: Dict[str, FormalJetBundle], D: List[UniversalTotalDerivative],
                 pairs: List[Tuple[Generator, Generator]]):
        self.el_ops: Dict[Generator, VariationalDerivative] = {}
        for phi, phistar in pairs:
            for gen in (phi, phistar):
                base = gen.name
                comp = gen.index[0]
                bundle = bundles.get(gen.name)
                if bundle:
                    self.el_ops[gen] = VariationalDerivative(base, comp, bundle, D)

    def create(self, density: Poly) -> CohomologicalLocalFunctional:
        return CohomologicalLocalFunctional(density, self)


# =============================================================================
# 9. SO(3) YANG-MILLS SYSTEM (tensor index separation)
# =============================================================================
def eps3(a: int, b: int, c: int) -> Fraction:
    if (a, b, c) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]: return Fraction(1)
    if (a, b, c) in [(2, 1, 0), (1, 0, 2), (0, 2, 1)]: return Fraction(-1)
    return Fraction(0)




from fractions import Fraction
import hashlib

DIM, NCOL = 4, 3
def ca(a, mu): return a * DIM + mu


# ---------------------------------------------------------------- FIX 2
class CorrectBVBracket(VariationalBVBracket):
    """Standard local BV antibracket: (F,G)=dR F/dq . dL G/dq* - dR F/dq* . dL G/dq."""
    def bracket(self, F, G):
        z = F.density.ring.zero()
        for phi, ph in self.pairs:
            z = (z + self.var_derivs[phi].apply(F.density, 'right')
                       * self.var_derivs[ph].apply(G.density, 'left')
                     - self.var_derivs[ph].apply(F.density, 'right')
                       * self.var_derivs[phi].apply(G.density, 'left'))
        return LocalFunctional(z)


def build_ym_bv(max_order=3):
    ring = GradedRing()
    bA  = FormalJetBundle(ring, "A",  0,  0, 0, NCOL * DIM, DIM, max_order)
    bc  = FormalJetBundle(ring, "c",  1,  1, 0, NCOL,       DIM, max_order)
    bAs = FormalJetBundle(ring, "A*", 1, -1, 0, NCOL * DIM, DIM, max_order)
    bcs = FormalJetBundle(ring, "c*", 0, -2, 0, NCOL,       DIM, max_order)
    bundles = {"A": bA, "c": bc, "A*": bAs, "c*": bcs}
    D = [UniversalTotalDerivative(mu, ring, max_order) for mu in range(DIM)]

    F2 = ring.zero()
    for mu in range(DIM):
        for nu in range(DIM):
            for a in range(NCOL):
                lin = ring.var(bA.get(ca(a, nu), (mu,))) - ring.var(bA.get(ca(a, mu), (nu,)))
                comm = ring.zero()
                for b in range(NCOL):
                    for d in range(NCOL):
                        f = eps3(a, b, d)
                        if f:
                            comm += (ring.var(bA.get(ca(b, mu))) * ring.var(bA.get(ca(d, nu)))).scale(f)
                Fa = lin + comm
                F2 += Fa * Fa
    S_kin = F2.scale(Fraction(1, 8))

    S_gh = ring.zero()
    for a in range(NCOL):
        for mu in range(DIM):
            Dc = ring.var(bc.get(a, (mu,)))
            for b in range(NCOL):
                for d in range(NCOL):
                    f = eps3(a, b, d)
                    if f:
                        Dc += (ring.var(bA.get(ca(b, mu))) * ring.var(bc.get(d))).scale(f)
            S_gh += ring.var(bAs.get(ca(a, mu))) * Dc
    for a in range(NCOL):
        for b in range(NCOL):
            for d in range(NCOL):
                f = eps3(a, b, d)
                if f:
                    S_gh += (ring.var(bcs.get(a)) * ring.var(bc.get(b))
                             * ring.var(bc.get(d))).scale(Fraction(1, 2) * f)

    pairs = [(bA.get(ca(a, mu)), bAs.get(ca(a, mu))) for a in range(NCOL) for mu in range(DIM)]
    pairs += [(bc.get(a), bcs.get(a)) for a in range(NCOL)]
    return ring, bundles, D, LocalFunctional(S_kin), LocalFunctional(S_gh), pairs


# =============================================================================
# 10. TIER-5: DIMENSION-GENERAL GAUGE BV FACTORY  (additive; build_ym_bv untouched)
# =============================================================================
def build_gauge_bv(dim: int, ncol: int = 3, max_order: int = 3, struct=eps3):
    """Gauge-theory BV jet space in ANY base dimension (the Tier-5 opener).

    Identical structure to build_ym_bv (which is this function at dim=4): fields
    A^a_mu, ghosts c^a, antifields A*, c*; the YM kinetic density F^2/8 built with
    the given structure constants; the THEORY-INDEPENDENT ghost sector
    int A* Dc + (1/2) int c* f c c;  Darboux pairs.  Returns
        ring, bundles, D, S_kin(YM), S_gh, pairs, ca
    where ca(a, mu) = a*dim + mu packs color/spacetime components for THIS dim.
    Downstream theories (Chern-Simons, BF, ...) reuse ring/bundles/D/S_gh/pairs
    and swap in their own kinetic + interaction densities."""
    def ca_(a, mu):
        return a * dim + mu
    ring = GradedRing()
    bA  = FormalJetBundle(ring, "A",  0,  0, 0, ncol * dim, dim, max_order)
    bc  = FormalJetBundle(ring, "c",  1,  1, 0, ncol,       dim, max_order)
    bAs = FormalJetBundle(ring, "A*", 1, -1, 0, ncol * dim, dim, max_order)
    bcs = FormalJetBundle(ring, "c*", 0, -2, 0, ncol,       dim, max_order)
    bundles = {"A": bA, "c": bc, "A*": bAs, "c*": bcs}
    D = [UniversalTotalDerivative(mu, ring, max_order) for mu in range(dim)]

    F2 = ring.zero()
    for mu in range(dim):
        for nu in range(dim):
            for a in range(ncol):
                lin = ring.var(bA.get(ca_(a, nu), (mu,))) - ring.var(bA.get(ca_(a, mu), (nu,)))
                comm = ring.zero()
                for b in range(ncol):
                    for d in range(ncol):
                        f = struct(a, b, d)
                        if f:
                            comm += (ring.var(bA.get(ca_(b, mu))) * ring.var(bA.get(ca_(d, nu)))).scale(f)
                Fa = lin + comm
                F2 += Fa * Fa
    S_kin = F2.scale(Fraction(1, 8))

    S_gh = ring.zero()
    for a in range(ncol):
        for mu in range(dim):
            Dc = ring.var(bc.get(a, (mu,)))
            for b in range(ncol):
                for d in range(ncol):
                    f = struct(a, b, d)
                    if f:
                        Dc += (ring.var(bA.get(ca_(b, mu))) * ring.var(bc.get(d))).scale(f)
            S_gh += ring.var(bAs.get(ca_(a, mu))) * Dc
    for a in range(ncol):
        for b in range(ncol):
            for d in range(ncol):
                f = struct(a, b, d)
                if f:
                    S_gh += (ring.var(bcs.get(a)) * ring.var(bc.get(b))
                             * ring.var(bc.get(d))).scale(Fraction(1, 2) * f)

    pairs = [(bA.get(ca_(a, mu)), bAs.get(ca_(a, mu))) for a in range(ncol) for mu in range(dim)]
    pairs += [(bc.get(a), bcs.get(a)) for a in range(ncol)]
    return ring, bundles, D, LocalFunctional(S_kin), LocalFunctional(S_gh), pairs, ca_




# =============================================================================
# LAYER-1 SELF-CHECK: the master action solves the classical master equation
# =============================================================================
def verify_master_equation(max_order: int = 3) -> bool:
    """Return True iff (S,S)=0 as a local functional (Euler-Lagrange-exact divergence)."""
    ring, bundles, D, Skin, Sgh, pairs = build_ym_bv(max_order)
    S = LocalFunctional(Skin.density + Sgh.density)
    bvc = CorrectBVBracket(pairs, bundles, D)
    fac = CohomologicalFactory(bundles, D, pairs)
    return fac.create(bvc.bracket(S, S).density).is_zero()


if __name__ == "__main__":
    import sys
    ok = verify_master_equation(3)
    print("=" * 76)
    print("bv_core.py  -  LAYER 1: BV Core Algebra (SO(3) Yang-Mills)")
    print("=" * 76)
    print(f"[{'PASS' if ok else 'FAIL'}] Classical Master Equation (S,S)=0  [antibracket, EL-exact]")
    r, b, D, Skin, Sgh, pairs = build_ym_bv(3)
    print(f"      fields/antifields: A(12) c(3) A*(12) c*(3);  generators registered: {len(r.generators)}")
    print(f"      S = 1/4 INT F^2 + INT A* Dc + 1/2 INT c* f c c   (exact rational)")
    sys.exit(0 if ok else 1)
