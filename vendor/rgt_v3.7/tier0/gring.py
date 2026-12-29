#!/usr/bin/env python3
from __future__ import annotations
"""gring.py - TIER-0 substrate kernel: the parameterized graded algebra.
==========================================================================
The exact graded-(super)commutative polynomial algebra at the base of the whole
suite, factored out of bv_core and generalized over three parameters:

    R  - the COEFFICIENT RING        (QQ, ZZ, or GF(p); pluggable CoeffRing)
    G  - the GRADING GROUP           (Z^n; each generator carries a multidegree)
    parity - the EVEN/ODD assignment (even generators commute; odd ones
             anticommute and square to zero -- the Koszul sign rule)

The Koszul sign is the canonical sign rule of graded-commutative algebra and is
the only one this monomial representation supports (even part stored as
exponents, odd part as a sorted index set with the permutation sign).  Exotic
braided / q-deformed signs would need a different representation and are out of
scope; this kernel covers BV, BRST/Chevalley-Eilenberg, exterior/de Rham, and
mod-p homology by varying (R, G, parity) only.

Specializations:
    BV (so(3) YM)       R=QQ,    G=Z^2 (ghost,form),  even {A,c*}, odd {c,A*,dx}
    de Rham             R=QQ,    G=Z^1 (form degree),  even functions, odd dx^mu
    Chevalley-Eilenberg R=QQ/ZZ, G=Z^1 (CE degree),    odd dual generators theta^a
    mod-p topology      R=GF(p), G=Z^1,                as needed

Pure stdlib, exact arithmetic, deterministic.  Run `python3 gring.py` for the
self-test, which includes a bit-for-bit cross-check against the locked bv_core.
"""

from fractions import Fraction
from typing import Dict, List, Optional, Tuple


# =============================================================================
# 1.  COEFFICIENT RINGS  R
# =============================================================================
class CoeffRing:
    """Exact commutative coefficient ring interface.  Elements are native Python
    values (int for ZZ/GF(p), Fraction for QQ); the ring supplies the arithmetic."""
    name = "?"
    def zero(self): raise NotImplementedError
    def one(self): raise NotImplementedError
    def add(self, a, b): raise NotImplementedError
    def mul(self, a, b): raise NotImplementedError
    def neg(self, a): raise NotImplementedError
    def sub(self, a, b): return self.add(a, self.neg(b))
    def coerce(self, x: int): raise NotImplementedError
    def normalize(self, a): return a
    def is_zero(self, a) -> bool: raise NotImplementedError
    def eq(self, a, b) -> bool: return self.is_zero(self.sub(a, b))


class RationalField(CoeffRing):
    name = "QQ"
    def zero(self): return Fraction(0)
    def one(self): return Fraction(1)
    def add(self, a, b): return a + b
    def mul(self, a, b): return a * b
    def neg(self, a): return -a
    def coerce(self, x): return Fraction(x)
    def is_zero(self, a) -> bool: return a == 0


class IntegerRing(CoeffRing):
    name = "ZZ"
    def zero(self): return 0
    def one(self): return 1
    def add(self, a, b): return a + b
    def mul(self, a, b): return a * b
    def neg(self, a): return -a
    def coerce(self, x): return int(x)
    def is_zero(self, a) -> bool: return a == 0


class FiniteField(CoeffRing):
    """GF(p) for prime p (exact modular arithmetic)."""
    def __init__(self, p: int):
        self.p = p
        self.name = f"GF({p})"
    def zero(self): return 0
    def one(self): return 1 % self.p
    def add(self, a, b): return (a + b) % self.p
    def mul(self, a, b): return (a * b) % self.p
    def neg(self, a): return (-a) % self.p
    def coerce(self, x): return x % self.p
    def normalize(self, a): return a % self.p
    def is_zero(self, a) -> bool: return a % self.p == 0
    def inv(self, a):
        if a % self.p == 0:
            raise ZeroDivisionError("0 has no inverse in GF(p)")
        return pow(a, self.p - 2, self.p)


QQ = RationalField()
ZZ = IntegerRing()
def GF(p: int) -> FiniteField:
    return FiniteField(p)


# =============================================================================
# 2.  GENERATORS, MONOMIALS, ALGEBRA
# =============================================================================
class Gen:
    __slots__ = ("name", "parity", "degree", "index", "gid")
    def __init__(self, name: str, parity: int, degree: Tuple[int, ...],
                 index: Tuple[int, ...], gid: int):
        self.name = name
        self.parity = parity & 1
        self.degree = degree
        self.index = index
        self.gid = gid
    def label(self) -> str:
        if self.index:
            mi = ",".join(map(str, self.index[1:]))
            return f"{self.name}^{self.index[0]}" + (f"_{{{mi}}}" if mi else "")
        return self.name
    def __repr__(self): return self.label()


class Mono:
    __slots__ = ("even_exps", "odd_ids", "_hash")
    def __init__(self, even_exps: Tuple[Tuple[int, int], ...], odd_ids: Tuple[int, ...]):
        self.even_exps = even_exps
        self.odd_ids = odd_ids
        self._hash = hash((even_exps, odd_ids))
    def parity(self) -> int:
        return len(self.odd_ids) & 1
    def __eq__(self, o) -> bool:
        return isinstance(o, Mono) and self.even_exps == o.even_exps and self.odd_ids == o.odd_ids
    def __hash__(self) -> int:
        return self._hash


class GradedAlgebra:
    """Free graded-commutative algebra over a CoeffRing, multidegrees in Z^n_deg."""
    def __init__(self, coeff: CoeffRing, n_deg: int = 1):
        self.coeff = coeff
        self.n_deg = n_deg
        self.generators: List[Gen] = []
        self._by_key: Dict[Tuple, Gen] = {}

    def register(self, name: str, parity: int,
                 degree: Optional[Tuple[int, ...]] = None,
                 index: Tuple[int, ...] = ()) -> Gen:
        if degree is None:
            degree = (0,) * self.n_deg
        if len(degree) != self.n_deg:
            raise ValueError(f"degree must have length {self.n_deg}")
        key = (name, parity & 1, tuple(degree), tuple(index))
        if key in self._by_key:
            return self._by_key[key]
        g = Gen(name, parity, tuple(degree), tuple(index), len(self.generators))
        self.generators.append(g)
        self._by_key[key] = g
        return g

    def zero(self) -> "Poly":
        return Poly(self, {})
    def one(self) -> "Poly":
        return Poly(self, {Mono((), ()): self.coeff.one()})
    def var(self, g: Gen) -> "Poly":
        if g.parity == 0:
            return Poly(self, {Mono(((g.gid, 1),), ()): self.coeff.one()})
        return Poly(self, {Mono((), (g.gid,)): self.coeff.one()})


class Poly:
    __slots__ = ("alg", "terms")
    def __init__(self, alg: GradedAlgebra, terms: Optional[Dict[Mono, object]] = None):
        self.alg = alg
        self.terms: Dict[Mono, object] = {}
        if terms:
            R = alg.coeff
            for m, c in terms.items():
                c = R.normalize(c)
                if R.is_zero(c):
                    continue
                odd = tuple(sorted(m.odd_ids))
                if len(odd) != len(set(odd)):           # odd^2 = 0
                    continue
                mm = Mono(m.even_exps, odd)
                if mm in self.terms:
                    s = R.add(self.terms[mm], c)
                    if R.is_zero(s):
                        del self.terms[mm]
                    else:
                        self.terms[mm] = s
                else:
                    self.terms[mm] = c

    # --- structure ---
    def is_zero(self) -> bool:
        return len(self.terms) == 0
    def __eq__(self, o) -> bool:
        return isinstance(o, Poly) and self.terms == o.terms

    def parity(self) -> int:
        if not self.terms:
            return 0
        ps = {m.parity() for m in self.terms}
        return next(iter(ps)) if len(ps) == 1 else -1

    # --- ring operations ---
    def scale(self, s) -> "Poly":
        R = self.alg.coeff
        c = R.coerce(s) if isinstance(s, int) else s
        return Poly(self.alg, {m: R.mul(c, v) for m, v in self.terms.items()})

    def __add__(self, o: "Poly") -> "Poly":
        R = self.alg.coeff
        out = dict(self.terms)
        for m, c in o.terms.items():
            out[m] = R.add(out[m], c) if m in out else c
        return Poly(self.alg, out)

    def __sub__(self, o: "Poly") -> "Poly":
        return self + o.scale(-1)

    def __mul__(self, o: "Poly") -> "Poly":
        R = self.alg.coeff
        out: Dict[Mono, object] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in o.terms.items():
                even = self._merge_even(m1.even_exps, m2.even_exps)
                sign, odd = self._merge_odds(m1.odd_ids, m2.odd_ids)
                if sign == 0:
                    continue
                c = R.mul(c1, c2)
                if sign < 0:
                    c = R.neg(c)
                mon = Mono(even, odd)
                out[mon] = R.add(out[mon], c) if mon in out else c
        return Poly(self.alg, out)

    @staticmethod
    def _merge_even(a, b):
        d: Dict[int, int] = {}
        for gid, e in a:
            d[gid] = d.get(gid, 0) + e
        for gid, e in b:
            d[gid] = d.get(gid, 0) + e
        return tuple(sorted((g, e) for g, e in d.items() if e > 0))

    @staticmethod
    def _merge_odds(a, b):
        merged: List[int] = []
        sign = 1
        i = j = 0
        la, lb = len(a), len(b)
        while i < la and j < lb:
            if a[i] == b[j]:
                return 0, ()                       # repeated odd generator -> 0
            if a[i] < b[j]:
                merged.append(a[i]); i += 1
            else:
                merged.append(b[j]); sign *= (-1) ** (la - i); j += 1
        merged.extend(a[i:]); merged.extend(b[j:])
        return sign, tuple(merged)

    # --- graded derivations ---
    def left_derivative(self, g: Gen) -> "Poly":
        R = self.alg.coeff
        gid = g.gid
        out: Dict[Mono, object] = {}
        if g.parity == 0:
            for m, c in self.terms.items():
                for idx, (mg, exp) in enumerate(m.even_exps):
                    if mg == gid:
                        ne = list(m.even_exps)
                        if exp == 1:
                            del ne[idx]
                        else:
                            ne[idx] = (gid, exp - 1)
                        mon = Mono(tuple(ne), m.odd_ids)
                        val = R.mul(c, R.coerce(exp))
                        out[mon] = R.add(out[mon], val) if mon in out else val
                        break
            return Poly(self.alg, out)
        for m, c in self.terms.items():
            for pos, oid in enumerate(m.odd_ids):
                if oid == gid:
                    val = R.neg(c) if (pos & 1) else c
                    mon = Mono(m.even_exps, m.odd_ids[:pos] + m.odd_ids[pos + 1:])
                    out[mon] = R.add(out[mon], val) if mon in out else val
                    break
        return Poly(self.alg, out)

    def right_derivative(self, g: Gen) -> "Poly":
        if g.parity == 0:
            return self.left_derivative(g)
        R = self.alg.coeff
        gid = g.gid
        out: Dict[Mono, object] = {}
        for m, c in self.terms.items():
            nlen = len(m.odd_ids)
            for pos, oid in enumerate(m.odd_ids):
                if oid == gid:
                    val = R.neg(c) if ((nlen - pos - 1) & 1) else c
                    mon = Mono(m.even_exps, m.odd_ids[:pos] + m.odd_ids[pos + 1:])
                    out[mon] = R.add(out[mon], val) if mon in out else val
                    break
        return Poly(self.alg, out)

    # --- grading ---
    def _mono_degree(self, m: Mono) -> Tuple[int, ...]:
        deg = [0] * self.alg.n_deg
        for gid, e in m.even_exps:
            gd = self.alg.generators[gid].degree
            for k in range(self.alg.n_deg):
                deg[k] += gd[k] * e
        for oid in m.odd_ids:
            gd = self.alg.generators[oid].degree
            for k in range(self.alg.n_deg):
                deg[k] += gd[k]
        return tuple(deg)

    def degree(self) -> Optional[Tuple[int, ...]]:
        """Multidegree if the polynomial is homogeneous, else None."""
        if not self.terms:
            return None
        degs = {self._mono_degree(m) for m in self.terms}
        return next(iter(degs)) if len(degs) == 1 else None

    def split_by_degree(self) -> Dict[Tuple[int, ...], "Poly"]:
        buckets: Dict[Tuple[int, ...], Dict[Mono, object]] = {}
        for m, c in self.terms.items():
            buckets.setdefault(self._mono_degree(m), {})[m] = c
        return {d: Poly(self.alg, t) for d, t in buckets.items()}

    def __repr__(self) -> str:
        if not self.terms:
            return "0"
        parts = []
        for m, c in sorted(self.terms.items(),
                           key=lambda kv: (len(kv[0].even_exps), len(kv[0].odd_ids))):
            seg = [str(c)]
            for gid, e in m.even_exps:
                lab = self.alg.generators[gid].label()
                seg.append(f"{lab}^{e}" if e > 1 else lab)
            for oid in m.odd_ids:
                seg.append(self.alg.generators[oid].label())
            parts.append(" ".join(seg))
        return " + ".join(parts)


# =============================================================================
# 2b. GRADED DERIVATIONS  (extend a seed on generators by the Koszul Leibniz rule)
# =============================================================================
class GradedDerivation:
    """A graded derivation of given parity, fixed by its action on the generators
    (the seed: gid -> Poly) and extended to the whole algebra by graded Leibniz:

        D(f_1 ... f_n) = sum_k (-1)^{|D|(|f_1|+...+|f_{k-1}|)} f_1 ...(D f_k)... f_n

    parity = 1 -> odd (d, BRST, Koszul-Tate);  parity = 0 -> even (Lie derivative).
    This is the purely algebraic derivation; jet-aware prolongation is a Tier-1 add-on.
    """
    def __init__(self, alg: GradedAlgebra, seed: Dict[int, "Poly"], parity: int = 1):
        self.alg = alg
        self.seed = dict(seed)
        self.parity = parity & 1

    def apply(self, p: "Poly") -> "Poly":
        alg = self.alg
        out = alg.zero()
        for m, coef in p.terms.items():
            factors: List[int] = []
            for gid, e in m.even_exps:
                factors.extend([gid] * e)
            factors.extend(m.odd_ids)
            for k, gid in enumerate(factors):
                dg = self.seed.get(gid)
                if dg is None or dg.is_zero():
                    continue
                sigma = (sum(alg.generators[factors[j]].parity for j in range(k)) & 1) if self.parity else 0
                term = alg.one()
                for j, gj in enumerate(factors):
                    term = term * (dg if j == k else alg.var(alg.generators[gj]))
                out = out + term.scale(coef * ((-1) ** sigma))
        return out


# =============================================================================
# 3.  SELF-TEST  (incl. bit-for-bit cross-check against locked bv_core)
# =============================================================================
def _inv_sign(items) -> int:
    """Sign of the permutation sorting `items` (all odd -> Koszul -1 per swap)."""
    s = 1
    a = list(items)
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            if a[i] > a[j]:
                s = -s
    return s

def _canon(poly, id2ni) -> Dict[Tuple, Fraction]:
    """Library-independent normal form: {(even_key, sorted_odd_key): Fraction}.
    Extracts the Koszul permutation sign so two libraries with different internal
    generator orderings compare equal."""
    out: Dict[Tuple, Fraction] = {}
    for m, c in poly.terms.items():
        even_key = tuple(sorted((id2ni[gid], e) for gid, e in m.even_exps))
        odd_ni = [id2ni[oid] for oid in m.odd_ids]
        sign = _inv_sign(odd_ni)
        odd_key = tuple(sorted(odd_ni))
        key = (even_key, odd_key)
        val = Fraction(c) * sign
        out[key] = out.get(key, Fraction(0)) + val
    return {k: v for k, v in out.items() if v != 0}


def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 80)
    print("gring.py  -  TIER-0 parameterized graded algebra self-test")
    print("=" * 80)

    # ---- graded-commutative arithmetic over QQ ----
    print("\n--- graded-commutative algebra over QQ (Koszul signs) ---")
    A = GradedAlgebra(QQ, n_deg=1)
    x = A.register("x", 0, (0,)); y = A.register("y", 0, (0,))
    a = A.register("a", 1, (1,)); b = A.register("b", 1, (1,)); c = A.register("c", 1, (1,))
    X, Y, Aa, Bb, Cc = A.var(x), A.var(y), A.var(a), A.var(b), A.var(c)
    T("even generators commute: x y = y x", (X * Y) == (Y * X))
    T("odd generators anticommute: a b = -(b a)", (Aa * Bb) == (Bb * Aa).scale(-1))
    T("odd square is zero: a a = 0", (Aa * Aa).is_zero())
    T("even passes through odd: x a = a x", (X * Aa) == (Aa * X))
    T("triple odd reorder sign: a b c = -(b a c)", (Aa * Bb * Cc) == (Bb * Aa * Cc).scale(-1))
    T("associativity with odds: (a b) c = a (b c)", ((Aa * Bb) * Cc) == (Aa * (Bb * Cc)))
    T("distributivity: x(y+a) = xy + xa", (X * (Y + Aa)) == (X * Y + X * Aa))
    # Leibniz: d/da (a b) = b ;  d/da (b a) = -b
    T("left derivative d/da (a b) = b", (Aa * Bb).left_derivative(a) == Bb)
    T("left derivative d/da (b a) = -b", (Bb * Aa).left_derivative(a) == Bb.scale(-1))
    T("right derivative d/da (a b) = -b", (Aa * Bb).right_derivative(a) == Bb.scale(-1))

    # ---- ZZ coefficients ----
    print("\n--- integer (ZZ) coefficients ---")
    Az = GradedAlgebra(ZZ, n_deg=1)
    xz = Az.register("x", 0); yz = Az.register("y", 0)
    Xz, Yz = Az.var(xz), Az.var(yz)
    lhs = (Xz.scale(2) + Yz.scale(3)) * Xz
    rhs = (Xz * Xz).scale(2) + (Xz * Yz).scale(3)
    T("(2x+3y) x = 2x^2 + 3xy over ZZ", lhs == rhs)

    # ---- GF(p) coefficients ----
    print("\n--- finite-field GF(p) coefficients ---")
    A2 = GradedAlgebra(GF(2), n_deg=1)
    x2 = A2.register("x", 0); y2 = A2.register("y", 0)
    X2, Y2 = A2.var(x2), A2.var(y2)
    fd = (X2 + Y2) * (X2 + Y2)                       # freshman's dream over GF(2)
    T("freshman's dream over GF(2): (x+y)^2 = x^2 + y^2",
      fd == (X2 * X2 + Y2 * Y2))
    F5 = GF(5)
    T("GF(5) arithmetic: 3+4=2, 3*4=2, -3=2",
      F5.add(3, 4) == 2 and F5.mul(3, 4) == 2 and F5.neg(3) == 2)
    A5 = GradedAlgebra(F5, n_deg=1); z5 = A5.register("z", 0); Z5 = A5.var(z5)
    T("GF(5) scaling: 3*(4 z) = 2 z", Z5.scale(4).scale(3) == Z5.scale(2))

    # ---- multidegree / grading ----
    print("\n--- multidegree grading (G = Z^2) ---")
    Ag = GradedAlgebra(QQ, n_deg=2)
    p = Ag.register("p", 0, (1, 0)); q = Ag.register("q", 1, (0, 1))
    P, Q = Ag.var(p), Ag.var(q)
    T("homogeneous degree of p^2 q = (2,1)", ((P * P) * Q).degree() == (2, 1))
    T("inhomogeneous p + q has no single degree", (P + Q).degree() is None)
    sd = (P + (P * P)).split_by_degree()
    T("split_by_degree separates components", set(sd.keys()) == {(1, 0), (2, 0)})

    # ---- graded derivations (Koszul Leibniz extension) ----
    print("\n--- graded derivations ---")
    Dodd = GradedDerivation(A, {a.gid: X, b.gid: Y}, parity=1)
    T("odd derivation Leibniz: D(a b) = D(a) b - a D(b)",
      Dodd.apply(Aa * Bb) == (X * Bb - Aa * Y))
    Deven = GradedDerivation(A, {a.gid: X, b.gid: Y}, parity=0)
    T("even derivation Leibniz: D(a b) = D(a) b + a D(b)",
      Deven.apply(Aa * Bb) == (X * Bb + Aa * Y))
    ce_seed = {a.gid: (Bb * Cc).scale(-1), b.gid: (Cc * Aa).scale(-1), c.gid: (Aa * Bb).scale(-1)}
    Dce = GradedDerivation(A, ce_seed, parity=1)
    T("su(2) CE derivation is nilpotent: D^2(theta^a) = 0 for all a",
      all(Dce.apply(Dce.apply(g)).is_zero() for g in (Aa, Bb, Cc)))

    # ---- BIT-FOR-BIT CROSS-CHECK AGAINST LOCKED bv_core ----
    print("\n--- cross-check: gring(QQ) reproduces bv_core arithmetic exactly ---")
    try:
        import bv_core as bvc
        bring, bbundles, bD, bSkin, bSgh, bpairs = bvc.build_ym_bv(1)
        bA, bc_, bAs, bcs = bbundles["A"], bbundles["c"], bbundles["A*"], bbundles["c*"]
        # pick a sector-covering set of bv_core generators
        bv_gens = [bA.get(bvc.ca(0, 0)), bA.get(bvc.ca(1, 1)),
                   bc_.get(0), bc_.get(1),
                   bAs.get(bvc.ca(0, 0)), bAs.get(bvc.ca(1, 1)),
                   bcs.get(0), bcs.get(1)]
        # build matching gring generators (same name/parity/index)
        G = GradedAlgebra(QQ, n_deg=2)
        gmap = {}
        for g in bv_gens:
            gg = G.register(g.name, g.parity, (g.ghost, g.form_degree), g.index)
            gmap[bring.gen_to_id[g]] = gg
        bid2ni = {bring.gen_to_id[g]: (g.name, g.index) for g in bv_gens}
        gid2ni = {gg.gid: (gg.name, gg.index) for gg in gmap.values()}

        def bv(g):  return bring.var(g)
        def gr(g):  return G.var(gmap[bring.gen_to_id[g]])
        gA0, gA1, gc0, gc1, gAs0, gAs1, gcs0, gcs1 = [gr(g) for g in bv_gens]
        bA0, bA1, bc0, bc1, bAs0, bAs1, bcs0, bcs1 = [bv(g) for g in bv_gens]

        # battery of expressions exercising products, signs, derivatives
        gring_results = [
            gA0 * gc0, gc0 * gA0, gAs0 * gc0, gc0 * gAs0, gc0 * gc0,
            gc0 * gAs0 * gc1, gA0 * gA1, (gA0 + gA1) * gc0,
            (gAs0 * gc0).left_derivative(gmap[bring.gen_to_id[bv_gens[2]]]),   # d/dc0
            (gc0 * gc1).right_derivative(gmap[bring.gen_to_id[bv_gens[2]]]),
        ]
        c0gen = bv_gens[2]
        bv_results = [
            bA0 * bc0, bc0 * bA0, bAs0 * bc0, bc0 * bAs0, bc0 * bc0,
            bc0 * bAs0 * bc1, bA0 * bA1, (bA0 + bA1) * bc0,
            (bAs0 * bc0).left_derivative(c0gen),
            (bc0 * bc1).right_derivative(c0gen),
        ]
        cross_ok = all(_canon(g, gid2ni) == _canon(b, bid2ni)
                       for g, b in zip(gring_results, bv_results))
        T("gring(QQ) == bv_core on 10-expression battery (products, signs, derivatives)",
          cross_ok)
    except Exception as e:                                   # pragma: no cover
        T(f"cross-check against bv_core (exception: {e})", False)

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 80)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  GRING TIER-0 KERNEL CERTIFIED (faithful bv_core generalization)"
             if ok else "   -  SOME FAILED"))
    print("=" * 80)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
