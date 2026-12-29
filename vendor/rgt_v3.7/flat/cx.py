#!/usr/bin/env python3
from __future__ import annotations
"""cx.py - TIER-0 substrate kernel: graded chain / cochain complexes.
=======================================================================
The third and final Tier-0 module.  A `Complex` is a sequence of free modules
graded by an integer degree, joined by differential matrices, with

    homology delegated entirely to xla   (Smith normal form -> Betti + torsion),

a bridge that builds a complex from a `gring` differential plus per-degree
monomial bases, and the stability guard lifted from bv_verify (a verdict is
certified only if stable across consecutive realization windows).

Conventions
-----------
direction = -1 : CHAIN complex.   d : C_d -> C_{d-1}.   H_d = ker d_d / im d_{d+1}.
direction = +1 : COCHAIN complex. d : C^d -> C^{d+1}.   H^d = ker d^d / im d^{d-1}.

A differential is stored by its SOURCE degree: maps[d] is the matrix of the map
OUT of degree d (C_d -> C_{d+direction}), with rows indexing the target basis
and columns the source basis.  Nilpotency d^2 = 0 means
maps[d+direction] @ maps[d] = 0.

Coefficients
------------
coeff = 'ZZ'        : homology over Z  -> Betti number + torsion coefficients
coeff = 'QQ'        : homology over Q  -> dimension (torsion is empty over a field)
coeff = ('GF', p)   : homology over GF(p) -> dimension

The SAME complex computed over Z, Q, and GF(p) exposes torsion: e.g. the real
projective plane has H_1 = Z/2 over Z, 0 over Q, and GF(2) in degree 1 over F_2.

Pure stdlib + xla + gring.  Deterministic, exact.  Run `python3 cx.py`.
"""

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Tuple, Union

import xla
from gring import GradedAlgebra, Poly, Mono, QQ, ZZ, GF, RationalField, IntegerRing, FiniteField

Coeff = Union[str, Tuple[str, int]]          # 'ZZ' | 'QQ' | ('GF', p)


# =============================================================================
#  Homology result
# =============================================================================
@dataclass
class Homology:
    dim: int                                  # Betti number (Z) or dimension (field)
    torsion: List[int] = field(default_factory=list)   # torsion coeffs (Z); [] over a field

    def __eq__(self, o) -> bool:
        return isinstance(o, Homology) and self.dim == o.dim and list(self.torsion) == list(o.torsion)

    def __repr__(self) -> str:
        s = f"rank {self.dim}"
        if self.torsion:
            s += " + " + " + ".join(f"Z/{t}" for t in self.torsion)
        return s


# =============================================================================
#  Complex
# =============================================================================
class Complex:
    def __init__(self, coeff: Coeff = 'ZZ', direction: int = -1):
        assert direction in (-1, 1), "direction must be -1 (chain) or +1 (cochain)"
        self.coeff = coeff
        self.direction = direction
        self.dim: Dict[int, int] = {}
        self.maps: Dict[int, List[list]] = {}

    # --- construction ---
    def set_module(self, degree: int, rank: int) -> None:
        if degree in self.dim and self.dim[degree] != rank:
            raise ValueError(f"module C_{degree} already has rank {self.dim[degree]} != {rank}")
        self.dim[degree] = rank

    def set_map(self, source: int, M: List[list]) -> None:
        """M is the matrix of d : C_source -> C_{source+direction}; rows = target, cols = source."""
        rows = len(M)
        cols = len(M[0]) if rows else 0
        tgt = source + self.direction
        self.set_module(source, cols)
        self.set_module(tgt, rows)
        self.maps[source] = [list(r) for r in M]

    def _dim(self, d: int) -> int:
        return self.dim.get(d, 0)

    def _out(self, d: int) -> Optional[List[list]]:
        return self.maps.get(d)

    # --- coefficient-aware helpers ---
    def _rank(self, M: Optional[List[list]]) -> int:
        if M is None:
            return 0
        if self.coeff == 'QQ':
            return xla.rank_QQ(M)
        if self.coeff == 'ZZ':
            return xla.rank_ZZ(M)
        return xla.rank_modp(M, self.coeff[1])

    def _is_zero_matrix(self, M: List[list]) -> bool:
        if isinstance(self.coeff, tuple):                # GF(p)
            p = self.coeff[1]
            return all(x % p == 0 for row in M for x in row)
        return all(x == 0 for row in M for x in row)

    # --- structure ---
    def degrees(self) -> List[int]:
        ds = set(self.dim) | set(self.maps) | {s + self.direction for s in self.maps}
        return sorted(ds)

    def is_complex(self) -> bool:
        """Verify d^2 = 0 on every composable pair."""
        for d in self.maps:
            nxt = d + self.direction
            if nxt in self.maps:
                comp = xla.matmul(self.maps[nxt], self.maps[d])
                if not self._is_zero_matrix(comp):
                    return False
        return True

    def homology(self, d: int) -> Homology:
        dn = self._dim(d)
        D_in = self._out(d)                       # outgoing from C_d  (dn columns)
        D_out = self._out(d - self.direction)     # incoming to C_d    (dn rows)
        if self.coeff == 'ZZ':
            betti, tors = xla.homology(dn, D_in, D_out)
            return Homology(betti, tors)
        dim = (dn - self._rank(D_in)) - self._rank(D_out)
        return Homology(dim, [])

    def all_homology(self) -> Dict[int, Homology]:
        return {d: self.homology(d) for d in self.degrees()}

    def betti_numbers(self) -> Dict[int, int]:
        return {d: h.dim for d, h in self.all_homology().items()}

    def euler_characteristic(self) -> int:
        return sum((-1) ** d * r for d, r in self.dim.items())


# =============================================================================
#  Bridge: build a Complex from a gring differential + monomial bases
# =============================================================================
def _coeff_of(alg: GradedAlgebra) -> Coeff:
    R = alg.coeff
    if isinstance(R, RationalField):
        return 'QQ'
    if isinstance(R, IntegerRing):
        return 'ZZ'
    if isinstance(R, FiniteField):
        return ('GF', R.p)
    raise ValueError("unknown coefficient ring")

def _mono_of(p: Poly) -> Mono:
    if len(p.terms) != 1:
        raise ValueError("basis elements must be single monomials")
    return next(iter(p.terms))

def _convert(cval, coeff: Coeff):
    if coeff == 'ZZ':
        if isinstance(cval, Fraction):
            if cval.denominator != 1:
                raise ValueError(f"non-integer coefficient {cval} in a ZZ complex")
            return int(cval)
        return int(cval)
    if coeff == 'QQ':
        return Fraction(cval)
    p = coeff[1]                                  # GF(p)
    if isinstance(cval, Fraction):
        return (cval.numerator * pow(cval.denominator, p - 2, p)) % p
    return int(cval) % p


def complex_from_differential(alg: GradedAlgebra,
                              diff: Callable[[Poly], Poly],
                              bases: Dict[int, List[Poly]],
                              direction: int,
                              coeff: Optional[Coeff] = None,
                              strict: bool = True) -> Complex:
    """Realize the complex (span of `bases[d]`, `diff`) as integer/rational matrices.

    bases[d] is a list of single-monomial gring polynomials spanning C_d.  For each
    source degree d, the matrix of d : C_d -> C_{d+direction} is built by applying
    `diff` to each source basis element and reading coordinates in the target basis.
    strict=True raises if `diff` produces a monomial outside the target basis (a
    completeness check); strict=False drops it (a finite-window realization).
    """
    if coeff is None:
        coeff = _coeff_of(alg)
    cx = Complex(coeff=coeff, direction=direction)
    for d, B in bases.items():
        cx.set_module(d, len(B))
    for d, B in sorted(bases.items()):
        tgt = d + direction
        if tgt not in bases:
            continue
        target = bases[tgt]
        tindex = {_mono_of(t): i for i, t in enumerate(target)}
        M = [[0] * len(B) for _ in range(len(target))]
        for j, src in enumerate(B):
            out = diff(src)
            for mono, cval in out.terms.items():
                if mono in tindex:
                    M[tindex[mono]][j] = _convert(cval, coeff)
                elif strict:
                    raise ValueError(
                        f"differential of basis[{d}][{j}] left the target basis "
                        f"(degree {tgt}); set strict=False for a finite-window realization")
        cx.set_map(d, M)
    return cx


# =============================================================================
#  Stability guard (lifted & generalized from bv_verify)
# =============================================================================
def stability_window(fn: Callable[[int], object], base: int, margin: int = 1) -> Dict[int, object]:
    """Evaluate a realization-dependent verdict across windows [base .. base+margin]."""
    return {w: fn(w) for w in range(base, base + margin + 1)}

def is_stable(verdicts: Dict[int, object]) -> bool:
    """Stable iff >= 2 windows and every verdict is equal."""
    vals = list(verdicts.values())
    return len(vals) >= 2 and all(v == vals[0] for v in vals)

def certify_stable(fn: Callable[[int], object], base: int, margin: int = 1):
    """Return (stable, value, verdicts); value is the common verdict iff stable else None."""
    v = stability_window(fn, base, margin)
    if is_stable(v):
        return True, next(iter(v.values())), v
    return False, None, v

def report_stable(name: str, fn: Callable[[int], object], base: int, margin: int, R: list) -> bool:
    stable, value, v = certify_stable(fn, base, margin)
    win = f"orders {min(v)}-{max(v)}"
    if stable:
        R.append(True); print(f"[PASS] {name}  [STABLE across {win}: {value}]")
    else:
        detail = ", ".join(f"order {o}={val}" for o, val in sorted(v.items()))
        R.append(False); print(f"[UNSTABLE->REFUSED] {name}  [{detail}]")
    return stable


# =============================================================================
#  SELF-TEST
# =============================================================================
def _eps3(a, b, c) -> int:
    if (a, b, c) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        return 1
    if (a, b, c) in [(2, 1, 0), (1, 0, 2), (0, 2, 1)]:
        return -1
    return 0


def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("cx.py  -  TIER-0 chain/cochain complex self-test")
    print("=" * 84)

    # ---- cellular complexes over Z (Betti + torsion) ----
    print("\n--- cellular homology over Z ---")
    # circle S^1: one 0-cell, one 1-cell, d_1 = 0
    s1 = Complex('ZZ', direction=-1)
    s1.set_module(0, 1); s1.set_module(1, 1); s1.set_map(1, [[0]])
    T("S^1 : H_0 = Z, H_1 = Z",
      s1.homology(0) == Homology(1, []) and s1.homology(1) == Homology(1, []))
    T("S^1 : Euler characteristic 0", s1.euler_characteristic() == 0)

    # 2-sphere S^2: one 0-cell, one 2-cell, no 1-cell.  All boundaries are zero,
    # so no maps are set (absent map == zero map); C_1 has rank 0.
    s2 = Complex('ZZ', direction=-1)
    s2.set_module(0, 1); s2.set_module(1, 0); s2.set_module(2, 1)
    h = s2.all_homology()
    T("S^2 : H_0 = Z, H_1 = 0, H_2 = Z",
      h[0] == Homology(1, []) and h[1] == Homology(0, []) and h[2] == Homology(1, []))
    T("S^2 : Euler characteristic 2", s2.euler_characteristic() == 2)

    # real projective plane RP^2 (cellular): C_2 --x2--> C_1 --0--> C_0
    def rp2(coeff):
        c = Complex(coeff, direction=-1)
        c.set_module(0, 1); c.set_module(1, 1); c.set_module(2, 1)
        c.set_map(1, [[0]]); c.set_map(2, [[2]])
        return c
    rz = rp2('ZZ')
    T("RP^2 over Z : H_0 = Z, H_1 = Z/2 (torsion!), H_2 = 0",
      rz.homology(0) == Homology(1, []) and rz.homology(1) == Homology(0, [2])
      and rz.homology(2) == Homology(0, []))
    T("RP^2 is a valid complex (d^2 = 0)", rz.is_complex())

    # SAME complex, three coefficient rings -> torsion becomes visible over F_2
    rq = rp2('QQ'); rf = rp2(('GF', 2))
    T("RP^2 over Q : dims (1,0,0)  [torsion invisible over a field]",
      rq.homology(0).dim == 1 and rq.homology(1).dim == 0 and rq.homology(2).dim == 0)
    T("RP^2 over F_2 : dims (1,1,1)  [Z/2 lights up: x2 == 0 mod 2]",
      rf.homology(0).dim == 1 and rf.homology(1).dim == 1 and rf.homology(2).dim == 1)
    # Euler characteristic is coefficient-independent and = alternating Betti/dim sum
    chi = rz.euler_characteristic()
    T("RP^2 Euler char 1 = alternating dim sum over Q and F_2",
      chi == 1
      and chi == rq.homology(0).dim - rq.homology(1).dim + rq.homology(2).dim
      and chi == rf.homology(0).dim - rf.homology(1).dim + rf.homology(2).dim)

    # teeth: a deliberately broken "complex" (d^2 != 0) is detected
    bad = Complex('ZZ', direction=-1)
    bad.set_map(2, [[1]]); bad.set_map(1, [[1]])     # d_1 d_2 = [[1]] != 0
    T("is_complex detects d^2 != 0 (teeth)", not bad.is_complex())

    # ---- the payoff: full substrate computes su(2) Lie-algebra cohomology ----
    print("\n--- gring -> cx -> xla : Chevalley-Eilenberg cohomology of su(2) ---")
    alg = GradedAlgebra(QQ, n_deg=1)
    th = [alg.register(f"th{a}", parity=1, degree=(1,), index=(a,)) for a in range(3)]
    # CE differential on generators: d theta^c = -1/2 sum eps_{abc} theta^a theta^b
    dgen: Dict[int, Poly] = {}
    for c in range(3):
        expr = alg.zero()
        for a in range(3):
            for b in range(3):
                e = _eps3(a, b, c)
                if e:
                    expr = expr + (alg.var(th[a]) * alg.var(th[b])).scale(Fraction(-1, 2) * e)
        dgen[th[c].gid] = expr

    def ce_diff(p: Poly) -> Poly:
        # extend dgen as an odd derivation by graded Leibniz (Koszul sign per odd hop)
        out = alg.zero()
        for m, coef in p.terms.items():
            factors = list(m.odd_ids)              # exterior algebra: even part empty
            for k, gid in enumerate(factors):
                dg = dgen.get(gid)
                if dg is None or dg.is_zero():
                    continue
                term = alg.one()
                for j, gj in enumerate(factors):
                    term = term * (dg if j == k else alg.var(alg.generators[gj]))
                out = out + term.scale(coef * ((-1) ** k))
        return out

    bases = {
        0: [alg.one()],
        1: [alg.var(th[a]) for a in range(3)],
        2: [alg.var(th[0]) * alg.var(th[1]),
            alg.var(th[0]) * alg.var(th[2]),
            alg.var(th[1]) * alg.var(th[2])],
        3: [alg.var(th[0]) * alg.var(th[1]) * alg.var(th[2])],
    }
    ce = complex_from_differential(alg, ce_diff, bases, direction=+1, coeff='QQ', strict=True)
    T("CE differential is nilpotent (d^2 = 0)  <=>  Jacobi identity for su(2)", ce.is_complex())
    betti = ce.betti_numbers()
    T("H*(su(2)) Betti numbers (1,0,0,1)  [known: exterior algebra on a degree-3 class]",
      [betti[k] for k in range(4)] == [1, 0, 0, 1])
    T("H*(su(2)) Euler characteristic 0",
      ce.euler_characteristic() == 0 and (betti[0] - betti[1] + betti[2] - betti[3]) == 0)

    # ---- stability guard (lifted from bv_verify, generalized to homology verdicts) ----
    print("\n--- stability guard ---")
    stable_fn = lambda w: Homology(1, [2])               # same verdict at every window
    unstable_fn = lambda w: Homology(w, [])              # verdict drifts with the window
    cs, val, _ = certify_stable(stable_fn, 3, margin=1)
    cu, _, _ = certify_stable(unstable_fn, 3, margin=1)
    T("guard certifies a window-stable homology verdict", cs and val == Homology(1, [2]))
    T("guard refuses a window-dependent homology verdict", not cu)
    rs_ok = report_stable("synthetic stable homology", stable_fn, 3, 1, [])
    T("report_stable announces STABLE for a stable verdict", rs_ok)

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  CX TIER-0 KERNEL CERTIFIED (TIER 0 COMPLETE)" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
