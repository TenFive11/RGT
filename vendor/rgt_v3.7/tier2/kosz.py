#!/usr/bin/env python3
from __future__ import annotations
"""kosz.py - TIER-2 functor: Koszul complexes and Koszul homology (exact).
=========================================================================
The Koszul complex K(f_1,...,f_n; W) of n commuting operators f_1,...,f_n acting
on a finite-dimensional space W:

        K_p = Λ^p(k^n) ⊗ W ,
        d(e_S ⊗ w) = Σ_{j∈S} (-1)^{pos(j,S)} e_{S∖j} ⊗ f_j(w).

This is the tensor product ⊗_i ( W --f_i--> W ) of two-term complexes, so d² = 0
exactly when the f_i commute (verified).  Koszul homology detects regular
sequences and depth: H_i(K) measures the failure of (f_1,...,f_n) to be a
regular sequence on W.

Validated (all exact over Q / GF(p)):
  - K(0,...,0 ; k) has Betti numbers C(n,p) = H^*(abelian Lie algebra) — cross-checked
    against ce(abelian(n));
  - a unit in the sequence makes K acyclic (H = 0);
  - K(x ; k[x]/(x^m)) has H_0 = H_1 = k (x is a zero-divisor — not regular);
  - non-commuting operators are caught (d² ≠ 0).

Depends on cx (and ce for the cross-check test).  Run `python3 kosz.py`.
"""

from fractions import Fraction
from itertools import combinations
from typing import Dict, List, Tuple, Union

import cx as cxmod

Coeff = Union[str, Tuple[str, int]]


def _zero(coeff): return 0 if isinstance(coeff, tuple) else Fraction(0)


def _commute(mats, coeff) -> bool:
    """Check all pairs of operators commute (required for d² = 0)."""
    n = len(mats)
    if n == 0:
        return True
    d = len(mats[0])
    def mm(A, B):
        return [[sum(A[i][t] * B[t][j] for t in range(d)) for j in range(d)] for i in range(d)]
    p = coeff[1] if isinstance(coeff, tuple) else None
    for a in range(n):
        for b in range(a + 1, n):
            AB, BA = mm(mats[a], mats[b]), mm(mats[b], mats[a])
            for i in range(d):
                for j in range(d):
                    x = AB[i][j] - BA[i][j]
                    if (x % p != 0) if p else (x != 0):
                        return False
    return True


def koszul_complex(mats: List[List[list]], W_dim: int, coeff: Coeff = 'QQ',
                   check: bool = True) -> cxmod.Complex:
    """Koszul chain complex of commuting operators mats = [f_1,...,f_n] on k^{W_dim}."""
    n = len(mats)
    if check and not _commute(mats, coeff):
        raise ValueError("Koszul operators must commute (else d² ≠ 0)")
    # basis of K_p: (sorted p-subset S, W-basis index w)
    basis: Dict[int, List[Tuple[tuple, int]]] = {}
    index: Dict[int, Dict[Tuple[tuple, int], int]] = {}
    for p in range(n + 1):
        bl = [(S, w) for S in combinations(range(n), p) for w in range(W_dim)]
        basis[p] = bl
        index[p] = {sw: i for i, sw in enumerate(bl)}

    K = cxmod.Complex(coeff=coeff, direction=-1)
    for p in range(n + 1):
        K.set_module(p, len(basis[p]))

    pmod = coeff[1] if isinstance(coeff, tuple) else None
    for p in range(1, n + 1):
        rows, cols = len(basis[p - 1]), len(basis[p])
        M = [[_zero(coeff)] * cols for _ in range(rows)]
        for cidx, (S, w) in enumerate(basis[p]):
            for pos, j in enumerate(S):
                S2 = tuple(x for x in S if x != j)
                sign = -1 if (pos & 1) else 1
                col = mats[j]
                for r in range(W_dim):
                    coef = col[r][w]
                    if coef != 0:
                        ridx = index[p - 1][(S2, r)]
                        val = sign * coef
                        if pmod:
                            M[ridx][cidx] = (M[ridx][cidx] + val) % pmod
                        else:
                            M[ridx][cidx] += Fraction(val)
        if rows and cols:
            K.set_map(p, M)
    return K


def koszul_homology(mats, W_dim, coeff='QQ') -> List[int]:
    K = koszul_complex(mats, W_dim, coeff)
    n = len(mats)
    return [K.homology(p).dim for p in range(n + 1)]


def scalar_ops(scalars: List, coeff: Coeff = 'QQ') -> List[List[list]]:
    """1×1 operators (multiplication by scalars) on k = W."""
    if isinstance(coeff, tuple):
        return [[[s % coeff[1]]] for s in scalars]
    return [[[Fraction(s)]] for s in scalars]


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    from math import comb
    import ce as cemod
    import lie as liemod
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("kosz.py  -  TIER-2 Koszul complex / Koszul homology self-test")
    print("=" * 84)

    print("\n--- K(0,...,0 ; k): Betti C(n,p) = H^*(abelian Lie algebra) ---")
    for n in (1, 2, 3, 4):
        betti = koszul_homology(scalar_ops([0] * n), 1)
        expected = [comb(n, p) for p in range(n + 1)]
        T(f"K(0^{n}): Betti {expected} (binomial)", betti == expected)
    # cross-check against ce(abelian)
    for n in (2, 3):
        kb = koszul_homology(scalar_ops([0] * n), 1)
        ce_b = cemod.CEComplex(liemod.abelian(n)).poincare_polynomial()
        T(f"K(0^{n}) Betti matches ce(abelian({n}))", kb == ce_b)

    print("\n--- a unit in the sequence makes the Koszul complex acyclic ---")
    T("K(1, 0): acyclic (unit present)", koszul_homology(scalar_ops([1, 0]), 1) == [0, 0, 0])
    T("K(3): acyclic (single unit)", koszul_homology(scalar_ops([3]), 1) == [0, 0])
    T("K(2, 5, 0): acyclic (units present)", koszul_homology(scalar_ops([2, 5, 0]), 1) == [0, 0, 0, 0])

    print("\n--- d² = 0 for valid (commuting) Koszul complexes ---")
    T("K(0,0,0): is a complex (d²=0)", koszul_complex(scalar_ops([0, 0, 0]), 1).is_complex())

    print("\n--- K(x ; k[x]/(x^m)): x is a zero-divisor, so H_1 ≠ 0 ---")
    # multiplication by x on k[x]/(x^3): nilpotent shift
    Mx3 = [[[Fraction(0), Fraction(0), Fraction(0)],
            [Fraction(1), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(1), Fraction(0)]]]
    T("K(x ; k[x]/(x^3)): H = (1,1)  (H_0=k, H_1=ker(x)=<x^2>)",
      koszul_homology(Mx3, 3) == [1, 1])
    # multiplication by a UNIT (1 + x) on k[x]/(x^3) -> invertible -> acyclic
    Mu = [[[Fraction(1), Fraction(0), Fraction(0)],
           [Fraction(1), Fraction(1), Fraction(0)],
           [Fraction(0), Fraction(1), Fraction(1)]]]
    T("K(1+x ; k[x]/(x^3)): acyclic (1+x is a unit)", koszul_homology(Mu, 3) == [0, 0])

    print("\n--- two commuting operators on k[x]/(x^2) ---")
    # x and 0 on k[x]/(x^2):  K(x,0)
    Mx2 = [[Fraction(0), Fraction(0)], [Fraction(1), Fraction(0)]]
    M0 = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
    T("K(x, 0 ; k[x]/(x^2)): is a complex (commuting)",
      koszul_complex([Mx2, M0], 2).is_complex())

    print("\n--- teeth: non-commuting operators give d² ≠ 0 ---")
    A = [[Fraction(0), Fraction(1)], [Fraction(0), Fraction(0)]]
    B = [[Fraction(0), Fraction(0)], [Fraction(1), Fraction(0)]]   # AB ≠ BA
    try:
        koszul_complex([A, B], 2)
        T("non-commuting operators rejected", False)
    except ValueError:
        T("non-commuting operators rejected (d² ≠ 0 guard)", True)

    print("\n--- over GF(2): K(0,0) Betti (1,2,1) ---")
    T("K(0,0) over GF(2): Betti (1,2,1)",
      koszul_homology(scalar_ops([0, 0], ('GF', 2)), 1, ('GF', 2)) == [1, 2, 1])

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  KOSZ TIER-2 FUNCTOR CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
