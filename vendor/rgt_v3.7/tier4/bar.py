#!/usr/bin/env python3
from __future__ import annotations
"""bar.py - TIER-4 functor: the reduced bar construction (exact, over Q).
=========================================================================
For an augmented algebra A = k (+) Abar (Abar = the augmentation ideal,
which is closed under multiplication), the REDUCED BAR COMPLEX

    Bbar_n = Abar^{(x) n},      d(a1|...|an) = sum_{i=1}^{n-1} (-1)^{i-1}
                                               a1|...|(a_i a_{i+1})|...|an

computes  H_n(Bbar(A)) = Tor_n^A(k, k)  -- the gateway invariant of the
bar-cobar adjunction, Koszul duality, and A-infinity theory.

Computed here, exactly, with the homology engine of cx:
  * A = k[x]/(x^2)  (dual numbers): x.x = 0 kills every differential, so
        Tor_n = k for ALL n  --  matching the periodic minimal resolution
        ... -x-> A -x-> A -> k  (the Koszul-dual exterior/divided-power story);
  * A = k[x]/(x^3): the differentials are nonzero (x.x = x^2) yet
        Tor_n = k for all n, matching the period-2 minimal resolution
        ... -x^2-> A -x-> A -> k.  The resolution's EXACTNESS is verified
        independently in cx (a genuine two-route oracle);
  * A = k x k (separable): Tor_0 = k and Tor_{>0} = 0 -- separability kills
        higher Tor; the bar complex sees it through ebar.ebar = ebar.

Hygiene: each multiplication table is verified ASSOCIATIVE before use, the
dual-numbers table is cross-checked against hoch's certified tensor, and
every bar complex is verified d^2 = 0 by cx.is_complex().

Depends on cx, hoch.  Run `python3 bar.py`.
"""

from fractions import Fraction
from itertools import product
from typing import Dict, List, Tuple

import cx as cxmod
from hoch import dual_numbers as hoch_dual

F = Fraction


# ---------------------------------------------------------------------------
# augmentation-ideal multiplication tables  t[i][j][k]: e_i e_j = sum_k t.. e_k
# ---------------------------------------------------------------------------
def ideal_dual_numbers():
    """Abar = <x>, x.x = 0."""
    return [[[F(0)]]], 1

def ideal_kx3():
    """A = k[x]/(x^3): Abar = <x, x^2>;  x.x = x^2, all other products 0."""
    t = [[[F(0)] * 2 for _ in range(2)] for _ in range(2)]
    t[0][0][1] = F(1)
    return t, 2

def ideal_kxk():
    """A = k x k, augmentation = first projection: Abar = <(0,1)>, ebar.ebar = ebar."""
    return [[[F(1)]]], 1


def is_associative(t, m) -> bool:
    """(e_i e_j) e_k == e_i (e_j e_k) on the ideal, exactly."""
    for i in range(m):
        for j in range(m):
            for k in range(m):
                lhs = [F(0)] * m
                for p in range(m):
                    if t[i][j][p]:
                        for q in range(m):
                            lhs[q] += t[i][j][p] * t[p][k][q]
                rhs = [F(0)] * m
                for p in range(m):
                    if t[j][k][p]:
                        for q in range(m):
                            rhs[q] += t[i][p][q] * t[j][k][p]
                if lhs != rhs:
                    return False
    return True


# ---------------------------------------------------------------------------
# the reduced bar complex
# ---------------------------------------------------------------------------
def bar_complex(t, m: int, N: int) -> cxmod.Complex:
    """Chain complex Bbar_0..Bbar_N with the alternating-sum bar differential."""
    C = cxmod.Complex(coeff='QQ', direction=-1)
    basis = {n: list(product(range(m), repeat=n)) for n in range(N + 1)}
    index = {n: {b: i for i, b in enumerate(basis[n])} for n in range(N + 1)}
    for n in range(N + 1):
        C.set_module(n, len(basis[n]))           # Bbar_0 = k (the empty tensor)
    for n in range(2, N + 1):
        rows, cols = len(basis[n - 1]), len(basis[n])
        M = [[F(0)] * cols for _ in range(rows)]
        for cidx, T in enumerate(basis[n]):
            for i in range(n - 1):
                prod_vec = t[T[i]][T[i + 1]]
                for k in range(m):
                    c = prod_vec[k]
                    if c:
                        ridx = index[n - 1][T[:i] + (k,) + T[i + 2:]]
                        M[ridx][cidx] += ((-1) ** i) * c
        C.set_map(n, M)
    # d_1 : Bbar_1 -> Bbar_0 is zero (no adjacent pair): absent map = zero map.
    return C


def tor_dims(t, m: int, N: int) -> List[int]:
    """Tor dims for n = 0..N.  GUARD LEVEL: the complex is built to N+1 so the
    top reported degree has its incoming differential -- the same finite-window
    discipline as the BV stability guards (never trust the truncation edge)."""
    C = bar_complex(t, m, N + 1)
    assert C.is_complex(), "bar differential must square to zero"
    return [C.homology(n).dim for n in range(N + 1)]


# ---------------------------------------------------------------------------
# independent oracle: the period-2 minimal resolution of k over k[x]/(x^3)
# ---------------------------------------------------------------------------
def kx3_minimal_resolution_exact(N: int) -> bool:
    """... -x^2-> A -x-> A -x^2-> A -x-> A   (A = k[x]/(x^3), dim 3 over k).
    Verify H_n = 0 for 1 <= n <= N-1 as k-complexes: the resolution is exact."""
    mul_x = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]       # 1->x, x->x^2, x^2->0
    mul_x2 = [[0, 0, 0], [0, 0, 0], [1, 0, 0]]      # 1->x^2, x->0, x^2->0
    C = cxmod.Complex(coeff='QQ', direction=-1)
    for n in range(N + 1):
        C.set_module(n, 3)
    for n in range(1, N + 1):
        C.set_map(n, mul_x if n % 2 == 1 else mul_x2)
    if not C.is_complex():
        return False
    return all(C.homology(n).dim == 0 for n in range(1, N))


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("bar.py  -  TIER-4 reduced bar construction self-test")
    print("=" * 84)

    print("\n--- hygiene: multiplication tables ---")
    td, md = ideal_dual_numbers()
    t3, m3 = ideal_kx3()
    tk, mk = ideal_kxk()
    T("all three ideal tables are associative (computed)",
      is_associative(td, md) and is_associative(t3, m3) and is_associative(tk, mk))
    hm, hd = hoch_dual()
    T("dual-numbers table matches hoch's certified tensor (x.x = 0 sector)",
      hd == 2 and F(hm[1][1][1]) == F(0) and F(hm[1][1][0]) == F(0) and td[0][0][0] == F(0))

    print("\n--- A = k[x]/(x^2): Tor_n = k for ALL n (Koszul-dual divided powers) ---")
    dims = tor_dims(td, md, 4)
    print(f"      dim Tor_n, n=0..4: {dims}")
    T("d^2 = 0 and Tor_n(k,k) = 1 for n = 0..4", dims == [1, 1, 1, 1, 1])

    print("\n--- A = k[x]/(x^3): nonzero differentials, yet Tor_n = k for all n ---")
    dims3 = tor_dims(t3, m3, 4)
    print(f"      dim Tor_n, n=0..4: {dims3}   (Bbar_n has dimension 2^n)")
    T("Tor_n(k,k) = 1 for n = 0..4 (the period-2 pattern)", dims3 == [1, 1, 1, 1, 1])
    C3 = bar_complex(t3, m3, 4)
    T("the n=2 differential is genuinely nonzero (x|x -> x^2)",
      any(any(v != 0 for v in row) for row in C3.maps.get(2, [])))
    T("ORACLE: the period-2 minimal resolution ...-x^2->A-x->A is EXACT (cx-verified)",
      kx3_minimal_resolution_exact(6))
    print("      two independent routes agree: bar homology == minimal-resolution Tor.")

    print("\n--- A = k x k (separable): higher Tor vanishes ---")
    dimk = tor_dims(tk, mk, 3)
    print(f"      dim Tor_n, n=0..3: {dimk}")
    T("Tor_0 = 1 and Tor_n = 0 for n = 1..3 (separability)", dimk == [1, 0, 0, 0])

    print("\n--- teeth: the differential matters ---")
    t_wrong = [[[F(0)] * 2 for _ in range(2)] for _ in range(2)]   # kill x.x = x^2
    dims_wrong = tor_dims(t_wrong, 2, 3)
    T("zeroing the k[x]/(x^3) product changes Tor (2^n pattern, not 1,1,1,1)",
      dims_wrong != dims3[:4] and dims_wrong == [1, 2, 4, 8])

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  BAR TIER-4 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
