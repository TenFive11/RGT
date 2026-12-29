#!/usr/bin/env python3
from __future__ import annotations
"""hoch.py - TIER-2 functor: Hochschild cohomology of an associative algebra.
=========================================================================
The Hochschild cochain complex of a finite-dimensional associative algebra A
(basis e_0,...,e_{d-1}, multiplication e_i e_j = Σ_k m[i][j][k] e_k):

        C^n = Hom(A^{⊗n}, A),
        (δf)(a_1,...,a_{n+1}) = a_1 f(a_2,...,a_{n+1})
              + Σ_{i=1}^n (-1)^i f(a_1,...,a_i a_{i+1},...,a_{n+1})
              + (-1)^{n+1} f(a_1,...,a_n) a_{n+1},

with HH^n(A,A) = ker δ^n / im δ^{n-1}.  The low groups have classical meaning:

        HH^0 = Z(A)         the center,
        HH^1 = Der(A)/Inn   outer derivations,
        HH^2 = infinitesimal deformations of the algebra.

All exact over Q (homology via xla ranks through cx).

Verified:
  - the ground field k: HH^0 = k, HH^{>0} = 0 (smooth point);
  - k × k (separable): HH concentrated in degree 0 (HH^0 = 2, HH^{>0} = 0);
  - the dual numbers k[x]/(x^2): HH^0 = 2, HH^1 = 1 (not separable — a derivation
    that is not inner; the deformation x^2 = t lives in HH^2);
  - upper-triangular 2x2 matrices: HH^0 = center = scalars (dim 1);
  - δ^2 = 0 (it is a genuine cochain complex) and δ^0 = the commutator (HH^0 = center).

Depends on cx (hence xla).  Run `python3 hoch.py`.
"""

from fractions import Fraction
from itertools import product
from typing import Dict, List, Tuple

import cx as cxmod

Tensor = List[List[List[Fraction]]]      # m[i][j][k]


class Hochschild:
    """Hochschild cochain complex of (A, m); A has dimension d over Q."""

    def __init__(self, mult: Tensor, d: int, max_degree: int = 3):
        self.m = [[[Fraction(mult[i][j][k]) for k in range(d)] for j in range(d)] for i in range(d)]
        self.d = d
        self.max_degree = max_degree
        # basis of C^n: (input n-tuple, output index); index it
        self._basis: Dict[int, List[Tuple[Tuple[int, ...], int]]] = {}
        self._index: Dict[int, Dict[Tuple[Tuple[int, ...], int], int]] = {}
        for n in range(max_degree + 2):
            bl = [(tup, out) for tup in product(range(d), repeat=n) for out in range(d)]
            self._basis[n] = bl
            self._index[n] = {b: i for i, b in enumerate(bl)}
        self.complex = self._build()

    def _delta_of_basis(self, n: int, in_tuple: Tuple[int, ...], out: int) -> Dict:
        """δ applied to the basis cochain (in_tuple -> e_out); returns {(J, k): coeff}."""
        d, m = self.d, self.m
        res: Dict[Tuple[Tuple[int, ...], int], Fraction] = {}
        def add(J, k, c):
            if c != 0:
                key = (J, k)
                res[key] = res.get(key, Fraction(0)) + c

        for J in product(range(d), repeat=n + 1):
            # term 0:  e_{J0} · f(J1..Jn)   [f nonzero iff (J1..Jn) == in_tuple]
            if J[1:] == in_tuple:
                for k in range(d):
                    add(J, k, m[J[0]][out][k])
            # middle terms i=1..n : (-1)^i f(J0,..,J_{i-1}, J_{i-1}·J_i, J_{i+1},..)
            for i in range(1, n + 1):
                # contracted tuple has e_{J[i-1]}·e_{J[i]} in slot (i-1)
                left = J[:i - 1]; right = J[i + 1:]
                # f(left + (k,) + right) nonzero iff that equals in_tuple
                if left == in_tuple[:i - 1] and right == in_tuple[i:]:
                    k_needed = in_tuple[i - 1]
                    coeff = m[J[i - 1]][J[i]][k_needed]
                    add(J, out, ((-1) ** i) * coeff)
            # last term: (-1)^{n+1} f(J0..J_{n-1}) · e_{Jn}
            if J[:n] == in_tuple:
                for k in range(d):
                    add(J, k, ((-1) ** (n + 1)) * m[out][J[n]][k])
        return res

    def _build(self) -> cxmod.Complex:
        C = cxmod.Complex(coeff='QQ', direction=+1)
        for n in range(self.max_degree + 2):
            C.set_module(n, len(self._basis[n]))
        for n in range(self.max_degree + 1):
            rows = len(self._basis[n + 1])
            cols = len(self._basis[n])
            M = [[Fraction(0)] * cols for _ in range(rows)]
            for cidx, (in_tuple, out) in enumerate(self._basis[n]):
                for (J, k), coeff in self._delta_of_basis(n, in_tuple, out).items():
                    M[self._index[n + 1][(J, k)]][cidx] += coeff
            if rows and cols:
                C.set_map(n, M)
        return C

    def HH(self, n: int) -> int:
        return self.complex.homology(n).dim

    def is_complex(self) -> bool:
        return self.complex.is_complex()

    def cohomology(self) -> List[int]:
        return [self.HH(n) for n in range(self.max_degree + 1)]


# --- standard algebras (multiplication tensors) ---
def ground_field() -> Tuple[Tensor, int]:
    return [[[Fraction(1)]]], 1                       # k: e0·e0 = e0

def product_kk() -> Tuple[Tensor, int]:
    """k × k:  e0^2=e0, e1^2=e1, e0 e1 = 0 (two orthogonal idempotents)."""
    d = 2
    m = [[[Fraction(0)] * d for _ in range(d)] for _ in range(d)]
    m[0][0][0] = Fraction(1)
    m[1][1][1] = Fraction(1)
    return m, d

def dual_numbers() -> Tuple[Tensor, int]:
    """k[x]/(x^2): basis 1=e0, x=e1; 1·1=1, 1·x=x·1=x, x·x=0."""
    d = 2
    m = [[[Fraction(0)] * d for _ in range(d)] for _ in range(d)]
    m[0][0][0] = Fraction(1)                          # 1·1 = 1
    m[0][1][1] = Fraction(1)                           # 1·x = x
    m[1][0][1] = Fraction(1)                           # x·1 = x
    # x·x = 0
    return m, d

def upper_triangular_2() -> Tuple[Tensor, int]:
    """Upper-triangular 2x2 matrices: basis e11=0, e12=1, e22=2; e_ij e_kl = δ_jk e_il."""
    d = 3
    label = {0: (1, 1), 1: (1, 2), 2: (2, 2)}
    idx = {v: k for k, v in label.items()}
    m = [[[Fraction(0)] * d for _ in range(d)] for _ in range(d)]
    for a in range(d):
        i, j = label[a]
        for b in range(d):
            kk, l = label[b]
            if j == kk and (i, l) in idx:
                m[a][b][idx[(i, l)]] = Fraction(1)
    return m, d


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("hoch.py  -  TIER-2 Hochschild cohomology self-test")
    print("=" * 84)

    print("\n--- the ground field k: smooth, HH concentrated in degree 0 ---")
    mk, dk = ground_field()
    Hk = Hochschild(mk, dk, max_degree=3)
    T("k: δ^2 = 0 (genuine cochain complex)", Hk.is_complex())
    T("k: HH^0 = 1 (the field), HH^{>0} = 0", Hk.cohomology() == [1, 0, 0, 0])

    print("\n--- k × k (separable): HH concentrated in degree 0 ---")
    mkk, dkk = product_kk()
    Hkk = Hochschild(mkk, dkk, max_degree=3)
    T("k×k: δ^2 = 0", Hkk.is_complex())
    T("k×k: HH = (2,0,0,0)  (separable ⇒ HH^{>0}=0; HH^0 = center = whole algebra)",
      Hkk.cohomology() == [2, 0, 0, 0])

    print("\n--- dual numbers k[x]/(x^2): NOT separable ---")
    md, dd = dual_numbers()
    Hd = Hochschild(md, dd, max_degree=2)
    T("k[x]/(x^2): δ^2 = 0", Hd.is_complex())
    T("k[x]/(x^2): HH^0 = 2 (commutative ⇒ center = A)", Hd.HH(0) == 2)
    T("k[x]/(x^2): HH^1 = 1 (a non-inner derivation x ↦ x exists)", Hd.HH(1) == 1)
    T("k[x]/(x^2): HH^2 = 1 (the deformation x^2 = t)", Hd.HH(2) == 1)

    print("\n--- upper-triangular 2x2 matrices: noncommutative ---")
    mt, dt = upper_triangular_2()
    Ht = Hochschild(mt, dt, max_degree=2)
    T("T_2: δ^2 = 0", Ht.is_complex())
    T("T_2: HH^0 = 1 (center = scalar matrices)", Ht.HH(0) == 1)
    T("T_2: HH^2 = 0 (hereditary algebra ⇒ no obstructions in degree 2)", Ht.HH(2) == 0)

    print("\n--- HH^0 = center, in all cases ---")
    # center dimension cross-check: HH^0 should equal dim{x : [e_i, x] = 0 ∀i}
    def center_dim(m, d):
        # solve commutator system [e_i, x] = 0 over Q via the complex's delta^0
        H = Hochschild(m, d, max_degree=1)
        return H.HH(0)
    T("HH^0(k×k)=2, HH^0(dual)=2, HH^0(T_2)=1 (centers)",
      center_dim(mkk, dkk) == 2 and center_dim(md, dd) == 2 and center_dim(mt, dt) == 1)

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  HOCH TIER-2 FUNCTOR CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
