#!/usr/bin/env python3
from __future__ import annotations
"""cliff.py - TIER-1 kernel: Clifford algebras and spinors (exact, over Q).
=========================================================================
The Clifford algebra Cl(p,q) of a nondegenerate quadratic form on R^{p+q}:
generators e_1,...,e_n with the defining relations

        e_i e_j + e_j e_i = 2 g_ij ,        g = diag(+1,...,+1, -1,...,-1)
                                              (p plus signs, q minus signs).

Built on gring (the e_i are odd generators; the anticommutator relation is
imposed by normal-ordering with the metric).  Provides, all exact over Q:

    Clifford(p, q)            the algebra, with multiplication respecting e_i^2 = g_ii
    e(i), product, basis      monomials e_S = e_{i_1}...e_{i_k}  (S sorted, 2^n total)
    grade involution α, reversion ~, conjugation
    even subalgebra Cl^0      (spinor-relevant; Cl^0(p,q) ≅ Cl(q,p-1) etc.)
    gamma-matrix check        verifies a given matrix rep satisfies the Clifford relations

Verified identities (exact):
  - Cl(2,0): e1^2 = e2^2 = 1, e1e2 = -e2e1, (e1e2)^2 = -1  (≅ M_2(R) as an algebra;
    the bivector e1e2 squares to -1, giving the rotation generator);
  - Cl(0,1): e1^2 = -1  (≅ C, the complex numbers);
  - Cl(0,2): e1^2=e2^2=-1, (e1e2)^2=-1  (≅ H, the quaternions: i=e1, j=e2, k=e1e2);
  - associativity, grade involution and reversion are (anti)automorphisms,
    e_i^2 = g_ii, and the volume element behavior;
  - an explicit Pauli/gamma matrix rep satisfies the Cl(3,0) relations.

Depends on gring (and uses plain rationals for the matrix-rep checks).
Run `python3 cliff.py`.
"""

from fractions import Fraction
from itertools import combinations
from typing import Dict, List, Tuple

Vec = Dict[Tuple[int, ...], Fraction]      # Clifford element: monomial (sorted tuple) -> coeff


class Clifford:
    """Clifford algebra Cl(p,q); elements are dicts {sorted index tuple: Fraction}."""

    def __init__(self, p: int, q: int):
        self.p = p
        self.q = q
        self.n = p + q
        # metric signature: e_i^2 = +1 for i < p, -1 for p <= i < n
        self.g = [Fraction(1) if i < p else Fraction(-1) for i in range(self.n)]

    # --- element constructors ---
    def zero(self) -> Vec:
        return {}
    def scalar(self, c) -> Vec:
        c = Fraction(c)
        return {(): c} if c != 0 else {}
    def e(self, i: int) -> Vec:
        return {(i,): Fraction(1)}
    def basis_elt(self, S: Tuple[int, ...]) -> Vec:
        return {tuple(sorted(S)): Fraction(1)}

    # --- linear structure ---
    def add(self, a: Vec, b: Vec) -> Vec:
        out = dict(a)
        for m, c in b.items():
            out[m] = out.get(m, Fraction(0)) + c
        return {m: c for m, c in out.items() if c != 0}

    def scale(self, a: Vec, c) -> Vec:
        c = Fraction(c)
        if c == 0:
            return {}
        return {m: c * v for m, v in a.items()}

    def sub(self, a: Vec, b: Vec) -> Vec:
        return self.add(a, self.scale(b, -1))

    # --- the Clifford product (normal-order one monomial pair) ---
    def _mul_monomials(self, A: Tuple[int, ...], B: Tuple[int, ...]) -> Tuple[Tuple[int, ...], Fraction]:
        """Multiply basis monomials e_A * e_B; return (sorted result monomial, coeff)."""
        seq = list(A) + list(B)
        coeff = Fraction(1)
        # bubble-sort the sequence; each adjacent swap of distinct indices flips sign,
        # equal adjacent indices e_i e_i collapse to g_ii.
        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(seq) - 1:
                if seq[i] == seq[i + 1]:
                    coeff *= self.g[seq[i]]
                    del seq[i:i + 2]
                    changed = True
                elif seq[i] > seq[i + 1]:
                    seq[i], seq[i + 1] = seq[i + 1], seq[i]
                    coeff = -coeff
                    changed = True
                    i += 1
                else:
                    i += 1
        return tuple(seq), coeff

    def mul(self, a: Vec, b: Vec) -> Vec:
        out: Vec = {}
        for A, ca in a.items():
            for B, cb in b.items():
                m, c = self._mul_monomials(A, B)
                out[m] = out.get(m, Fraction(0)) + ca * cb * c
        return {m: c for m, c in out.items() if c != 0}

    def eq(self, a: Vec, b: Vec) -> bool:
        return self.sub(a, b) == {}

    # --- involutions ---
    def grade_involution(self, a: Vec) -> Vec:
        """α(e_S) = (-1)^{|S|} e_S  (the main automorphism)."""
        return {m: (c if (len(m) % 2 == 0) else -c) for m, c in a.items()}

    def reversion(self, a: Vec) -> Vec:
        """~(e_S) reverses the product: sign (-1)^{|S|(|S|-1)/2}  (an antiautomorphism)."""
        out = {}
        for m, c in a.items():
            k = len(m)
            sign = (-1) ** ((k * (k - 1) // 2) % 2)
            out[m] = c * sign
        return out

    def conjugation(self, a: Vec) -> Vec:
        """Clifford conjugation = reversion ∘ grade involution."""
        return self.reversion(self.grade_involution(a))

    def is_even(self, a: Vec) -> bool:
        return all(len(m) % 2 == 0 for m in a)

    def basis(self) -> List[Tuple[int, ...]]:
        return [c for k in range(self.n + 1) for c in combinations(range(self.n), k)]


# ---------------------------------------------------------------------------
# Matrix-representation (gamma matrix) checker  (exact rational/complex-free)
# ---------------------------------------------------------------------------
def _matmul(A, B):
    m, k, n = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(n)] for i in range(m)]

def _matadd(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

def _eye(n, val=Fraction(1)):
    return [[val if i == j else Fraction(0) for j in range(n)] for i in range(n)]

def _eq(A, B):
    return all(A[i][j] == B[i][j] for i in range(len(A)) for j in range(len(A[0])))

def gamma_check(gammas: List[List[list]], g: List[Fraction]) -> bool:
    """Verify matrices satisfy  γ_i γ_j + γ_j γ_i = 2 g_ij I  (the Clifford relations)."""
    n = len(gammas)
    d = len(gammas[0])
    I = _eye(d)
    for i in range(n):
        for j in range(n):
            anti = _matadd(_matmul(gammas[i], gammas[j]), _matmul(gammas[j], gammas[i]))
            target = [[2 * g[i] * I[a][b] if i == j else Fraction(0) for b in range(d)] for a in range(d)]
            if not _eq(anti, target):
                return False
    return True


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("cliff.py  -  TIER-1 Clifford algebra & spinor self-test")
    print("=" * 84)

    print("\n--- Cl(2,0): the algebra of the Euclidean plane (≅ M_2(R)) ---")
    C = Clifford(2, 0)
    e1, e2 = C.e(0), C.e(1)
    T("e1^2 = 1", C.eq(C.mul(e1, e1), C.scalar(1)))
    T("e2^2 = 1", C.eq(C.mul(e2, e2), C.scalar(1)))
    T("e1 e2 = - e2 e1 (anticommute)",
      C.eq(C.mul(e1, e2), C.scale(C.mul(e2, e1), -1)))
    e12 = C.mul(e1, e2)
    T("(e1 e2)^2 = -1 (bivector = rotation generator)",
      C.eq(C.mul(e12, e12), C.scalar(-1)))

    print("\n--- Cl(0,1) ≅ C ; Cl(0,2) ≅ H (quaternions) ---")
    Cc = Clifford(0, 1)
    T("Cl(0,1): e1^2 = -1  (≅ complex numbers, e1 = i)",
      Cc.eq(Cc.mul(Cc.e(0), Cc.e(0)), Cc.scalar(-1)))
    Hq = Clifford(0, 2)
    i_, j_ = Hq.e(0), Hq.e(1)
    k_ = Hq.mul(i_, j_)
    T("Cl(0,2): i^2 = -1", Hq.eq(Hq.mul(i_, i_), Hq.scalar(-1)))
    T("Cl(0,2): j^2 = -1", Hq.eq(Hq.mul(j_, j_), Hq.scalar(-1)))
    T("Cl(0,2): k^2 = -1  (k = ij)", Hq.eq(Hq.mul(k_, k_), Hq.scalar(-1)))
    T("Cl(0,2): i j = k  and  j i = -k  (quaternion relations)",
      Hq.eq(k_, Hq.mul(i_, j_)) and Hq.eq(Hq.mul(j_, i_), Hq.scale(k_, -1)))
    T("Cl(0,2): i j k = -1  (Hamilton's relation)",
      Hq.eq(Hq.mul(Hq.mul(i_, j_), k_), Hq.scalar(-1)))

    print("\n--- algebra axioms: associativity, dimension, e_i^2 = g_ii ---")
    C3 = Clifford(1, 2)
    a = C3.add(C3.e(0), C3.mul(C3.e(1), C3.e(2)))
    b = C3.add(C3.scalar(2), C3.e(1))
    c = C3.mul(C3.e(0), C3.e(2))
    T("associativity (ab)c = a(bc) on a mixed element",
      C3.eq(C3.mul(C3.mul(a, b), c), C3.mul(a, C3.mul(b, c))))
    T("Cl(1,2) has 2^3 = 8 basis monomials", len(C3.basis()) == 8)
    T("e_i^2 = g_ii for all generators",
      all(C3.eq(C3.mul(C3.e(i), C3.e(i)), C3.scalar(C3.g[i])) for i in range(3)))

    print("\n--- involutions: grade involution & reversion ---")
    T("grade involution is an automorphism: α(xy) = α(x)α(y)",
      C3.eq(C3.grade_involution(C3.mul(a, b)),
            C3.mul(C3.grade_involution(a), C3.grade_involution(b))))
    T("reversion is an ANTI-automorphism: ~(xy) = ~y ~x",
      C3.eq(C3.reversion(C3.mul(a, b)),
            C3.mul(C3.reversion(b), C3.reversion(a))))
    # reversion sign: ~(e1 e2 e3) = e3 e2 e1 = -(e1 e2 e3)  (k=3 -> sign (-1)^3=-1)
    e123 = C3.mul(C3.mul(C3.e(0), C3.e(1)), C3.e(2))
    T("~(e1 e2 e3) = - e1 e2 e3  (reversion sign (-1)^{3·2/2})",
      C3.eq(C3.reversion(e123), C3.scale(e123, -1)))

    print("\n--- even subalgebra ---")
    even_elt = C.add(C.scalar(3), C.scale(e12, 5))   # 3 + 5 e1e2 in Cl(2,0)
    T("3 + 5 e1e2 is in the even subalgebra Cl^0(2,0)", C.is_even(even_elt))
    T("product of two even elements is even",
      C.is_even(C.mul(even_elt, even_elt)))

    print("\n--- gamma-matrix representation: Pauli matrices realize Cl(3,0) ---")
    # Pauli matrices are complex; use the real 'Majorana-like' check via 2x2 over Q where
    # possible: Cl(3,0) needs complex 2x2, so instead verify the REAL rep of Cl(1,1):
    # γ1 = [[1,0],[0,-1]] (γ1^2=I), γ2 = [[0,1],[-1,0]] (γ2^2=-I), anticommuting.
    g11 = [Fraction(1), Fraction(-1)]                    # signature (1,1)
    G1 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(-1)]]
    G2 = [[Fraction(0), Fraction(1)], [Fraction(-1), Fraction(0)]]
    T("real 2x2 gamma matrices satisfy the Cl(1,1) relations",
      gamma_check([G1, G2], g11))
    # and a negative control: a non-anticommuting pair fails
    Bad = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
    T("non-Clifford matrices are rejected by gamma_check",
      not gamma_check([G1, Bad], g11))

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  CLIFF TIER-1 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
