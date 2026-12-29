#!/usr/bin/env python3
from __future__ import annotations
"""lie.py - TIER-1 kernel: finite-dimensional Lie algebras (exact, over Q).
==============================================================================
The structure-constant kernel that `ce` (Chevalley-Eilenberg cohomology) sits on,
and the natural home for the gauge-algebra data the BV kernel also needs.  A Lie
algebra is its structure-constant tensor f[a][b][c] = (coefficient of T_c in
[T_a,T_b]), stored exactly over Q (fractions.Fraction).

Provides, all exact and verified:
  - antisymmetry and the Jacobi identity (the defining axioms),
  - the adjoint representation  ad(T_e)^c_b = f^c_{eb},
  - the Killing form  K_ab = tr(ad T_a . ad T_b),
  - unimodularity  tr(ad T_e) = sum_a f^a_{ea} = 0   (the BV-anomaly mechanism),
  - semisimplicity via Cartan's criterion (Killing form nondegenerate),
  - construction from explicit matrices (decompose commutators via xla.solve_QQ),
  - standard constructors: abelian(n), su(2)=so(3), sl(2,R), and A2 = sl(3,R).

Depends only on xla.  Run `python3 lie.py` for the self-test.
"""

from fractions import Fraction
from typing import List, Sequence, Tuple

import xla

Struct = List[List[List[Fraction]]]            # f[a][b][c]


class LieAlgebra:
    def __init__(self, dim: int, f: Struct, name: str = "g"):
        self.dim = dim
        self.f = f
        self.name = name

    def struct(self, a: int, b: int, c: int) -> Fraction:
        return self.f[a][b][c]

    # --- axioms ---
    def is_antisymmetric(self) -> bool:
        n = self.dim
        return all(self.f[a][b][c] == -self.f[b][a][c]
                   for a in range(n) for b in range(n) for c in range(n))

    def satisfies_jacobi(self) -> bool:
        n = self.dim
        f = self.f
        def J(a, b, c, e):
            return sum(f[a][b][d] * f[d][c][e] + f[b][c][d] * f[d][a][e]
                       + f[c][a][d] * f[d][b][e] for d in range(n))
        return all(J(a, b, c, e) == 0
                   for a in range(n) for b in range(n) for c in range(n) for e in range(n))

    def is_lie_algebra(self) -> bool:
        return self.is_antisymmetric() and self.satisfies_jacobi()

    # --- representations & forms ---
    def adjoint(self, e: int) -> List[List[Fraction]]:
        """Matrix of ad(T_e):  ad(T_e)^c_b = f^c_{eb}  (row c, column b)."""
        n = self.dim
        return [[self.f[e][b][c] for b in range(n)] for c in range(n)]

    def killing_form(self) -> List[List[Fraction]]:
        """K_ab = tr(ad T_a . ad T_b) = sum_{c,d} f^c_{ad} f^d_{bc}."""
        n = self.dim
        f = self.f
        return [[sum(f[a][d][c] * f[b][c][d] for c in range(n) for d in range(n))
                 for b in range(n)] for a in range(n)]

    def is_unimodular(self) -> bool:
        n = self.dim
        return all(sum(self.f[e][a][a] for a in range(n)) == 0 for e in range(n))

    def is_semisimple(self) -> bool:
        """Cartan's criterion: the Killing form is nondegenerate."""
        return xla.rank_QQ(self.killing_form()) == self.dim

    # --- constructors ---
    @classmethod
    def from_structure_constants(cls, dim: int,
                                 entries: Sequence[Tuple[int, int, int, int]],
                                 name: str = "g") -> "LieAlgebra":
        """Build from brackets: each (a,b,c,v) means [T_a,T_b] gets +v on T_c;
        the opposite bracket is filled by antisymmetry."""
        f = [[[Fraction(0)] * dim for _ in range(dim)] for _ in range(dim)]
        for a, b, c, v in entries:
            f[a][b][c] += Fraction(v)
            f[b][a][c] -= Fraction(v)
        return cls(dim, f, name)

    @classmethod
    def from_matrices(cls, mats: Sequence[List[List[int]]], name: str = "g") -> "LieAlgebra":
        """Build from a basis of square matrices, decomposing each commutator
        [M_a,M_b] in that basis via an exact rational solve."""
        n = len(mats)
        k = len(mats[0])

        def mm(P, Q):
            return [[sum(P[i][t] * Q[t][j] for t in range(k)) for j in range(k)] for i in range(k)]

        def comm(P, Q):
            PQ, QP = mm(P, Q), mm(Q, P)
            return [[PQ[i][j] - QP[i][j] for j in range(k)] for i in range(k)]

        def flat(M):
            return [M[i][j] for i in range(k) for j in range(k)]

        cols = [flat(M) for M in mats]                       # n columns, each length k*k
        Amat = [[Fraction(cols[c][r]) for c in range(n)] for r in range(k * k)]
        if xla.rank_QQ(Amat) != n:
            raise ValueError("basis matrices are linearly dependent")
        f = [[[Fraction(0)] * n for _ in range(n)] for _ in range(n)]
        for a in range(n):
            for b in range(n):
                lam = xla.solve_QQ(Amat, flat(comm(mats[a], mats[b])))
                if lam is None:
                    raise ValueError("a commutator left the span: not a Lie subalgebra")
                for c in range(n):
                    f[a][b][c] = lam[c]
        return cls(n, f, name)


# --- standard algebras ----------------------------------------------------
def abelian(n: int) -> LieAlgebra:
    return LieAlgebra(n, [[[Fraction(0)] * n for _ in range(n)] for _ in range(n)], f"abelian({n})")

def su2() -> LieAlgebra:
    def eps(a, b, c):
        if (a, b, c) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
            return 1
        if (a, b, c) in [(2, 1, 0), (1, 0, 2), (0, 2, 1)]:
            return -1
        return 0
    f = [[[Fraction(eps(a, b, c)) for c in range(3)] for b in range(3)] for a in range(3)]
    return LieAlgebra(3, f, "su(2)")

so3 = su2

def sl2R() -> LieAlgebra:
    # basis e=0, f=1, h=2 :  [e,f]=h, [h,e]=2e, [h,f]=-2f
    return LieAlgebra.from_structure_constants(
        3, [(0, 1, 2, 1), (2, 0, 0, 2), (2, 1, 1, -2)], "sl(2,R)")

def _A2_matrices() -> List[List[List[int]]]:
    def E(i, j):
        return [[1 if r == i and c == j else 0 for c in range(3)] for r in range(3)]
    def sub(A, B):
        return [[A[r][c] - B[r][c] for c in range(3)] for r in range(3)]
    return [sub(E(0, 0), E(1, 1)), sub(E(1, 1), E(2, 2)),       # h1, h2
            E(0, 1), E(1, 2), E(0, 2), E(1, 0), E(2, 1), E(2, 0)]  # e1,e2,e12,f1,f2,f12

def A2_sl3R() -> LieAlgebra:
    return LieAlgebra.from_matrices(_A2_matrices(), "A2 = sl(3,R)")


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 80)
    print("lie.py  -  TIER-1 Lie algebra kernel self-test")
    print("=" * 80)

    g = su2()
    print("\n--- su(2) = so(3) ---")
    T("antisymmetric", g.is_antisymmetric())
    T("Jacobi identity", g.satisfies_jacobi())
    T("unimodular (tr ad = 0)", g.is_unimodular())
    T("semisimple (Killing nondegenerate)", g.is_semisimple())
    T("Killing form = -2 I", g.killing_form() ==
      [[Fraction(-2 if i == j else 0) for j in range(3)] for i in range(3)])
    T("adjoint(0) = [[f^c_{0b}]]", g.adjoint(0) ==
      [[g.f[0][b][c] for b in range(3)] for c in range(3)])

    print("\n--- abelian(3) ---")
    ab = abelian(3)
    T("Jacobi (trivially)", ab.satisfies_jacobi())
    T("unimodular", ab.is_unimodular())
    T("NOT semisimple (Killing = 0)", not ab.is_semisimple())

    print("\n--- sl(2,R) ---")
    s = sl2R()
    T("is a Lie algebra (antisym + Jacobi)", s.is_lie_algebra())
    T("semisimple", s.is_semisimple())
    T("unimodular", s.is_unimodular())

    print("\n--- from_matrices ---")
    # sl(2,R) from 2x2 matrices: e, f, h
    e = [[0, 1], [0, 0]]; ff = [[0, 0], [1, 0]]; h = [[1, 0], [0, -1]]
    sm = LieAlgebra.from_matrices([e, ff, h], "sl2_from_mats")
    T("sl(2,R) from matrices is a Lie algebra", sm.is_lie_algebra())
    T("sl(2,R) from matrices: [e,f]=h  (f[0][1] = h = e_2)",
      sm.f[0][1] == [Fraction(0), Fraction(0), Fraction(1)])
    T("sl(2,R) from matrices: [h,e]=2e  (f[2][0] = 2 e_0)",
      sm.f[2][0] == [Fraction(2), Fraction(0), Fraction(0)])
    A2 = A2_sl3R()
    T("A2 = sl(3,R): dim 8", A2.dim == 8)
    T("A2 = sl(3,R): is a Lie algebra (Jacobi)", A2.is_lie_algebra())
    T("A2 = sl(3,R): unimodular (nontrivial adjoint-trace cancellation)", A2.is_unimodular())
    T("A2 = sl(3,R): semisimple", A2.is_semisimple())

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 80)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  LIE TIER-1 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 80)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
