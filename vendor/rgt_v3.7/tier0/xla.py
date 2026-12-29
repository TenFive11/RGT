#!/usr/bin/env python3
from __future__ import annotations
"""xla.py - TIER-0 substrate kernel: exact linear algebra (the homology workhorse).
=====================================================================================
Deterministic, exact-arithmetic linear algebra over the integers Z, the rationals
Q, and the prime fields GF(p).  This is the computational floor on which every
homological functor in the suite (BV, Chevalley-Eilenberg, spectral sequences,
homotopy transfer) ultimately rests: (co)homology with torsion reduces to the
Smith normal form of integer boundary maps.

Pure Python standard library.  Integers are exact (Python bignums); rationals are
exact (fractions.Fraction); GF(p) arithmetic is exact modular.  No floating point,
no RNG.  Matrices are plain lists of lists; rows are the outer list.

Public API
----------
  Integers (Z):
    smith_normal_form(A)        -> (D, U, V)   with U,V unimodular, U@A@V == D,
                                                D diagonal, d_1|d_2|...|d_r, d_i>=0
    hermite_normal_form(A)      -> (H, U)       with U unimodular, U@A == H (row HNF)
    invariant_factors(A)        -> [d_1,...,d_r]   (nonzero Smith diagonal)
    rank_ZZ(A)                  -> int
    kernel_ZZ(A)                -> list[vector]  integer basis of {x : A x = 0}
    det_ZZ(A)                   -> int           exact (Bareiss), square A
  Rationals (Q):
    rref_QQ(A)                  -> (R, pivots)
    rank_QQ(A)                  -> int
    nullspace_QQ(A)             -> list[vector]  rational basis of ker A
    solve_QQ(A, b)              -> vector | None  one solution of A x = b
  Prime field GF(p):
    rank_modp(A, p)             -> int
    nullspace_modp(A, p)        -> list[vector]
  Homology (the payoff):
    homology(dim_n, D_in, D_out) -> (betti, torsion)
        H_n = ker(D_in)/im(D_out) of a chain complex  C_{n+1} --D_out--> C_n --D_in--> C_{n-1}
        dim_n  = rank of the free group C_n
        D_in   = matrix C_n -> C_{n-1}   (dim_n columns) or None for the zero map
        D_out  = matrix C_{n+1} -> C_n   (dim_n rows)    or None for the zero map
        returns Betti number (free rank) and torsion coefficients [t_i] (each > 1)

Run:  python3 xla.py    ->  exhaustive self-test, exit 0 iff all pass.
"""

from fractions import Fraction
from typing import List, Optional, Tuple

Matrix = List[List[int]]
Vector = List[int]


# =============================================================================
#  helpers
# =============================================================================
def _dims(A) -> Tuple[int, int]:
    m = len(A)
    n = len(A[0]) if m else 0
    return m, n

def _identity(n: int) -> Matrix:
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]

def matmul(A, B):
    """Exact matrix product (works for int or Fraction entries)."""
    ma, na = _dims(A)
    mb, nb = _dims(B)
    assert na == mb, f"shape mismatch {na} vs {mb}"
    out = [[0] * nb for _ in range(ma)]
    for i in range(ma):
        Ai = A[i]
        for k in range(na):
            a = Ai[k]
            if a == 0:
                continue
            Bk = B[k]
            Oi = out[i]
            for j in range(nb):
                Oi[j] += a * Bk[j]
    return out


# =============================================================================
#  Smith normal form over Z  (U A V = D, U,V unimodular)
# =============================================================================
def smith_normal_form(A: Matrix) -> Tuple[Matrix, Matrix, Matrix]:
    m, n = _dims(A)
    M = [list(row) for row in A]
    U = _identity(m)
    V = _identity(n)

    def swap_rows(i, j):
        if i == j:
            return
        M[i], M[j] = M[j], M[i]
        U[i], U[j] = U[j], U[i]

    def swap_cols(i, j):
        if i == j:
            return
        for r in range(m):
            M[r][i], M[r][j] = M[r][j], M[r][i]
        for r in range(n):
            V[r][i], V[r][j] = V[r][j], V[r][i]

    def addmul_row(dst, src, q):           # row_dst += q * row_src
        if q == 0:
            return
        Md, Ms = M[dst], M[src]
        for k in range(n):
            Md[k] += q * Ms[k]
        Ud, Us = U[dst], U[src]
        for k in range(m):
            Ud[k] += q * Us[k]

    def addmul_col(dst, src, q):           # col_dst += q * col_src
        if q == 0:
            return
        for r in range(m):
            M[r][dst] += q * M[r][src]
        for r in range(n):
            V[r][dst] += q * V[r][src]

    def negate_row(i):
        for k in range(n):
            M[i][k] = -M[i][k]
        for k in range(m):
            U[i][k] = -U[i][k]

    t = 0
    while t < min(m, n):
        # locate a minimal-magnitude nonzero pivot in the active block M[t:,t:]
        pi = pj = -1
        best = None
        for i in range(t, m):
            for j in range(t, n):
                v = M[i][j]
                if v != 0 and (best is None or abs(v) < best):
                    best = abs(v); pi, pj = i, j
        if best is None:
            break                            # rest of the matrix is zero
        swap_rows(pi, t)
        swap_cols(pj, t)

        cleared = False
        while not cleared:
            cleared = True
            # reduce the rest of column t (rows below) using the pivot
            for i in range(t + 1, m):
                if M[i][t] != 0:
                    addmul_row(i, t, -(M[i][t] // M[t][t]))
                    if M[i][t] != 0:         # non-divisible remainder: re-pivot
                        swap_rows(i, t); cleared = False
            # reduce the rest of row t (cols to the right) using the pivot
            for j in range(t + 1, n):
                if M[t][j] != 0:
                    addmul_col(j, t, -(M[t][j] // M[t][t]))
                    if M[t][j] != 0:
                        swap_cols(j, t); cleared = False
            if not cleared:
                continue
            # enforce the divisibility chain: pivot must divide the whole block
            broke = False
            for i in range(t + 1, m):
                for j in range(t + 1, n):
                    if M[i][j] % M[t][t] != 0:
                        addmul_row(t, i, 1)   # pull a non-divisible entry into row t
                        cleared = False; broke = True
                        break
                if broke:
                    break

        if M[t][t] < 0:
            negate_row(t)
        t += 1

    return M, U, V


def invariant_factors(A: Matrix) -> List[int]:
    D, _, _ = smith_normal_form(A)
    m, n = _dims(D)
    return [D[i][i] for i in range(min(m, n)) if D[i][i] != 0]


def rank_ZZ(A: Matrix) -> int:
    return len(invariant_factors(A))


def kernel_ZZ(A: Matrix) -> List[Vector]:
    """Integer basis for {x in Z^n : A x = 0}.  From U A V = D: A x = 0  <=>
    D (V^{-1} x) = 0, free on the columns past the rank; x = V y."""
    m, n = _dims(A)
    if n == 0:
        return []
    D, U, V = smith_normal_form(A)
    r = sum(1 for i in range(min(m, n)) if D[i][i] != 0)
    return [[V[row][col] for row in range(n)] for col in range(r, n)]


# =============================================================================
#  Hermite normal form over Z  (row HNF: U A = H, U unimodular)
# =============================================================================
def hermite_normal_form(A: Matrix) -> Tuple[Matrix, Matrix]:
    m, n = _dims(A)
    M = [list(row) for row in A]
    U = _identity(m)

    def swap_rows(i, j):
        if i == j:
            return
        M[i], M[j] = M[j], M[i]
        U[i], U[j] = U[j], U[i]

    def addmul_row(dst, src, q):
        if q == 0:
            return
        Md, Ms = M[dst], M[src]
        for k in range(n):
            Md[k] += q * Ms[k]
        Ud, Us = U[dst], U[src]
        for k in range(m):
            Ud[k] += q * Us[k]

    def negate_row(i):
        for k in range(n):
            M[i][k] = -M[i][k]
        for k in range(m):
            U[i][k] = -U[i][k]

    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = next((i for i in range(row, m) if M[i][col] != 0), None)
        if piv is None:
            continue
        swap_rows(row, piv)
        # Euclidean reduction to clear the rest of the column below the pivot
        for i in range(row + 1, m):
            while M[i][col] != 0:
                addmul_row(row, i, -(M[row][col] // M[i][col]))
                swap_rows(row, i)
        if M[row][col] < 0:
            negate_row(row)
        # reduce entries above the pivot modulo it (canonical HNF)
        p = M[row][col]
        if p != 0:
            for i in range(row):
                q = M[i][col] // p
                addmul_row(i, row, -q)
        row += 1

    return M, U


def det_ZZ(A: Matrix) -> int:
    """Exact integer determinant via the fraction-free Bareiss algorithm."""
    n, nc = _dims(A)
    assert n == nc, "determinant requires a square matrix"
    if n == 0:
        return 1
    M = [list(row) for row in A]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if M[k][k] == 0:
            sw = next((i for i in range(k + 1, n) if M[i][k] != 0), None)
            if sw is None:
                return 0
            M[k], M[sw] = M[sw], M[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // prev
        prev = M[k][k]
    return sign * M[n - 1][n - 1]


# =============================================================================
#  Rational (Q) row reduction
# =============================================================================
def rref_QQ(A) -> Tuple[List[List[Fraction]], List[int]]:
    m, n = _dims(A)
    M = [[Fraction(x) for x in row] for row in A]
    pivots: List[int] = []
    r = 0
    for c in range(n):
        piv = next((i for i in range(r, m) if M[i][c] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        pv = M[r][c]
        M[r] = [x / pv for x in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        pivots.append(c)
        r += 1
        if r == m:
            break
    return M, pivots


def rank_QQ(A) -> int:
    return len(rref_QQ(A)[1])


def nullspace_QQ(A) -> List[List[Fraction]]:
    m, n = _dims(A)
    if n == 0:
        return []
    M, pivots = rref_QQ(A)
    pivotset = set(pivots)
    basis: List[List[Fraction]] = []
    for f in (c for c in range(n) if c not in pivotset):
        v = [Fraction(0)] * n
        v[f] = Fraction(1)
        for ri, pc in enumerate(pivots):
            v[pc] = -M[ri][f]
        basis.append(v)
    return basis


def solve_QQ(A, b) -> Optional[List[Fraction]]:
    """One solution of A x = b over Q, or None if inconsistent."""
    m, n = _dims(A)
    aug = [[Fraction(A[i][j]) for j in range(n)] + [Fraction(b[i])] for i in range(m)]
    M, pivots = rref_QQ(aug)
    # inconsistent iff a pivot sits in the augmented column
    if pivots and pivots[-1] == n:
        return None
    x = [Fraction(0)] * n
    for ri, pc in enumerate(pivots):
        if pc < n:
            x[pc] = M[ri][n]
    return x


# =============================================================================
#  Prime field GF(p)
# =============================================================================
def _rref_modp(A, p: int) -> Tuple[List[List[int]], List[int]]:
    m, n = _dims(A)
    M = [[x % p for x in row] for row in A]
    pivots: List[int] = []
    r = 0
    for c in range(n):
        piv = next((i for i in range(r, m) if M[i][c] % p != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = pow(M[r][c], p - 2, p)              # Fermat inverse (p prime)
        M[r] = [(x * inv) % p for x in M[r]]
        for i in range(m):
            if i != r and M[i][c] % p != 0:
                f = M[i][c]
                M[i] = [(a - f * b) % p for a, b in zip(M[i], M[r])]
        pivots.append(c)
        r += 1
        if r == m:
            break
    return M, pivots


def rank_modp(A, p: int) -> int:
    return len(_rref_modp(A, p)[1])


def nullspace_modp(A, p: int) -> List[List[int]]:
    m, n = _dims(A)
    if n == 0:
        return []
    M, pivots = _rref_modp(A, p)
    pivotset = set(pivots)
    basis: List[List[int]] = []
    for f in (c for c in range(n) if c not in pivotset):
        v = [0] * n
        v[f] = 1
        for ri, pc in enumerate(pivots):
            v[pc] = (-M[ri][f]) % p
        basis.append(v)
    return basis


# =============================================================================
#  Homology with torsion
# =============================================================================
def homology(dim_n: int,
             D_in: Optional[Matrix],
             D_out: Optional[Matrix]) -> Tuple[int, List[int]]:
    """H_n = ker(D_in)/im(D_out) for  C_{n+1} --D_out--> C_n --D_in--> C_{n-1}.

    Betti number  = nullity(D_in) - rank(D_out) = (dim_n - rank D_in) - rank D_out.
    Torsion       = invariant factors of D_out that exceed 1.
    """
    rank_in = rank_ZZ(D_in) if D_in else 0
    if D_out:
        facs = invariant_factors(D_out)
        rank_out = len(facs)
        torsion = [d for d in facs if d > 1]
    else:
        rank_out = 0
        torsion = []
    betti = (dim_n - rank_in) - rank_out
    return betti, torsion


# =============================================================================
#  EXHAUSTIVE SELF-TEST
# =============================================================================
def _unimodular(M: Matrix) -> bool:
    return abs(det_ZZ(M)) == 1

def _is_diagonal(M: Matrix) -> bool:
    m, n = _dims(M)
    return all(M[i][j] == 0 for i in range(m) for j in range(n) if i != j)

def _divides_chain(D: Matrix) -> bool:
    m, n = _dims(D)
    diag = [D[i][i] for i in range(min(m, n))]
    nz = [d for d in diag if d != 0]
    return all(nz[i] != 0 and nz[i + 1] % nz[i] == 0 for i in range(len(nz) - 1))

def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 80)
    print("xla.py  -  TIER-0 exact linear algebra self-test")
    print("=" * 80)

    # ---- Smith normal form ----
    print("\n--- Smith normal form over Z (U A V = D, unimodular, divisibility) ---")
    cases = [
        ([[2, 4], [6, 8]],                 [2, 4]),
        ([[1, 2, 3], [4, 5, 6], [7, 8, 9]], [1, 3]),
        ([[2, 0], [0, 3]],                 [1, 6]),     # diag(2,3) ~ diag(1,6)
        ([[6, 0, 0], [0, 4, 0], [0, 0, 2]], [2, 2, 12]),# gcd-chain rearrangement
        ([[1, 2, 3], [4, 5, 6]],           [1, 3]),     # rectangular wide
        ([[1, 4], [2, 5], [3, 6]],         [1, 3]),     # rectangular tall
        ([[0, 0], [0, 0]],                 []),         # zero matrix
    ]
    snf_ok = True
    for A, expect in cases:
        D, U, V = smith_normal_form(A)
        prod = matmul(matmul(U, A), V)
        good = (prod == D and _is_diagonal(D) and _divides_chain(D)
                and _unimodular(U) and _unimodular(V)
                and invariant_factors(A) == expect)
        if not good:
            snf_ok = False
            print(f"      mismatch: A={A} -> factors {invariant_factors(A)} expected {expect}")
    T("Smith normal form: U A V = D, U,V unimodular, chain, known invariant factors", snf_ok)

    # ---- Hermite normal form ----
    print("\n--- Hermite normal form over Z (U A = H, U unimodular, canonical) ---")
    hnf_cases = [
        [[2, 3, 6], [5, 6, 1], [8, 3, 1]],
        [[2, 4, 4], [-6, 6, 12], [10, -4, -16]],
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    ]
    hnf_ok = True
    for A in hnf_cases:
        H, U = hermite_normal_form(A)
        if matmul(U, A) != H or not _unimodular(U):
            hnf_ok = False
        # upper-triangular-by-pivots with positive pivots, above-pivot reduced
        m, n = _dims(H)
        prow = -1
        for i in range(m):
            piv = next((j for j in range(n) if H[i][j] != 0), None)
            if piv is None:
                continue
            if piv <= prow or H[i][piv] <= 0:
                hnf_ok = False
            for k in range(i):
                if not (0 <= H[k][piv] < H[i][piv]):
                    hnf_ok = False
            prow = piv
    T("Hermite normal form: U A = H, U unimodular, canonical row-echelon form", hnf_ok)

    # ---- integer kernel ----
    print("\n--- integer kernel  kernel_ZZ (A x = 0) ---")
    A = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    ker = kernel_ZZ(A)
    ker_ok = (len(ker) == 3 - rank_ZZ(A))
    for v in ker:
        prod = [sum(A[i][j] * v[j] for j in range(3)) for i in range(3)]
        if any(x != 0 for x in prod):
            ker_ok = False
    T("kernel_ZZ: A v = 0 for every basis vector, correct nullity", ker_ok)

    # ---- determinant ----
    print("\n--- exact determinant (Bareiss) ---")
    T("det_ZZ([[1,2],[3,4]]) = -2", det_ZZ([[1, 2], [3, 4]]) == -2)
    T("det_ZZ(3x3 magic-ish) matches cofactor value",
      det_ZZ([[2, 1, 1], [1, 3, 2], [1, 0, 0]]) == -1)
    T("det_ZZ of singular = 0", det_ZZ([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == 0)

    # ---- rational rank / nullspace / solve ----
    print("\n--- rational (Q) rank, nullspace, solve ---")
    T("rank_QQ rank-2", rank_QQ(A) == 2)
    nsq = nullspace_QQ(A)
    ns_ok = (len(nsq) == 1)
    for v in nsq:
        prod = [sum(Fraction(A[i][j]) * v[j] for j in range(3)) for i in range(3)]
        if any(x != 0 for x in prod):
            ns_ok = False
    T("nullspace_QQ: A v = 0, dim 1", ns_ok)
    sol = solve_QQ([[2, 1], [1, 3]], [3, 5])
    T("solve_QQ([[2,1],[1,3]], [3,5]) = [4/5, 7/5]",
      sol == [Fraction(4, 5), Fraction(7, 5)])
    T("solve_QQ inconsistent -> None",
      solve_QQ([[1, 1], [1, 1]], [1, 2]) is None)

    # ---- rank over Z agrees with rank over Q ----
    T("rank_ZZ == rank_QQ on test matrix", rank_ZZ(A) == rank_QQ(A))

    # ---- GF(p) ----
    print("\n--- prime field GF(p) ---")
    # [[1,1],[1,1]] has rank 1 mod 2; rank 1 over Q too
    T("rank_modp rank drop mod 2", rank_modp([[1, 1], [1, 1]], 2) == 1)
    # 2 == 0 mod 2 so [[2,0],[0,2]] is the zero matrix mod 2 -> rank 0
    T("rank_modp sees 2==0 mod 2", rank_modp([[2, 0], [0, 2]], 2) == 0)
    nsp = nullspace_modp([[1, 1, 0], [0, 0, 1]], 3)
    nsp_ok = (len(nsp) == 1)
    for v in nsp:
        for row in [[1, 1, 0], [0, 0, 1]]:
            if sum(row[j] * v[j] for j in range(3)) % 3 != 0:
                nsp_ok = False
    T("nullspace_modp: A v = 0 mod p", nsp_ok)

    # ---- homology with torsion ----
    print("\n--- homology with torsion (the payoff) ---")
    # 0 -> Z --x2--> Z -> 0 :  H_0 = Z/2,  H_1 = 0
    b0, t0 = homology(1, None, [[2]])
    b1, t1 = homology(1, [[2]], None)
    T("twisted complex  H_0 = Z/2  (betti 0, torsion [2])", b0 == 0 and t0 == [2])
    T("twisted complex  H_1 = 0", b1 == 0 and t1 == [])
    # circle S^1 (triangle): boundary d_1 of 3 edges into 3 vertices
    d1 = [[-1, 0, 1], [1, -1, 0], [0, 1, -1]]
    cb0, ct0 = homology(3, None, d1)     # H_0
    cb1, ct1 = homology(3, d1, None)     # H_1
    T("circle  H_0 = Z (betti 1, no torsion)", cb0 == 1 and ct0 == [])
    T("circle  H_1 = Z (betti 1, no torsion)", cb1 == 1 and ct1 == [])
    # a point: 1 vertex, no edges -> H_0 = Z
    pb0, pt0 = homology(1, None, None)
    T("point  H_0 = Z", pb0 == 1 and pt0 == [])

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 80)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  XLA TIER-0 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 80)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
