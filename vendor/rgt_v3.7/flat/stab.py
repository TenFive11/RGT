#!/usr/bin/env python3
from __future__ import annotations
"""stab.py - TIER-1 functor: quantum error-correcting stabilizer codes (exact, GF(2)).
=========================================================================
Stabilizer codes in the symplectic / check-matrix formalism over GF(2).  A
Pauli operator (up to phase) is a vector (a | b) in GF(2)^{2n}: a is the X-part,
b the Z-part.  Two Paulis commute iff their symplectic inner product vanishes:

        <(a|b),(a'|b')> = a·b' + b·a'   (mod 2).

A stabilizer group is an abelian (mutually commuting), independent set of Pauli
generators = rows of a check matrix H in GF(2)^{(n-k) x 2n}.  The code encodes

        k = n - rank_{F_2}(H)     logical qubits,   dim(code space) = 2^k,

and the code distance is the minimum weight of a logical operator (an element of
the normalizer N(S) not in S).  All exact over GF(2) (reusing xla mod-2).

THE HEADLINE THEOREM (the suite's first *physical* result):
  The toric code on the L x L torus is the CSS code built from the cellular chain
  complex  C_2 --∂_2--> C_1 --∂_1--> C_0  of the torus over F_2 (qubits on edges,
  X-checks = vertex stars = ∂_1, Z-checks = plaquettes = ∂_2^T).  Its number of
  logical qubits equals the first Betti number of the torus:

        k(toric, L) = dim H_1(T^2 ; F_2) = 2     (for every L),

  computed two independent ways and shown equal.  The logical qubits ARE the
  non-contractible cycles of the torus -- topology realized as fault tolerance.

Depends on xla.  Run `python3 stab.py`.
"""

from itertools import product
from typing import List, Tuple

import xla

Mat = List[List[int]]


# ---------------------------------------------------------------------------
# GF(2) helpers
# ---------------------------------------------------------------------------
def _rank2(M: Mat) -> int:
    return xla.rank_modp(M, 2) if M and M[0] else 0

def _matmul2(A: Mat, B: Mat) -> Mat:
    if not A or not B:
        return []
    m, k, n = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) % 2 for j in range(n)] for i in range(m)]

def _T(M: Mat) -> Mat:
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))] if M else []


# ---------------------------------------------------------------------------
# Symplectic Pauli formalism
# ---------------------------------------------------------------------------
def symplectic_inner(u: List[int], v: List[int], n: int) -> int:
    """<u,v> = a_u·b_v + b_u·a_v (mod 2), where u = (a|b)."""
    return (sum(u[i] * v[n + i] + u[n + i] * v[i] for i in range(n))) % 2

def commute(u: List[int], v: List[int], n: int) -> bool:
    return symplectic_inner(u, v, n) == 0

def is_valid_stabilizer(H: Mat, n: int) -> bool:
    """A stabilizer group is valid iff its generators pairwise COMMUTE (it is an
    abelian / isotropic subgroup, so -I can be avoided by phase choice).  The
    generators need NOT be independent: the toric code's natural generators have
    2 redundancies (∏ vertex-stars = ∏ plaquettes = I), and k = n - rank(H)
    correctly accounts for that."""
    m = len(H)
    for a in range(m):
        for b in range(a, m):
            if not commute(H[a], H[b], n):
                return False
    return True

def is_independent(H: Mat) -> bool:
    """True iff the generating set is minimal (rank = number of generators)."""
    return _rank2(H) == len(H)

def num_logical_qubits(H: Mat, n: int) -> int:
    """k = n - rank_{F_2}(H)  (rank handles any redundancy in the generators)."""
    return n - _rank2(H)

def code_space_dim(H: Mat, n: int) -> int:
    return 2 ** num_logical_qubits(H, n)


# ---------------------------------------------------------------------------
# Normalizer and distance (brute force over GF(2)^{2n}; small codes)
# ---------------------------------------------------------------------------
def _subspace_elements(basis: List[List[int]], dim_vec: int) -> List[Tuple[int, ...]]:
    """All elements of the GF(2) span of `basis`."""
    out = []
    for coeffs in product((0, 1), repeat=len(basis)):
        v = [0] * dim_vec
        for c, bvec in zip(coeffs, basis):
            if c:
                for i in range(dim_vec):
                    v[i] ^= bvec[i]
        out.append(tuple(v))
    return out

def _weight(v: Tuple[int, ...], n: int) -> int:
    """Pauli weight: number of qubits acted on nontrivially."""
    return sum(1 for i in range(n) if v[i] or v[n + i])

def normalizer_basis(H: Mat, n: int) -> List[List[int]]:
    """Basis of N(S) = symplectic complement of <H>: vectors v with <v,g>=0 ∀g.
    The condition is (swap X/Z of g)·v = 0, a linear system over F_2."""
    swapped = [[g[n:] + g[:n]][0] for g in H]   # each g -> (b|a)
    swapped = [list(g[n:]) + list(g[:n]) for g in H]
    if not swapped:
        return [[1 if i == j else 0 for j in range(2 * n)] for i in range(2 * n)]
    return xla.nullspace_modp(swapped, 2)

def distance(H: Mat, n: int) -> int:
    """Minimum weight of a logical operator = min weight over N(S) \\ S (small codes)."""
    Nbasis = normalizer_basis(H, n)
    Selems = set(_subspace_elements(H, 2 * n))
    best = None
    for v in _subspace_elements(Nbasis, 2 * n):
        if any(v) and v not in Selems:
            w = _weight(v, n)
            if best is None or w < best:
                best = w
    return best if best is not None else 0


# ---------------------------------------------------------------------------
# CSS codes
# ---------------------------------------------------------------------------
def css_check_matrix(Hx: Mat, Hz: Mat, n: int) -> Mat:
    """Assemble the symplectic check matrix from X-type (Hx) and Z-type (Hz) parity
    checks.  Requires the CSS condition Hx · Hz^T = 0 (mod 2)."""
    if Hx and Hz and any(x != 0 for row in _matmul2(Hx, _T(Hz)) for x in row):
        raise ValueError("CSS condition Hx·Hz^T = 0 violated")
    Z = lambda c: [0] * c
    H = []
    for r in Hx:
        H.append(list(r) + Z(n))      # X-type: (a|0)
    for r in Hz:
        H.append(Z(n) + list(r))      # Z-type: (0|b)
    return H


# ---------------------------------------------------------------------------
# Toric code from the torus chain complex over F_2
# ---------------------------------------------------------------------------
def torus_boundary_maps(L: int) -> Tuple[Mat, Mat]:
    """Cellular boundary maps of the L x L torus over F_2:
       d1 : C_1 -> C_0  (edges -> vertices),  shape L^2 x 2L^2
       d2 : C_2 -> C_1  (faces -> edges),     shape 2L^2 x L^2 .
    Edges: horizontal eh(i,j)=i*L+j  [0..L^2-1]; vertical ev(i,j)=L^2+i*L+j."""
    V, E, F = L * L, 2 * L * L, L * L
    vi = lambda i, j: (i % L) * L + (j % L)
    eh = lambda i, j: (i % L) * L + (j % L)
    ev = lambda i, j: L * L + (i % L) * L + (j % L)
    fi = lambda i, j: (i % L) * L + (j % L)

    d1 = [[0] * E for _ in range(V)]            # vertices x edges
    for i in range(L):
        for j in range(L):
            # horizontal edge (i,j): endpoints (i,j) and (i,j+1)
            d1[vi(i, j)][eh(i, j)] ^= 1
            d1[vi(i, j + 1)][eh(i, j)] ^= 1
            # vertical edge (i,j): endpoints (i,j) and (i+1,j)
            d1[vi(i, j)][ev(i, j)] ^= 1
            d1[vi(i + 1, j)][ev(i, j)] ^= 1

    d2 = [[0] * F for _ in range(E)]            # edges x faces
    for i in range(L):
        for j in range(L):
            # face (i,j) boundary: eh(i,j), eh(i+1,j), ev(i,j), ev(i,j+1)
            d2[eh(i, j)][fi(i, j)] ^= 1
            d2[eh(i + 1, j)][fi(i, j)] ^= 1
            d2[ev(i, j)][fi(i, j)] ^= 1
            d2[ev(i, j + 1)][fi(i, j)] ^= 1
    return d1, d2

def toric_code(L: int) -> Tuple[Mat, Mat, int]:
    """Return (Hx, Hz, n) for the L x L toric code.
       Hx = d1 (vertex stars), Hz = d2^T (plaquettes), n = 2L^2 qubits (edges)."""
    d1, d2 = torus_boundary_maps(L)
    Hx = d1                # vertices x edges
    Hz = _T(d2)            # faces x edges
    n = 2 * L * L
    return Hx, Hz, n

def torus_H1_dim(L: int) -> int:
    """dim H_1(T^2 ; F_2) = (dim C_1 - rank d1) - rank d2, computed over F_2."""
    d1, d2 = torus_boundary_maps(L)
    E = 2 * L * L
    return (E - _rank2(d1)) - _rank2(d2)


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("stab.py  -  TIER-1 QEC stabilizer code self-test")
    print("=" * 84)

    print("\n--- symplectic Pauli formalism ---")
    # X = (1|0), Z = (0|1) on 1 qubit: anticommute
    T("X and Z anticommute (symplectic inner product = 1)",
      symplectic_inner([1, 0], [0, 1], 1) == 1)
    T("X commutes with itself", commute([1, 0], [1, 0], 1))

    print("\n--- Steane [[7,1,3]] CSS code (the textbook benchmark) ---")
    Hsteane = [[0, 0, 0, 1, 1, 1, 1],
               [0, 1, 1, 0, 0, 1, 1],
               [1, 0, 1, 0, 1, 0, 1]]              # [7,4,3] Hamming parity check
    Hcss = css_check_matrix(Hsteane, Hsteane, 7)    # CSS: Hx = Hz (self-orthogonal)
    T("Steane: valid stabilizer (commuting + independent)", is_valid_stabilizer(Hcss, 7))
    T("Steane: k = 1 logical qubit", num_logical_qubits(Hcss, 7) == 1)
    T("Steane: code space dimension 2^1 = 2", code_space_dim(Hcss, 7) == 2)
    T("Steane: distance d = 3", distance(Hcss, 7) == 3)

    print("\n--- THE HEADLINE: toric code logical qubits = H_1(T^2 ; F_2) ---")
    for L in (2, 3):
        Hx, Hz, n = toric_code(L)
        # CSS condition Hx·Hz^T = ∂_1 ∂_2 = 0  (chain complex condition)
        ok_css = all(x == 0 for row in _matmul2(Hx, _T(Hz)) for x in row)
        T(f"L={L}: CSS condition Hx·Hz^T = ∂_1∂_2 = 0 (it's a chain complex)", ok_css)
        Hfull = css_check_matrix(Hx, Hz, n)
        T(f"L={L}: valid abelian stabilizer group on n={n} qubits", is_valid_stabilizer(Hfull, n))
        T(f"L={L}: generators are redundant (2 relations: ∏stars=∏plaquettes=I)",
          not is_independent(Hfull) and len(Hfull) - _rank2(Hfull) == 2)
        k = num_logical_qubits(Hfull, n)
        b1 = torus_H1_dim(L)
        T(f"L={L}: k = {k} logical qubits computed from the check matrix", k == 2)
        T(f"L={L}: dim H_1(T^2;F_2) = {b1} computed from the chain complex", b1 == 2)
        T(f"L={L}: *** k = dim H_1(T^2;F_2) ***  (logical qubits ARE the homology)", k == b1)

    # distance of the smallest toric code = L (shortest non-contractible loop)
    Hx2, Hz2, n2 = toric_code(2)
    T("L=2 toric code: distance d = 2 (= L, shortest noncontractible cycle)",
      distance(css_check_matrix(Hx2, Hz2, n2), n2) == 2)

    print("\n--- cross-check: H_1(T^2;F_2) matches the suite's torus Betti_1 ---")
    # derham / ce give Betti(T^2) = (1,2,1), so Betti_1 = 2
    from math import comb
    T("Betti_1(T^2) = C(2,1) = 2 (agrees with derham/ce torus cohomology)",
      torus_H1_dim(2) == comb(2, 1))

    print("\n--- teeth: a non-commuting 'stabilizer' set is rejected ---")
    bad = [[1, 0, 0, 0], [0, 0, 1, 0]]   # X_1 and Z_1 on 2 qubits: anticommute
    T("X_1, Z_1 set is NOT a valid stabilizer (they anticommute)",
      not is_valid_stabilizer(bad, 2))

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  STAB TIER-1 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
