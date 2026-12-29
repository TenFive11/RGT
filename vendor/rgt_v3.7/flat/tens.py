#!/usr/bin/env python3
from __future__ import annotations
"""tens.py - TIER-0 substrate: tensor products of chain/cochain complexes.
=========================================================================
The tensor product  (A ⊗ B)  of two chain/cochain complexes, computed
exactly over a field (QQ or GF(p)).  This is the primary Tier-0 missing
piece required by:

    htk   (L∞/A∞ homotopy transfer): needs the bar construction B(A) = ⊕ A^{⊗n}
    aksz  (AKSZ sigma-models):        needs tensor products of dg-algebras
    ext   (Cartan calculus):           tensor products of de Rham forms
    sseq  (spectral sequences):        double complexes are tensor products

Definition (cochain convention, direction=+1):
    (A⊗B)^n = ⊕_{p+q=n} A^p ⊗ B^q                  (Kronecker product of modules)
    d(a⊗b) = da⊗b + (-1)^p a⊗db                     (Leibniz / Koszul sign rule)

Over a field, the Künneth formula is exact:
    H^n(A⊗B) = ⊕_{p+q=n} H^p(A) ⊗ H^q(B)
             = ⊕_{p+q=n} dim H^p(A) * dim H^q(B)    (in dimensions)
This is verified here as the acceptance criterion: for any two complexes over a
field, the tensor product's Betti numbers match the convolution of the factors'.

NOTE: For chain complexes (direction=-1), use the same formula with the sign
(-1)^p from the homological degree.  The builder handles both directions.

Depends on cx.  Run `python3 tens.py`.
"""

from fractions import Fraction
from typing import Dict, List, Optional, Tuple, Union

import cx as cxmod

Coeff = Union[str, Tuple[str, int]]


# ---------------------------------------------------------------------------
# Kronecker product  (over Fraction or int mod p)
# ---------------------------------------------------------------------------
def _zero(coeff: Coeff):
    return 0 if isinstance(coeff, tuple) else Fraction(0)

def _kron(A: List[list], B: List[list], coeff: Coeff) -> List[list]:
    """Kronecker product  A ⊗ B.  A: m×k,  B: p×q  ->  (m*p) × (k*q)."""
    if not A or not B: return []
    m, k = len(A), len(A[0])
    p, q = len(B), len(B[0])
    z = _zero(coeff)
    C = [[z] * (k * q) for _ in range(m * p)]
    for i in range(m):
        for j in range(k):
            for r in range(p):
                for s in range(q):
                    a = A[i][j]
                    b = B[r][s]
                    if isinstance(coeff, tuple):
                        C[i * p + r][j * q + s] = (a * b) % coeff[1]
                    else:
                        C[i * p + r][j * q + s] = Fraction(a) * Fraction(b)
    return C


def _eye(n: int, coeff: Coeff) -> List[list]:
    z = _zero(coeff)
    one = 1 if isinstance(coeff, tuple) else Fraction(1)
    return [[one if i == j else z for j in range(n)] for i in range(n)]


def _zero_mat(m: int, n: int, coeff: Coeff) -> List[list]:
    return [[_zero(coeff)] * n for _ in range(m)]


# ---------------------------------------------------------------------------
# Tensor product of two cx.Complex objects
# ---------------------------------------------------------------------------
def tensor_product(A: cxmod.Complex, B: cxmod.Complex,
                   coeff: Coeff = 'QQ') -> cxmod.Complex:
    """Build (A ⊗ B) as a cx.Complex over the given coefficient ring.

    Block order for total degree n: pairs (p, q) with p+q=n, sorted by p.
    The differential uses the Koszul sign rule: d = d_A⊗I + (-1)^p I⊗d_B.
    """
    # Collect all degrees that appear in A and B
    degs_A = sorted(A.dim.keys())
    degs_B = sorted(B.dim.keys())
    if not degs_A or not degs_B:
        return cxmod.Complex(coeff=coeff, direction=A.direction)

    min_n = min(degs_A) + min(degs_B)
    max_n = max(degs_A) + max(degs_B)
    direction = A.direction          # A and B must have the same direction

    # --- build block layout ---
    # offset[(p,q)] = start column of that block in total degree n = p+q
    offsets: Dict[Tuple[int, int], int] = {}
    total_dims: Dict[int, int] = {}
    for n in range(min_n, max_n + 1):
        off = 0
        for p in degs_A:
            q = n - p
            if q not in B.dim:
                continue
            dA, dB = A.dim[p], B.dim[q]
            if dA == 0 or dB == 0:
                continue
            offsets[(p, q)] = off
            off += dA * dB
        if off > 0:
            total_dims[n] = off

    # --- build the tensor product complex ---
    result = cxmod.Complex(coeff=coeff, direction=direction)
    for n, d in total_dims.items():
        result.set_module(n, d)

    for n in sorted(total_dims):
        n_tgt = n + direction
        if n_tgt not in total_dims:
            continue
        rows = total_dims[n_tgt]
        cols = total_dims[n]
        D = _zero_mat(rows, cols, coeff)
        for p in degs_A:
            q = n - p
            if (p, q) not in offsets:
                continue
            dA, dB = A.dim.get(p, 0), B.dim.get(q, 0)
            c_src = offsets[(p, q)]

            # --- d_A ⊗ I_B : block (p,q) -> block (p+direction, q) ---
            p_tgt = p + direction
            q_tgt = q
            if A.maps.get(p) is not None and (p_tgt, q_tgt) in offsets:
                dA_tgt = A.dim.get(p_tgt, 0)
                M_dA = A.maps[p]          # dA_tgt × dA  (or direction=-1: dA_prev × dA)
                M_block = _kron(M_dA, _eye(dB, coeff), coeff)
                r_tgt = offsets[(p_tgt, q_tgt)]
                for i in range(len(M_block)):
                    for j in range(len(M_block[0])):
                        v = M_block[i][j]
                        if isinstance(coeff, tuple):
                            D[r_tgt + i][c_src + j] = (D[r_tgt + i][c_src + j] + v) % coeff[1]
                        else:
                            D[r_tgt + i][c_src + j] += v

            # --- (-1)^p  I_A ⊗ d_B : block (p,q) -> block (p, q+direction) ---
            p_tgt2 = p
            q_tgt2 = q + direction
            if B.maps.get(q) is not None and (p_tgt2, q_tgt2) in offsets:
                dB_tgt = B.dim.get(q_tgt2, 0)
                M_dB = B.maps[q]          # dB_tgt × dB
                sign = (-1) ** p
                M_block2 = _kron(_eye(dA, coeff), M_dB, coeff)
                r_tgt2 = offsets[(p_tgt2, q_tgt2)]
                for i in range(len(M_block2)):
                    for j in range(len(M_block2[0])):
                        v = M_block2[i][j]
                        if isinstance(coeff, tuple):
                            sv = (sign * v) % coeff[1]
                        else:
                            sv = Fraction(sign) * v
                        if isinstance(coeff, tuple):
                            D[r_tgt2 + i][c_src + j] = (D[r_tgt2 + i][c_src + j] + sv) % coeff[1]
                        else:
                            D[r_tgt2 + i][c_src + j] += sv

        result.set_map(n, D)
    return result


# ---------------------------------------------------------------------------
# Künneth verification helper
# ---------------------------------------------------------------------------
def kunneth_check(A: cxmod.Complex, B: cxmod.Complex,
                  coeff: Coeff = 'QQ') -> bool:
    """Verify H^n(A⊗B) == Σ_{p+q=n} H^p(A)·H^q(B)  (Künneth over a field)."""
    T = tensor_product(A, B, coeff)
    degs_A = sorted(A.dim); degs_B = sorted(B.dim)
    min_n = min(degs_A) + min(degs_B)
    max_n = max(degs_A) + max(degs_B)
    for n in range(min_n, max_n + 1):
        got = T.homology(n).dim
        expected = sum(A.homology(p).dim * B.homology(q).dim
                       for p in degs_A for q in degs_B if p + q == n)
        if got != expected:
            return False
    return True


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    from math import comb
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 80)
    print("tens.py  -  TIER-0 tensor product of complexes self-test")
    print("=" * 80)

    def acyclic_1():
        c = cxmod.Complex('QQ', direction=+1)
        c.set_map(0, [[Fraction(1)]])    # ℚ --id--> ℚ, H = 0
        return c

    def trivial_1(d=0):
        c = cxmod.Complex('QQ', direction=+1)
        c.set_module(d, 1)              # just ℚ in degree d, H = ℚ
        return c

    def abelian_CE(n):
        """CE complex of abelian(n): C^k = C(n,k), all d=0, H^k = C(n,k)."""
        c = cxmod.Complex('QQ', direction=+1)
        for k in range(n + 1):
            c.set_module(k, comb(n, k))
        return c

    print("\n--- Kronecker product ---")
    from fractions import Fraction as F
    A = [[F(1), F(2)], [F(3), F(4)]]
    B = [[F(0), F(5)], [F(6), F(7)]]
    K = _kron(A, B, 'QQ')
    # A⊗B[0,0] = 1*0=0, [0,1]=1*5=5, [0,2]=2*0=0, [0,3]=2*5=10
    T("Kronecker product A⊗B first row", K[0] == [F(0),F(5),F(0),F(10)])
    T("Kronecker product A⊗B shape 4×4", len(K)==4 and len(K[0])==4)

    print("\n--- identity tensor (A ⊗ trivial) ≅ A ---")
    a = abelian_CE(2)
    t = trivial_1(0)
    at = tensor_product(a, t, 'QQ')
    T("d^2=0 on abelian_CE(2) ⊗ trivial", at.is_complex())
    T("H(A ⊗ ℚ[0]) ≅ H(A)  (Betti preserved)",
      all(at.homology(k).dim == a.homology(k).dim for k in range(3)))

    print("\n--- acyclic ⊗ anything = acyclic ---")
    acc = acyclic_1()
    a3 = abelian_CE(2)
    cross = tensor_product(acc, a3, 'QQ')
    T("d^2=0 on acyclic ⊗ abelian_CE(2)", cross.is_complex())
    T("H(acyclic ⊗ CE) = 0  (Künneth: 0 ⊗ H = 0)",
      all(cross.homology(n).dim == 0 for n in range(-1, 5)))

    print("\n--- Künneth: H^n(CE(ab(2)) ⊗ CE(ab(2))) = C(4,n) ---")
    a2a = abelian_CE(2); a2b = abelian_CE(2)
    prod = tensor_product(a2a, a2b, 'QQ')
    T("d^2=0 on CE(ab(2)) ⊗ CE(ab(2))", prod.is_complex())
    T("Künneth dims (1,4,6,4,1) = C(4,k)",
      [prod.homology(k).dim for k in range(5)] == [1, 4, 6, 4, 1])
    T("kunneth_check passes", kunneth_check(a2a, a2b, 'QQ'))

    print("\n--- Künneth: CE(ab(3)) ⊗ CE(ab(2)) -> C(5,k) ---")
    a3c = abelian_CE(3); a2c = abelian_CE(2)
    T("Künneth dims (1,5,10,10,5,1) = C(5,k)",
      [tensor_product(a3c, a2c, 'QQ').homology(k).dim for k in range(6)] == [1, 5, 10, 10, 5, 1])
    T("kunneth_check(CE(ab(3)), CE(ab(2)))", kunneth_check(a3c, a2c, 'QQ'))

    print("\n--- tensor product with non-zero differential ---")
    # A = (ℚ --2--> ℚ), H(A)_QQ = 0 (isomorphism over ℚ)
    A_2 = cxmod.Complex('QQ', direction=+1)
    A_2.set_map(0, [[Fraction(2)]])
    B_ab = abelian_CE(2)
    A2B = tensor_product(A_2, B_ab, 'QQ')
    T("d^2=0 on (x2-complex) ⊗ CE(ab(2))", A2B.is_complex())
    T("Künneth: 0 ⊗ H(CE(ab(2))) = 0  (since H(x2)=0 over ℚ)",
      kunneth_check(A_2, B_ab, 'QQ'))
    # Over GF(2): H(x2) = (ℤ/2, ℤ/2), so H(A⊗B) = convolution
    A_2_gf = cxmod.Complex(('GF', 2), direction=+1)
    A_2_gf.set_map(0, [[0]])        # x2 ≡ 0 mod 2
    B_gf = cxmod.Complex(('GF', 2), direction=+1)
    B_gf.set_module(0, 1); B_gf.set_module(1, 1)   # H = (1,1) over GF(2), d=0
    T("Künneth over GF(2): kunneth_check", kunneth_check(A_2_gf, B_gf, ('GF', 2)))

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 80)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  TENS TIER-0 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 80)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
