#!/usr/bin/env python3
from __future__ import annotations
"""fib.py - TIER-3 functor: mapping cones, fiber sequences, Mayer-Vietoris (exact).
=========================================================================
The mapping cone of a chain map f: C -> D is the chain complex

        Cone(f)_n = C_{n-1} ⊕ D_n ,
        d(c, d) = (-d_C c,  f(c) + d_D d) ,

which is a genuine complex (d^2 = 0 follows from f being a chain map).  Its
homology sits in the long exact sequence

        ... -> H_n(C) -> H_n(D) -> H_n(Cone f) -> H_{n-1}(C) -> ...

and when f is injective on chains, Cone(f) computes the homology of the cokernel
D/f(C).  This gives Mayer-Vietoris: the union U = A ∪_C B is the cone of
(i_A, -i_B): C -> A ⊕ B.

Everything here is a real finite construction over Q -- no placeholders:
    direct_sum(A, B)                     A ⊕ B
    mapping_cone(C, D, f)                Cone(f) as a cx.Complex
    pushout(C, A, B, iA, iB)             A ∪_C B via the cone of (iA, -iB)

Verified:
  - Cone(id_C) is acyclic (a contractible complex) for several C;
  - Cone(0: C->D) has H_n = H_n(D) ⊕ H_{n-1}(C)  (the split cone);
  - the circle S^1 = two intervals glued along two points has H_0 = H_1 = 1,
    computed through the general pushout machinery;
  - every cone built is a valid complex (d^2 = 0).

Depends on cx.  Run `python3 fib.py`.
"""

from fractions import Fraction
from typing import Dict, List

import cx as cxmod

Mat = List[list]


def _zeros(r, c): return [[Fraction(0)] * c for _ in range(r)]


def direct_sum(A: cxmod.Complex, B: cxmod.Complex, coeff='QQ') -> cxmod.Complex:
    """A ⊕ B: modules add, differentials are block-diagonal."""
    S = cxmod.Complex(coeff=coeff, direction=A.direction)
    degs = sorted(set(A.dim) | set(B.dim))
    for n in degs:
        S.set_module(n, A.dim.get(n, 0) + B.dim.get(n, 0))
    for n in degs:
        tgt = n + A.direction
        dA, dB = A.maps.get(n), B.maps.get(n)
        ra, ca = A.dim.get(tgt, 0), A.dim.get(n, 0)
        rb, cb = B.dim.get(tgt, 0), B.dim.get(n, 0)
        if (ra + rb) == 0 or (ca + cb) == 0:
            continue
        M = _zeros(ra + rb, ca + cb)
        if dA:
            for i in range(ra):
                for j in range(ca):
                    M[i][j] = Fraction(dA[i][j])
        if dB:
            for i in range(rb):
                for j in range(cb):
                    M[ra + i][ca + j] = Fraction(dB[i][j])
        S.set_map(n, M)
    return S


def mapping_cone(C: cxmod.Complex, D: cxmod.Complex,
                 f: Dict[int, Mat], coeff='QQ') -> cxmod.Complex:
    """Cone(f) for a degree-0 chain map f: C -> D (chain complexes, direction -1).
    f[n] is the matrix of f_n : C_n -> D_n  (rows = D_n, cols = C_n)."""
    assert C.direction == -1 and D.direction == -1, "mapping_cone expects chain complexes"
    cone = cxmod.Complex(coeff=coeff, direction=-1)
    degs = sorted(set(C.dim) | set(D.dim) | {d + 1 for d in C.dim})
    for n in degs:
        cone.set_module(n, C.dim.get(n - 1, 0) + D.dim.get(n, 0))
    for n in degs:
        cC1, dDn = C.dim.get(n - 1, 0), D.dim.get(n, 0)     # source blocks
        cC2, dD1 = C.dim.get(n - 2, 0), D.dim.get(n - 1, 0)  # target blocks
        rows, cols = cC2 + dD1, cC1 + dDn
        if rows == 0 or cols == 0:
            continue
        M = _zeros(rows, cols)
        dC = C.maps.get(n - 1)          # C_{n-1} -> C_{n-2}
        if dC:
            for i in range(cC2):
                for j in range(cC1):
                    M[i][j] = -Fraction(dC[i][j])
        fnm1 = f.get(n - 1)             # C_{n-1} -> D_{n-1}
        if fnm1:
            for i in range(dD1):
                for j in range(cC1):
                    M[cC2 + i][j] = Fraction(fnm1[i][j])
        dD = D.maps.get(n)              # D_n -> D_{n-1}
        if dD:
            for i in range(dD1):
                for j in range(dDn):
                    M[cC2 + i][cC1 + j] = Fraction(dD[i][j])
        cone.set_map(n, M)
    return cone


def pushout(C: cxmod.Complex, A: cxmod.Complex, B: cxmod.Complex,
            iA: Dict[int, Mat], iB: Dict[int, Mat], coeff='QQ') -> cxmod.Complex:
    """U = A ∪_C B, computed as the mapping cone of (iA, -iB): C -> A ⊕ B."""
    AB = direct_sum(A, B, coeff)
    f: Dict[int, Mat] = {}
    degs = sorted(set(iA) | set(iB) | set(C.dim))
    for n in degs:
        cn = C.dim.get(n, 0)
        an, bn = A.dim.get(n, 0), B.dim.get(n, 0)
        if cn == 0 or (an + bn) == 0:
            continue
        M = _zeros(an + bn, cn)
        mA, mB = iA.get(n), iB.get(n)
        if mA:
            for i in range(an):
                for j in range(cn):
                    M[i][j] = Fraction(mA[i][j])
        if mB:
            for i in range(bn):
                for j in range(cn):
                    M[an + i][j] = -Fraction(mB[i][j])
        f[n] = M
    return mapping_cone(C, AB, f, coeff)


# --- small chain complexes for the tests ---
def interval() -> cxmod.Complex:
    """An interval: 2 vertices, 1 edge, ∂e = v1 - v0.  H_0=1, H_1=0."""
    c = cxmod.Complex(coeff='QQ', direction=-1)
    c.set_module(0, 2); c.set_module(1, 1)
    c.set_map(1, [[-1], [1]])
    return c

def two_points() -> cxmod.Complex:
    c = cxmod.Complex(coeff='QQ', direction=-1)
    c.set_module(0, 2)
    return c

def sphere2() -> cxmod.Complex:
    """S^2 as a CW complex: one 0-cell, one 2-cell, NO 1-cells.  H = (1,0,1).
    The boundary C_2 -> C_1 is the zero map INTO THE ZERO MODULE, so no matrix
    is set (absent maps are zero).  Setting a 1x1 matrix here would implicitly
    create a phantom 1-cell and change the space to S^1 v S^2."""
    c = cxmod.Complex(coeff='QQ', direction=-1)
    c.set_module(0, 1); c.set_module(2, 1)
    return c


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("fib.py  -  TIER-3 mapping cone / Mayer-Vietoris self-test")
    print("=" * 84)

    print("\n--- mapping cone of the identity is acyclic (contractible) ---")
    for name, Cpx in [("interval", interval()), ("two points", two_points()),
                      ("S^2", sphere2())]:
        idf = {n: [[Fraction(1 if i == j else 0) for j in range(Cpx.dim[n])]
                   for i in range(Cpx.dim[n])] for n in Cpx.dim}
        cone = mapping_cone(Cpx, Cpx, idf)
        T(f"Cone(id_{name}) is a complex (d^2=0)", cone.is_complex())
        T(f"Cone(id_{name}) is acyclic (H=0)",
          all(cone.homology(n).dim == 0 for n in range(-1, 5)))

    print("\n--- mapping cone of the zero map splits: H_n = H_n(D) ⊕ H_{n-1}(C) ---")
    C = interval(); D = sphere2()
    zero = {n: _zeros(D.dim.get(n, 0), C.dim.get(n, 0)) for n in set(C.dim) | set(D.dim)}
    cone0 = mapping_cone(C, D, zero)
    T("Cone(0: interval->S^2) is a valid complex", cone0.is_complex())
    # H_n(Cone) = H_n(S^2) ⊕ H_{n-1}(interval): H_0 = 1, H_1 = 0+1(=H_0 interval shifted)=1, H_2 = 1
    T("H_0(Cone(0)) = 1", cone0.homology(0).dim == 1)
    T("H_1(Cone(0)) = H_1(S^2) ⊕ H_0(interval) = 0 ⊕ 1 = 1", cone0.homology(1).dim == 1)
    T("H_2(Cone(0)) = H_2(S^2) ⊕ H_1(interval) = 1 ⊕ 0 = 1", cone0.homology(2).dim == 1)

    print("\n--- the circle S^1 = two intervals glued along two points (Mayer-Vietoris) ---")
    A, B, Cpts = interval(), interval(), two_points()
    iA = {0: [[1, 0], [0, 1]]}            # point0->v0(A), point1->v1(A)
    iB = {0: [[0, 1], [1, 0]]}            # twisted: point0->v1(B), point1->v0(B)
    U = pushout(Cpts, A, B, iA, iB)
    T("pushout complex is valid (d^2=0)", U.is_complex())
    T("H_0(S^1) = 1", U.homology(0).dim == 1)
    T("H_1(S^1) = 1", U.homology(1).dim == 1)
    T("Euler characteristic chi(S^1) = 0", U.euler_characteristic() == 0)

    print("\n--- gluing two intervals at a SINGLE point is contractible (a tree) ---")
    one_point = cxmod.Complex(coeff='QQ', direction=-1); one_point.set_module(0, 1)
    # point -> v0 of A,  point -> v0 of B : two intervals joined at one end = a path (contractible)
    U2 = pushout(one_point, interval(), interval(), {0: [[1], [0]]}, {0: [[1], [0]]})
    T("single-point gluing: H_0 = 1", U2.homology(0).dim == 1)
    T("single-point gluing: H_1 = 0 (contractible tree, no cycle)", U2.homology(1).dim == 0)

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  FIB TIER-3 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
