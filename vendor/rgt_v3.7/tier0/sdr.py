#!/usr/bin/env python3
from __future__ import annotations
"""sdr.py - TIER-0 substrate: strong deformation retracts (exact, over Q).
=========================================================================
A strong deformation retract (SDR) of a cochain complex (V, d) onto a smaller
complex (H, d_H) is the atomic input to homotopy transfer.  It is a triple

        i : H -> V,   p : V -> H,   h : V -> V   (degree -1)

satisfying the SDR axioms

        p i = 1_H,
        1_V - i p = d h + h d,
        h h = 0,   h i = 0,   p h = 0     (the "side conditions").

This kernel builds the *cohomological* SDR of any finite complex over Q: it takes
H = H^*(V) with chosen harmonic representatives, and produces i, p, h exactly by
the Hodge-style decomposition  V^n = B^n ⊕ Harm^n ⊕ C^n  where

        B^n    = im(d^{n-1})           (coboundaries),
        Harm^n ≅ H^n                   (a complement of B^n in ker d^n),
        C^n    = a complement of ker d^n in V^n  (so d|_{C^n} : C^n -> B^{n+1} iso),

with  i = (Harm ↪ V),  p = (V ↠ Harm ≅ H),  h|_{B^n} = (d|_{C^{n-1}})^{-1},
h|_{Harm⊕C} = 0.  All five axioms are then theorems, verified per degree.

Depends on xla, cx.  Run `python3 sdr.py`.
"""

from fractions import Fraction
from typing import Dict, List, Optional

import xla


# ---------------------------------------------------------------------------
# Exact matrix helpers over Q (rows-of-lists, Fraction entries)
# ---------------------------------------------------------------------------
def _F(x): return x if isinstance(x, Fraction) else Fraction(x)
def _fmat(M): return [[_F(M[i][j]) for j in range(len(M[i]))] for i in range(len(M))]
def _zeros(r, c): return [[Fraction(0)] * c for _ in range(r)]
def _eye(n): return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
def _T(M): return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))] if M else []
def _mm(A, B):
    if not A or not B: return _zeros(len(A), len(B[0]) if B else 0)
    m, k, n = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(n)] for i in range(m)]
def _sub(A, B): return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]
def _is_zero(M): return all(M[i][j] == 0 for i in range(len(M)) for j in range(len(M[0]))) if M and M[0] else True
def _eq(A, B):
    if len(A) != len(B): return False
    if not A: return True
    if len(A[0]) != len(B[0]): return False
    return all(A[i][j] == B[i][j] for i in range(len(A)) for j in range(len(A[0])))

def _rank(vecs):
    return xla.rank_QQ(vecs) if vecs else 0

def _compose(A, B, out_rows, inner, out_cols):
    """A (out_rows×inner) @ B (inner×out_cols) -> out_rows×out_cols, robust to inner=0."""
    return [[sum(A[i][t] * B[t][j] for t in range(inner)) for j in range(out_cols)]
            for i in range(out_rows)]

def _colspace(M, rows):
    """Basis of the column space of M (rows×cols), as list of column vectors."""
    if not M or not M[0]:
        return []
    cols = [[M[i][j] for i in range(rows)] for j in range(len(M[0]))]
    out = []
    for c in cols:
        if _rank(out + [c]) > _rank(out):
            out.append(c)
    return out

def _extend(have, cands, dim):
    """Greedily add candidate vectors that increase the rank of `have`."""
    basis = [list(v) for v in have]
    added = []
    for c in cands:
        if _rank(basis + [c]) > _rank(basis):
            basis.append(list(c)); added.append(list(c))
    return added

def _inverse(M):
    """Exact inverse of a square invertible matrix over Q (via column solves)."""
    n = len(M)
    cols = []
    for j in range(n):
        e = [Fraction(1 if i == j else 0) for i in range(n)]
        x = xla.solve_QQ(M, e)
        if x is None:
            raise ValueError("matrix not invertible")
        cols.append(x)
    # cols[j] is column j of the inverse
    return [[cols[j][i] for j in range(n)] for i in range(n)]

def _as_columns(vecs, dim):
    """Build a dim×len(vecs) matrix whose columns are the given vectors."""
    if not vecs:
        return _zeros(dim, 0)
    return [[vecs[j][i] for j in range(len(vecs))] for i in range(dim)]


# ---------------------------------------------------------------------------
# SDR
# ---------------------------------------------------------------------------
class SDR:
    """Per-degree SDR.  i[n]: H^n->V^n, p[n]: V^n->H^n, h[n]: V^n->V^{n-1},
    d[n]: V^n->V^{n+1}.  Missing degrees are zero-dimensional."""

    def __init__(self, dim_V: Dict[int, int], dim_H: Dict[int, int],
                 i_maps: Dict[int, list], p_maps: Dict[int, list],
                 h_maps: Dict[int, list], d_maps: Dict[int, list]):
        self.dim_V = dict(dim_V)
        self.dim_H = dict(dim_H)
        self.i = {n: _fmat(M) for n, M in i_maps.items()}
        self.p = {n: _fmat(M) for n, M in p_maps.items()}
        self.h = {n: _fmat(M) for n, M in h_maps.items()}
        self.d = {n: _fmat(M) for n, M in d_maps.items()}
        lo = min([n for n in self.dim_V] + [0])
        hi = max([n for n in self.dim_V] + [0])
        self.degrees = list(range(lo, hi + 1))

    def dV(self, n): return self.dim_V.get(n, 0)
    def dH(self, n): return self.dim_H.get(n, 0)
    def _i(self, n): return self.i.get(n) or _zeros(self.dV(n), self.dH(n))
    def _p(self, n): return self.p.get(n) or _zeros(self.dH(n), self.dV(n))
    def _h(self, n): return self.h.get(n) or _zeros(self.dV(n - 1), self.dV(n))
    def _d(self, n): return self.d.get(n) or _zeros(self.dV(n + 1), self.dV(n))

    def verify(self, verbose: bool = False) -> bool:
        ok = True
        for n in self.degrees:
            dv, dh = self.dV(n), self.dH(n)
            if dv == 0:
                continue
            dvm1, dvp1 = self.dV(n - 1), self.dV(n + 1)
            i_n, p_n = self._i(n), self._p(n)
            # 1) p i = 1_H
            if dh > 0:
                pi = _compose(p_n, i_n, dh, dv, dh)
                if not _eq(pi, _eye(dh)):
                    ok = False; verbose and print(f"  [n={n}] p i != 1_H")
            # 2) 1_V - i p = d h + h d
            ip = _compose(i_n, p_n, dv, dh, dv)
            dh_term = _compose(self._d(n - 1), self._h(n), dv, dvm1, dv)   # V^n->V^{n-1}->V^n
            hd_term = _compose(self._h(n + 1), self._d(n), dv, dvp1, dv)   # V^n->V^{n+1}->V^n
            lhs = _sub(_eye(dv), ip)
            rhs = [[dh_term[a][b] + hd_term[a][b] for b in range(dv)] for a in range(dv)]
            if not _eq(lhs, rhs):
                ok = False; verbose and print(f"  [n={n}] 1-ip != dh+hd")
            # 3) h h = 0   (V^n -> V^{n-1} -> V^{n-2})
            hh = _compose(self._h(n - 1), self._h(n), self.dV(n - 2), dvm1, dv)
            if not _is_zero(hh):
                ok = False; verbose and print(f"  [n={n}] h h != 0")
            # 4) h i = 0   (H^n -> V^n -> V^{n-1})
            if dh > 0:
                hi = _compose(self._h(n), i_n, dvm1, dv, dh)
                if not _is_zero(hi):
                    ok = False; verbose and print(f"  [n={n}] h i != 0")
            # 5) p h = 0   (V^n -> V^{n-1} -> H^{n-1})
            ph = _compose(self._p(n - 1), self._h(n), self.dH(n - 1), dvm1, dv)
            if not _is_zero(ph):
                ok = False; verbose and print(f"  [n={n}] p h != 0")
        return ok

    # --- flattened (total-space) view for the transfer engine ---
    def total(self):
        """Return (deg_V, deg_H, i_tot, p_tot, h_tot) with block-diagonal matrices
        over the ordered direct sum of all degrees."""
        degs = self.degrees
        offV, offH = {}, {}
        oV = oH = 0
        deg_V, deg_H = [], []
        for n in degs:
            offV[n] = oV; offH[n] = oH
            deg_V += [n] * self.dV(n); deg_H += [n] * self.dH(n)
            oV += self.dV(n); oH += self.dH(n)
        NV, NH = oV, oH
        i_tot = _zeros(NV, NH); p_tot = _zeros(NH, NV); h_tot = _zeros(NV, NV)
        for n in degs:
            i_n, p_n, h_n = self._i(n), self._p(n), self._h(n)
            for a in range(self.dV(n)):
                for b in range(self.dH(n)):
                    i_tot[offV[n] + a][offH[n] + b] = i_n[a][b]
            for a in range(self.dH(n)):
                for b in range(self.dV(n)):
                    p_tot[offH[n] + a][offV[n] + b] = p_n[a][b]
            for a in range(self.dV(n - 1)):
                for b in range(self.dV(n)):
                    h_tot[offV.get(n - 1, 0) + a][offV[n] + b] = h_n[a][b]
        return deg_V, deg_H, i_tot, p_tot, h_tot


# ---------------------------------------------------------------------------
# Cohomological SDR from a complex
# ---------------------------------------------------------------------------
def cohomological_sdr(dim_V: Dict[int, int], d_maps: Dict[int, list]) -> SDR:
    """Build the cohomological SDR of (V, d) over Q via V = B ⊕ Harm ⊕ C."""
    dim_V = {n: k for n, k in dim_V.items() if k > 0}
    lo = min(dim_V) if dim_V else 0
    hi = max(dim_V) if dim_V else 0

    def dV(n): return dim_V.get(n, 0)
    def dmap(n):  # d^n : V^n -> V^{n+1}
        M = d_maps.get(n)
        return _fmat(M) if M is not None else _zeros(dV(n + 1), dV(n))

    Z, B, Harm, C = {}, {}, {}, {}
    for n in range(lo, hi + 1):
        dn = dV(n)
        d_out = dmap(n)
        d_in = dmap(n - 1)
        # Z^n = ker d^n
        if dn == 0:
            Z[n] = []
        elif _is_zero(d_out):
            Z[n] = [list(r) for r in _eye(dn)]    # whole space; rows are the basis
        else:
            Z[n] = xla.nullspace_QQ(d_out)        # vectors of length dn
        # B^n = im d^{n-1}
        B[n] = _colspace(d_in, dn) if dn else []
        # Harm^n = complete B^n to a basis of Z^n
        Harm[n] = _extend(B[n], Z[n], dn)
        # C^n = complete Z^n to a basis of V^n
        C[n] = _extend(Z[n], _eye(dn), dn) if dn else []

    dim_H = {n: len(Harm[n]) for n in range(lo, hi + 1)}
    i_maps, p_maps, h_maps = {}, {}, {}
    for n in range(lo, hi + 1):
        dn = dV(n)
        if dn == 0:
            continue
        # basis-change matrix M_n = [B | Harm | C]  (columns)
        cols = B[n] + Harm[n] + C[n]
        M_n = _as_columns(cols, dn)
        M_inv = _inverse(M_n)
        nB, nHarm = len(B[n]), len(Harm[n])
        # i: columns = Harm basis
        i_maps[n] = _as_columns(Harm[n], dn)
        # p: the Harm-block rows of M_inv
        p_maps[n] = [list(M_inv[nB + r]) for r in range(nHarm)]
        # h: on B^n -> C^{n-1}; zero on Harm,C
        dnm1 = dV(n - 1)
        if nB > 0 and dnm1 > 0 and C[n - 1]:
            d_in = dmap(n - 1)
            # images of C^{n-1} basis under d^{n-1}  (columns, in V^n coords)
            IMG = _zeros(dn, len(C[n - 1]))
            for l, cvec in enumerate(C[n - 1]):
                img = [sum(d_in[a][b] * cvec[b] for b in range(dnm1)) for a in range(dn)]
                for a in range(dn):
                    IMG[a][l] = img[a]
            # for each B^n basis vector b_j, solve IMG y = b_j; h(b_j) = Σ y_l C^{n-1}_l
            H_B = _zeros(dnm1, nB)
            for j, bvec in enumerate(B[n]):
                y = xla.solve_QQ(IMG, list(bvec))
                if y is None:
                    raise ValueError(f"h-solve failed at degree {n}")
                hb = [sum(y[l] * C[n - 1][l][a] for l in range(len(C[n - 1]))) for a in range(dnm1)]
                for a in range(dnm1):
                    H_B[a][j] = hb[a]
            # h in M-basis: [H_B | 0 | 0]  (dnm1 × dn), then to std coords via M_inv
            h_Mbasis = _zeros(dnm1, dn)
            for a in range(dnm1):
                for j in range(nB):
                    h_Mbasis[a][j] = H_B[a][j]
            h_maps[n] = _mm(h_Mbasis, M_inv)
        else:
            h_maps[n] = _zeros(dnm1, dn)

    return SDR(dim_V, dim_H, i_maps, p_maps, h_maps, d_maps)


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 80)
    print("sdr.py  -  TIER-0 strong deformation retract self-test")
    print("=" * 80)

    print("\n--- Heisenberg CE complex (the canonical non-formal example) ---")
    # V^0=<1>, V^1=<a1,a2,a3>, V^2=<a12,a13,a23>, V^3=<a123>
    # d a3 = -a12 ; everything else closed
    dimV = {0: 1, 1: 3, 2: 3, 3: 1}
    dmaps = {
        0: [[0], [0], [0]],                 # V^0 -> V^1
        1: [[0, 0, -1], [0, 0, 0], [0, 0, 0]],   # V^1 -> V^2 (a3 -> -a12)
        2: [[0, 0, 0]],                     # V^2 -> V^3
    }
    sdr = cohomological_sdr(dimV, dmaps)
    T("Heisenberg Betti via SDR = (1,2,2,1)",
      [sdr.dH(n) for n in range(4)] == [1, 2, 2, 1])
    T("Heisenberg SDR satisfies ALL axioms (pi=1, 1-ip=dh+hd, hh=0, hi=0, ph=0)",
      sdr.verify(verbose=True))

    print("\n--- abelian(2) CE complex (formal: H = exterior algebra) ---")
    dimV2 = {0: 1, 1: 2, 2: 1}
    dmaps2 = {0: [[0], [0]], 1: [[0, 0]]}   # all d = 0
    sdr2 = cohomological_sdr(dimV2, dmaps2)
    T("abelian(2) Betti via SDR = (1,2,1)", [sdr2.dH(n) for n in range(3)] == [1, 2, 1])
    T("abelian(2) SDR axioms (d=0 -> h=0, i p = 1)", sdr2.verify())

    print("\n--- acyclic complex 0 -> Q --2--> Q -> 0 (H = 0 over Q) ---")
    dimV3 = {0: 1, 1: 1}
    dmaps3 = {0: [[2]]}
    sdr3 = cohomological_sdr(dimV3, dmaps3)
    T("acyclic: H = 0 in all degrees", [sdr3.dH(n) for n in range(2)] == [0, 0])
    T("acyclic SDR axioms (h must witness contractibility: 1_V = dh+hd)", sdr3.verify(verbose=True))

    print("\n--- a 3-term complex with torsion-free homology ---")
    # 0 -> Q^2 --A--> Q^2 -> 0 with A rank 1 : H^0 = ker(A) dim1, H^1 = coker dim1
    dimV4 = {0: 2, 1: 2}
    dmaps4 = {0: [[1, 0], [0, 0]]}          # rank 1
    sdr4 = cohomological_sdr(dimV4, dmaps4)
    T("rank-1 map: H^0 = 1 (kernel), H^1 = 1 (cokernel)",
      [sdr4.dH(n) for n in range(2)] == [1, 1])
    T("rank-1 SDR axioms", sdr4.verify())

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 80)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  SDR TIER-0 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 80)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
