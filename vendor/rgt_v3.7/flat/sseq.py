#!/usr/bin/env python3
from __future__ import annotations
"""sseq.py - TIER-2 functor: spectral sequences of filtered complexes.
=========================================================================
The spectral sequence {E_r^{p,q}, d_r} of a filtered cochain complex, computed
exactly over a field by the standard subquotient construction, with convergence
checked against the direct homology of the total complex (computed by cx).

Conventions (decreasing filtration, cohomological):
    C = F^0 C  superseteq  F^1 C  superseteq ... ,   d(F^p) subseteq F^p,
    n = p + q  (total degree),    d_r : E_r^{p,q} -> E_r^{p+r, q-r+1}.

For r >= 0, with Z_{-1}^{p,q} := F^p and B_{-1}^{p,q} := 0:
    Z_r^{p,q} = F^p C^{p+q} cap d^{-1}(F^{p+r} C^{p+q+1})
    B_r^{p,q} = F^p C^{p+q} cap d(F^{p-r} C^{p+q-1})
    E_r^{p,q} = Z_r^{p,q} / ( B_{r-1}^{p,q} + Z_{r-1}^{p+1,q-1} )

Page dimensions are computed with exact linear algebra (xla) via
    dim E_r^{p,q} = rank[ denom | Z_r ]  -  rank[ denom ],
which needs no inclusion assumptions and is always non-negative.  The headline
theorem -- the sequence converges to the associated graded of H^*(total) -- is
verified numerically: sum_{p+q=n} dim E_infinity^{p,q} = dim H^n(total complex).

Input: a filtered complex given by total dimensions, coboundary matrices, and a
filtration level for each basis vector; plus a `double_complex` builder (the
canonical source).  Coefficients over QQ or GF(p).

Depends on xla and cx.  Run `python3 sseq.py`.
"""

from fractions import Fraction
from typing import Dict, List, Optional, Tuple, Union

import xla
import cx as cxmod

Coeff = Union[str, Tuple[str, int]]
Vec = List[object]


class SpectralSequence:
    def __init__(self,
                 total_dim: Dict[int, int],
                 d: Dict[int, List[list]],
                 filt: Dict[int, List[int]],
                 coeff: Coeff = 'QQ',
                 check_filtration: bool = True):
        self.total_dim = dict(total_dim)
        self.d = {n: [list(r) for r in M] for n, M in d.items()}
        self.filt = {n: list(f) for n, f in filt.items()}
        self.coeff = coeff
        # filtration levels present
        levels = [p for f in self.filt.values() for p in f]
        self.pmin = min(levels) if levels else 0
        self.pmax = max(levels) if levels else 0
        self.degrees = sorted(self.total_dim)
        if check_filtration and not self._filtration_compatible():
            raise ValueError("differential does not preserve the filtration (d(F^p) ⊄ F^p)")

    # --- field arithmetic ---
    def _zero(self):
        return 0 if isinstance(self.coeff, tuple) else Fraction(0)
    def _is_field_zero(self, x) -> bool:
        return (x % self.coeff[1] == 0) if isinstance(self.coeff, tuple) else (x == 0)
    def _rank(self, vecs: List[Vec]) -> int:
        if not vecs:
            return 0
        if isinstance(self.coeff, tuple):
            return xla.rank_modp(vecs, self.coeff[1])
        return xla.rank_QQ(vecs)
    def _nullspace(self, A: List[list]) -> List[Vec]:
        if isinstance(self.coeff, tuple):
            return xla.nullspace_modp(A, self.coeff[1])
        return xla.nullspace_QQ(A)

    # --- filtration precondition ---
    def _filtration_compatible(self) -> bool:
        for n, M in self.d.items():
            fn = self.filt.get(n, [])
            fn1 = self.filt.get(n + 1, [])
            for j in range(len(M)):              # target index
                for i in range(len(M[0]) if M else 0):  # source index
                    if not self._is_field_zero(M[j][i]) and fn1[j] < fn[i]:
                        return False             # source filt fn[i] -> target filt fn1[j] < it
        return True

    # --- index sets ---
    def _Fge(self, n: int, p: int) -> List[int]:
        f = self.filt.get(n)
        if f is None:
            return []
        return [i for i in range(self.total_dim.get(n, 0)) if f[i] >= p]

    def _unit_vectors(self, n: int, idxs: List[int]) -> List[Vec]:
        dim = self.total_dim.get(n, 0)
        out = []
        for i in idxs:
            v = [self._zero()] * dim
            v[i] = 1 if isinstance(self.coeff, tuple) else Fraction(1)
            out.append(v)
        return out

    # --- Z_r and B_r as explicit bases of vectors in C^{p+q} ---
    def _Zbasis(self, r: int, p: int, q: int) -> List[Vec]:
        n = p + q
        if r == -1:
            return self._unit_vectors(n, self._Fge(n, p))
        src = self._Fge(n, p)
        if not src:
            return []
        M = self.d.get(n)
        if M is None:
            return self._unit_vectors(n, src)            # dx = 0 always
        rows = [j for j in range(self.total_dim.get(n + 1, 0)) if self.filt[n + 1][j] < p + r]
        if not rows:
            return self._unit_vectors(n, src)            # condition vacuous
        A = [[M[j][i] for i in src] for j in rows]
        dim = self.total_dim[n]
        out = []
        for c in self._nullspace(A):
            v = [self._zero()] * dim
            for k, i in enumerate(src):
                v[i] = c[k]
            out.append(v)
        return out

    def _Bbasis(self, r: int, p: int, q: int) -> List[Vec]:
        n = p + q
        if r == -1:
            return []
        Mp = self.d.get(n - 1)                            # C^{n-1} -> C^n
        if Mp is None:
            return []
        src_prev = self._Fge(n - 1, p - r)
        if not src_prev:
            return []
        dim = self.total_dim[n]
        low = [j for j in range(dim) if self.filt[n][j] < p]
        if not low:                                       # image already inside F^p
            return [[Mp[j][i] for j in range(dim)] for i in src_prev]
        Wlow = [[Mp[lj][i] for i in src_prev] for lj in low]
        out = []
        for a in self._nullspace(Wlow):
            v = []
            for j in range(dim):
                s = self._zero()
                for k, i in enumerate(src_prev):
                    if isinstance(self.coeff, tuple):
                        s = (s + a[k] * Mp[j][i]) % self.coeff[1]
                    else:
                        s = s + a[k] * Mp[j][i]
                v.append(s)
            out.append(v)
        return out

    # --- page dimensions ---
    def dim_E(self, r: int, p: int, q: int) -> int:
        Z = self._Zbasis(r, p, q)
        denom = self._Bbasis(r - 1, p, q) + self._Zbasis(r - 1, p + 1, q - 1)
        return self._rank(denom + Z) - self._rank(denom)

    def page(self, r: int) -> Dict[Tuple[int, int], int]:
        out: Dict[Tuple[int, int], int] = {}
        for n in self.degrees:
            for p in range(self.pmin, self.pmax + 1):
                q = n - p
                dim = self.dim_E(r, p, q)
                if dim:
                    out[(p, q)] = dim
        return out

    def E_infinity(self) -> Dict[Tuple[int, int], int]:
        R = self.pmax - self.pmin + 1
        return self.page(R)

    def stabilization_page(self, rmax: int = 50) -> int:
        """Smallest r with E_r = E_infinity (guards against transient equality,
        where E_r = E_{r+1} can still be followed by a nonzero differential)."""
        R = self.pmax - self.pmin + 1
        target = self.page(R)
        for r in range(R + 1):
            if self.page(r) == target:
                return r
        return R

    # --- convergence (verified against cx) ---
    def total_homology(self) -> Dict[int, int]:
        c = cxmod.Complex(coeff=self.coeff, direction=+1)
        for n, k in self.total_dim.items():
            c.set_module(n, k)
        for n, M in self.d.items():
            c.set_map(n, M)
        return {n: c.homology(n).dim for n in self.degrees}

    def check_convergence(self) -> bool:
        Einf = self.E_infinity()
        H = self.total_homology()
        for n in self.degrees:
            s = sum(v for (p, q), v in Einf.items() if p + q == n)
            if s != H.get(n, 0):
                return False
        return True

    # --- bridge to homotopy transfer: extract a strong deformation retract ---
    def build_sdr(self):
        """Strong deformation retract of the TOTAL complex onto its cohomology
        H = H^*(total), returned as an sdr.SDR with explicit (i, p, h).

        The filtration (e.g. the antighost number of a BV complex) is what
        organizes the spectral sequence and its associated graded; this method
        retracts the total complex onto the genuine cohomology, giving the data
        a homotopy-transfer engine consumes.  By the convergence theorem the
        result satisfies  dim_H[n] = Σ_{p+q=n} dim E_∞^{p,q}.

        Requires rational coefficients (homotopy transfer needs char 0)."""
        if isinstance(self.coeff, tuple):
            raise ValueError("build_sdr requires coeff='QQ' (homotopy transfer needs char 0)")
        import sdr as _sdr
        return _sdr.cohomological_sdr(self.total_dim, self.d)


# =============================================================================
#  Double-complex builder (the canonical source of a spectral sequence)
# =============================================================================
def double_complex(cells: Dict[Tuple[int, int], int],
                   dh: Dict[Tuple[int, int], List[list]],
                   dv: Dict[Tuple[int, int], List[list]],
                   coeff: Coeff = 'QQ') -> SpectralSequence:
    """Total complex + column filtration of a first-quadrant double complex with
    commuting d_h (raises p) and d_v (raises q).  Total differential D = d_h +
    (-1)^p d_v; the builder asserts D^2 = 0."""
    degs = sorted({p + q for (p, q) in cells})
    # block layout per total degree, ordered by p
    blocks: Dict[int, List[Tuple[int, int]]] = {}
    offset: Dict[Tuple[int, int], int] = {}
    total_dim: Dict[int, int] = {}
    filt: Dict[int, List[int]] = {}
    for n in degs:
        bl = sorted([(p, q) for (p, q) in cells if p + q == n and cells[(p, q)] > 0])
        blocks[n] = bl
        off = 0
        fl: List[int] = []
        for (p, q) in bl:
            offset[(p, q)] = off
            off += cells[(p, q)]
            fl += [p] * cells[(p, q)]
        total_dim[n] = off
        filt[n] = fl

    def block(p, q):
        return cells.get((p, q), 0)

    d: Dict[int, List[list]] = {}
    for n in degs:
        rows = total_dim.get(n + 1, 0)
        cols = total_dim.get(n, 0)
        if rows == 0 or cols == 0:
            continue
        M = [[(0 if isinstance(coeff, tuple) else Fraction(0)) for _ in range(cols)] for _ in range(rows)]
        for (p, q) in blocks[n]:
            c0 = offset[(p, q)]
            # d_h : (p,q) -> (p+1,q)
            if (p + 1, q) in offset and (p, q) in dh:
                Mh = dh[(p, q)]
                r0 = offset[(p + 1, q)]
                for a in range(len(Mh)):
                    for b in range(len(Mh[0]) if Mh else 0):
                        M[r0 + a][c0 + b] += Fraction(Mh[a][b]) if not isinstance(coeff, tuple) else (Mh[a][b] % coeff[1])
            # (-1)^p d_v : (p,q) -> (p,q+1)
            if (p, q + 1) in offset and (p, q) in dv:
                Mv = dv[(p, q)]
                r0 = offset[(p, q + 1)]
                sgn = (-1) ** p
                for a in range(len(Mv)):
                    for b in range(len(Mv[0]) if Mv else 0):
                        val = sgn * Mv[a][b]
                        M[r0 + a][c0 + b] += Fraction(val) if not isinstance(coeff, tuple) else (val % coeff[1])
        d[n] = M

    # assert D^2 = 0
    chk = cxmod.Complex(coeff=coeff, direction=+1)
    for n, k in total_dim.items():
        chk.set_module(n, k)
    for n, M in d.items():
        chk.set_map(n, M)
    if not chk.is_complex():
        raise ValueError("double complex has D^2 != 0 (d_h, d_v must commute and square to zero)")

    return SpectralSequence(total_dim, d, filt, coeff=coeff)


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("sseq.py  -  TIER-2 spectral sequence self-test")
    print("=" * 84)

    I = [[1]]   # 1x1 identity block

    # ---- DC2: 2x2 grid, all R, zero differentials -> H = (1,2,1), SS degenerates ----
    print("\n--- double complex with zero differentials (T^2-shaped, H=(1,2,1)) ---")
    cells = {(0, 0): 1, (1, 0): 1, (0, 1): 1, (1, 1): 1}
    ss = double_complex(cells, {}, {})
    T("E_0 = associated graded: total dims (1,2,1)",
      ss.total_homology() == {0: 1, 1: 2, 2: 1})
    T("converges: sum E_inf = H(total) = (1,2,1)", ss.check_convergence())
    T("E_1 page has 4 cells of dim 1 (vertical cohomology = full, d_v=0)",
      ss.page(1) == {(0, 0): 1, (1, 0): 1, (0, 1): 1, (1, 1): 1})

    # ---- DC4: two columns, d_v = 0, d_h = id -> E_1 != 0, d_1 != 0, E_2 = E_inf = 0 ----
    print("\n--- double complex with nonzero d_1 (d_v=0, d_h=id) : E_1 != 0, converges to 0 ---")
    dh = {(0, 0): I, (0, 1): I}     # d_h : column 0 -> column 1, identity
    ss2 = double_complex(cells, dh, {})
    T("total complex is acyclic: H = 0", all(v == 0 for v in ss2.total_homology().values()))
    T("E_1 is nonzero: four 1-dim cells (vertical cohomology)",
      ss2.page(1) == {(0, 0): 1, (1, 0): 1, (0, 1): 1, (1, 1): 1})
    T("E_2 = 0 : the nonzero d_1 (= d_h) kills everything", ss2.page(2) == {})
    T("converges: sum E_inf = H(total) = 0", ss2.check_convergence())
    T("stabilizes at page 2 (E_2 = E_inf)", ss2.stabilization_page() == 2)

    # ---- DC1: commuting square d_h = d_v = id -> acyclic, E_1 = 0 already ----
    print("\n--- commuting square d_h = d_v = id (acyclic, collapses at E_1) ---")
    ss3 = double_complex(cells, {(0, 0): I, (0, 1): I}, {(0, 0): I, (1, 0): I})
    T("acyclic: H(total) = 0", all(v == 0 for v in ss3.total_homology().values()))
    T("converges: sum E_inf = 0", ss3.check_convergence())
    T("E_1 = 0 (vertical differentials are isomorphisms)", ss3.page(1) == {})

    # ---- trivial filtration: SS collapses at E_1 = H(complex) ----
    print("\n--- trivial filtration (one column) : E_1 = E_inf = H(complex) ---")
    # the RP^2 cochain-ish complex 0->R--x2-->R->0 placed in one filtration level
    td = {0: 1, 1: 1}
    dd = {0: [[2]]}
    ft = {0: [0], 1: [0]}
    sst = SpectralSequence(td, dd, ft, coeff='QQ')
    T("trivial filtration converges to H (dim 0,0 over Q: x2 invertible)", sst.check_convergence())
    T("trivial filtration: H = 0 over Q", sst.total_homology() == {0: 0, 1: 0})
    # same over GF(2): x2 == 0, so H = (1,1)
    sst2 = SpectralSequence(td, {0: [[2]]}, ft, coeff=('GF', 2))
    T("trivial filtration over GF(2): H = (1,1) and SS converges to it",
      sst2.total_homology() == {0: 1, 1: 1} and sst2.check_convergence())

    # ---- filtration precondition (teeth) ----
    print("\n--- filtration precondition ---")
    try:
        # d raises filtration: source filt 0 -> target filt 1, violates d(F^0) ⊆ F^0? 
        # F^0 = everything, so that's fine; build a genuine violation: source filt 1 -> target filt 0
        SpectralSequence({0: 1, 1: 1}, {0: [[1]]}, {0: [1], 1: [0]}, coeff='QQ')
        T("rejects a filtration-violating differential", False)
    except ValueError:
        T("rejects a filtration-violating differential", True)

    # ---- build_sdr: bridge the spectral sequence to homotopy transfer ----
    print("\n--- build_sdr: extract an SDR from the filtered total complex ---")
    ss_dc = double_complex({(0, 0): 1, (1, 0): 1, (0, 1): 1, (1, 1): 1}, {}, {})
    sdr_dc = ss_dc.build_sdr()
    T("build_sdr: the extracted SDR satisfies all axioms", sdr_dc.verify())
    Einf = ss_dc.E_infinity()
    conv = all(sdr_dc.dH(n) == sum(v for (p, q), v in Einf.items() if p + q == n)
               for n in ss_dc.degrees)
    T("build_sdr: dim_H = Σ E_∞^{p,q} (spectral sequence convergence)", conv)
    # acyclic double complex -> SDR is a contraction onto 0
    ss_ac = double_complex({(0, 0): 1, (1, 0): 1, (0, 1): 1, (1, 1): 1},
                           {(0, 0): [[1]], (0, 1): [[1]]}, {})
    sdr_ac = ss_ac.build_sdr()
    T("build_sdr (acyclic): H = 0 and the homotopy contracts the complex",
      sdr_ac.verify() and all(sdr_ac.dH(n) == 0 for n in ss_ac.degrees))

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  SSEQ TIER-2 ENGINE CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
