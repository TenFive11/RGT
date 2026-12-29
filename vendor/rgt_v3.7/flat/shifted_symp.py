#!/usr/bin/env python3
from __future__ import annotations
"""shifted_symp.py - TIER-4 functor: n-shifted symplectic structures (exact, over Q).
=========================================================================
An n-SHIFTED symplectic structure on a graded vector space assigns to graded
Darboux coordinates z_a (cohomological degree = ghost, parity = ghost mod 2) a
constant nondegenerate pairing whose inverse omega^{ab} induces the bracket

    {F,G}  =  sum_{a,b}  omega^{ab} * (d_r F / d z_a) * (d_l G / d z_b),

of cohomological degree -n and parity p = n mod 2.  The left/right graded
derivatives -- and therefore every Koszul sign -- come from the CERTIFIED
bv_core kernel.  Construction enforces, exactly:

  * degree homogeneity:  omega^{ab} != 0  ==>  deg z_a + deg z_b = n,
  * parity coherence:    parity z_a + parity z_b = n (mod 2),
  * the graded skew rule for omega (even bracket: omega^{ab} = -(-1)^{|a||b|} omega^{ba};
    odd bracket: omega^{ab} = -(-1)^{(|a|+1)(|b|+1)} omega^{ba}),
  * nondegeneracy (exact rank over Q via xla).

The self-test then runs the FULL AXIOM BATTERY -- normalization, graded
antisymmetry, graded Leibniz, graded Jacobi, and bracket-degree arithmetic --
on three instances spanning the physics:

  shift 0 :  classical Darboux (q,p)              -> ordinary Poisson bracket
  shift 1 :  T*[1]R^2  (x even deg0, xi odd deg1) -> ODD bracket (Schouten/BV type;
             the Poisson-sigma-model target substrate for aksz.py)
  shift 2 :  g[1] for su(2) with inverse Killing  -> EVEN bracket of degree -2
             (the Chern-Simons target substrate for aksz.py)

Verified rules (p = n mod 2, |F| = parity):
  antisym:  {F,G} = -(-1)^{(|F|+p)(|G|+p)} {G,F}
  Leibniz:  {F,GH} = {F,G}H + (-1)^{(|F|+p)|G|} G {F,H}
  Jacobi:   {F,{G,H}} = {{F,G},H} + (-1)^{(|F|+p)(|G|+p)} {G,{F,H}}

Depends on bv_core (graded ring, Koszul signs), xla (exact rank).
Run `python3 shifted_symp.py`.
"""

from fractions import Fraction
from typing import List, Optional, Sequence

from bv_core import Generator, GradedRing, Poly
import xla


# ---------------------------------------------------------------------------
# exact linear algebra helpers
# ---------------------------------------------------------------------------
def invert_QQ(M: Sequence[Sequence[Fraction]]) -> Optional[List[List[Fraction]]]:
    """Exact inverse over Q by Gauss-Jordan; None if singular."""
    n = len(M)
    A = [[Fraction(M[i][j]) for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)]
         for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] != 0), None)
        if piv is None:
            return None
        A[col], A[piv] = A[piv], A[col]
        s = A[col][col]
        A[col] = [v / s for v in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [A[r][k] - f * A[col][k] for k in range(2 * n)]
    return [row[n:] for row in A]


def ghost_degree(ring: GradedRing, P: Poly) -> Optional[int]:
    """Cohomological (ghost) degree of a homogeneous Poly; None if P = 0."""
    degs = set()
    for m in P.terms:
        d = 0
        for gid, e in m.even_exps:
            d += ring.generators[gid].ghost * e
        for oid in m.odd_ids:
            d += ring.generators[oid].ghost
        degs.add(d)
    if not degs:
        return None
    if len(degs) != 1:
        raise ValueError(f"inhomogeneous degree set {degs}")
    return degs.pop()


# ---------------------------------------------------------------------------
# the shifted Darboux structure
# ---------------------------------------------------------------------------
class ShiftedDarboux:
    """Constant n-shifted symplectic structure in graded Darboux coordinates."""

    def __init__(self, ring: GradedRing, gens: List[Generator],
                 omega_up: Sequence[Sequence], shift: int):
        self.ring = ring
        self.gens = list(gens)
        self.shift = shift
        self.p = shift % 2                       # parity of the bracket
        k = len(gens)
        W = [[Fraction(omega_up[i][j]) for j in range(k)] for i in range(k)]
        # --- degree homogeneity + parity coherence ---
        for a in range(k):
            for b in range(k):
                if W[a][b] != 0:
                    if gens[a].ghost + gens[b].ghost != shift:
                        raise ValueError("omega pairs coordinates of wrong total degree")
                    if (gens[a].parity + gens[b].parity) % 2 != self.p:
                        raise ValueError("omega pairs coordinates of wrong total parity")
        # --- graded skew rule ---
        for a in range(k):
            for b in range(k):
                pa, pb = gens[a].parity, gens[b].parity
                s = (pa * pb) if self.p == 0 else ((pa + 1) * (pb + 1))
                if W[b][a] != -((-1) ** s) * W[a][b]:
                    raise ValueError("omega violates the graded skew rule")
        # --- nondegeneracy (exact) ---
        if xla.rank_QQ(W) != k:
            raise ValueError("omega is degenerate")
        self.W = W

    def bracket(self, F: Poly, G: Poly) -> Poly:
        out = self.ring.zero()
        dF = [F.right_derivative(z) for z in self.gens]
        dG = [G.left_derivative(z) for z in self.gens]
        for a in range(len(self.gens)):
            if dF[a].is_zero():
                continue
            for b in range(len(self.gens)):
                w = self.W[a][b]
                if w == 0 or dG[b].is_zero():
                    continue
                out = out + (dF[a] * dG[b]).scale(w)
        return out


# ---------------------------------------------------------------------------
# axiom battery (the rigor: every sign is CHECKED, not assumed)
# ---------------------------------------------------------------------------
def antisym_ok(S, F, G) -> bool:
    s = (F.parity() + S.p) * (G.parity() + S.p)
    return (S.bracket(F, G) + S.bracket(G, F).scale((-1) ** s)).is_zero()

def leibniz_ok(S, F, G, H) -> bool:
    s = (F.parity() + S.p) * G.parity()
    lhs = S.bracket(F, G * H)
    rhs = S.bracket(F, G) * H + (G * S.bracket(F, H)).scale((-1) ** s)
    return (lhs - rhs).is_zero()

def jacobi_ok(S, F, G, H) -> bool:
    s = (F.parity() + S.p) * (G.parity() + S.p)
    lhs = S.bracket(F, S.bracket(G, H))
    rhs = S.bracket(S.bracket(F, G), H) + S.bracket(G, S.bracket(F, H)).scale((-1) ** s)
    return (lhs - rhs).is_zero()

def degree_ok(S, F, G) -> bool:
    B = S.bracket(F, G)
    if B.is_zero():
        return True
    return ghost_degree(S.ring, B) == ghost_degree(S.ring, F) + ghost_degree(S.ring, G) - S.shift


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("shifted_symp.py  -  TIER-4 shifted symplectic self-test")
    print("=" * 84)

    # ---------------- shift 0 : classical Darboux ----------------
    print("\n--- shift 0: classical (q,p), even Poisson bracket ---")
    r0 = GradedRing()
    q = r0.register(Generator("q", 0, 0, 0, (0,)))
    pp = r0.register(Generator("p", 0, 0, 0, (1,)))
    S0 = ShiftedDarboux(r0, [q, pp], [[0, 1], [-1, 0]], shift=0)
    vq, vp = r0.var(q), r0.var(pp)
    T("{q,p} = 1", (S0.bracket(vq, vp) - r0.one()).is_zero())
    T("{q^2,p} = 2q", (S0.bracket(vq * vq, vp) - vq.scale(2)).is_zero())
    B0 = [vq, vp, vq * vp, vq * vq]
    T("graded antisymmetry (battery)", all(antisym_ok(S0, F, G) for F in B0 for G in B0))
    T("graded Leibniz (battery)", all(leibniz_ok(S0, F, G, H) for F in B0[:2] for G in B0[:3] for H in B0[:3]))
    T("graded Jacobi (battery)", all(jacobi_ok(S0, F, G, H) for F in B0[:3] for G in B0[:3] for H in B0[:3]))
    T("bracket degree = |F|+|G|-0", all(degree_ok(S0, F, G) for F in B0 for G in B0))

    # ---------------- shift 1 : T*[1]R^2, ODD bracket ----------------
    print("\n--- shift 1: T*[1]R^2 (x even deg0, xi odd deg1), ODD bracket ---")
    r1 = GradedRing()
    xs = [r1.register(Generator("x", 0, 0, 0, (i,))) for i in range(2)]
    xis = [r1.register(Generator("xi", 1, 1, 0, (i,))) for i in range(2)]
    gens1 = xs + xis
    W1 = [[0] * 4 for _ in range(4)]
    for i in range(2):
        W1[i][2 + i] = 1       # omega^{x_i xi_i} = 1
        W1[2 + i][i] = -1      # graded skew (odd rule): omega^{xi_i x_i} = -1
    S1 = ShiftedDarboux(r1, gens1, W1, shift=1)
    vx = [r1.var(z) for z in xs]
    vxi = [r1.var(z) for z in xis]
    T("{x_0, xi_0} = 1", (S1.bracket(vx[0], vxi[0]) - r1.one()).is_zero())
    T("{x_0, xi_1} = 0", S1.bracket(vx[0], vxi[1]).is_zero())
    B1 = [vx[0], vxi[0], vx[0] * vxi[1], vxi[0] * vxi[1], vx[0] * vx[1]]
    T("ODD graded antisymmetry (battery)", all(antisym_ok(S1, F, G) for F in B1 for G in B1))
    T("ODD graded Leibniz (battery)", all(leibniz_ok(S1, F, G, H) for F in B1[:3] for G in B1[:3] for H in B1[:3]))
    T("ODD graded Jacobi (battery)", all(jacobi_ok(S1, F, G, H) for F in B1[:4] for G in B1[:4] for H in B1[:4]))
    T("bracket degree = |F|+|G|-1", all(degree_ok(S1, F, G) for F in B1 for G in B1))

    # ---------------- shift 2 : su(2)[1], EVEN bracket of degree -2 ----------------
    print("\n--- shift 2: g[1] for su(2), inverse Killing kappa = -1/2 I, EVEN bracket ---")
    r2 = GradedRing()
    cs = [r2.register(Generator("c", 1, 1, 0, (a,))) for a in range(3)]
    kap = [[Fraction(-1, 2) if a == b else Fraction(0) for b in range(3)] for a in range(3)]
    S2 = ShiftedDarboux(r2, cs, kap, shift=2)
    vc = [r2.var(z) for z in cs]
    T("{c^0, c^0} = -1/2 (symmetric pairing on odd coords)",
      (S2.bracket(vc[0], vc[0]) - r2.one().scale(Fraction(-1, 2))).is_zero())
    B2 = [vc[0], vc[1], vc[0] * vc[1], vc[0] * vc[1] * vc[2]]
    T("EVEN graded antisymmetry (battery)", all(antisym_ok(S2, F, G) for F in B2 for G in B2))
    T("EVEN graded Leibniz (battery)", all(leibniz_ok(S2, F, G, H) for F in B2[:3] for G in B2[:2] for H in B2[:3]))
    T("EVEN graded Jacobi (battery, incl. hand-verified (c0,c1,c0c1))",
      all(jacobi_ok(S2, F, G, H) for F in B2 for G in B2 for H in B2))
    T("bracket degree = |F|+|G|-2", all(degree_ok(S2, F, G) for F in B2 for G in B2))

    # ---------------- teeth ----------------
    print("\n--- teeth: malformed structures are rejected ---")
    try:
        ShiftedDarboux(r0, [q, pp], [[0, 1], [-1, 1]], 0); T("degenerate-direction omega rejected", False)
    except ValueError:
        T("non-skew omega rejected (graded skew rule)", True)
    try:
        ShiftedDarboux(r0, [q, pp], [[0, 0], [0, 0]], 0); T("zero omega rejected", False)
    except ValueError:
        T("degenerate omega rejected (rank check)", True)
    try:
        rr = GradedRing()
        a = rr.register(Generator("x", 0, 0, 0, (0,)))
        b = rr.register(Generator("c", 1, 1, 0, (0,)))
        ShiftedDarboux(rr, [a, b], [[0, 1], [-1, 0]], 0); T("inhomogeneous pairing rejected", False)
    except ValueError:
        T("degree-inhomogeneous pairing rejected", True)
    T("exact inverse helper: invert_QQ(Killing su2) = -1/2 I",
      invert_QQ([[-2, 0, 0], [0, -2, 0], [0, 0, -2]]) == kap)

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  SHIFTED_SYMP TIER-4 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
