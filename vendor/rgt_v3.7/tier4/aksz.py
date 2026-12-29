#!/usr/bin/env python3
from __future__ import annotations
"""aksz.py - TIER-4 functor: AKSZ targets and Q-manifolds (exact, over Q).
=========================================================================
THE Q MAIN THEORY.  A Q-manifold is a graded manifold with a degree +1 odd
vector field Q satisfying Q^2 = 0.  On an n-shifted symplectic target the
AKSZ data is a Hamiltonian Theta of degree n+1 with

    CLASSICAL MASTER EQUATION      {Theta, Theta} = 0
    <=>   Q := {Theta, . }  obeys  Q^2 = 0   (a cohomological vector field)
    <=>   an integrability structure (Jacobi) on the underlying data.

This module realizes the two canonical AKSZ targets EXACTLY (finite-dim,
rational, deterministic), with every bracket sign supplied by the certified
bv_core kernel through shifted_symp.ShiftedDarboux:

  POISSON SIGMA MODEL target  T*[1]g*  (1-shifted):
      coords x^i (deg 0, even), xi_i (deg 1, odd);  Theta = 1/2 pi^{jk}(x) xi_j xi_k
      with the Lie-Poisson bivector pi^{jk} = f^[j][k][l] x_l.
      {Theta,Theta} = 0  <=>  Schouten [pi,pi] = 0  <=>  JACOBI for g.
      Oracle: Q(x^i) = pi^{ij} xi_j reproduces the Lie-Poisson structure.

  CHERN-SIMONS target  g[1]  (2-shifted, pairing = inverse Killing kappa):
      coords c^a (deg 1, odd);  Theta = -(1/6) f_{abc} c^a c^b c^c,
      f_{abc} = K([e_a,e_b], e_c).
      THEOREM (verified here for su(2) AND sl(3,R)):  with this Theta,
          Q(c^e) = -(1/2) f^[b][c][e] c^b c^c   --  EXACTLY the
      Chevalley-Eilenberg differential.  Q^2 = 0 <=> Jacobi + K-invariance.

  TEETH: a totally antisymmetric 3-tensor in dim 5 that is hand-verified
      NON-Jacobi (F = e^{012}+e^{034}+e^{123}, J(e0,e1,e2) = -e4) gives
      Q^2 != 0 and {Theta,Theta} != 0: the master equation has content.

  AKSZ DEGREE BOOKKEEPING: a d-dim source T[1]Sigma transgresses an n-shifted
      target to an (n-d)-shifted mapping space; BV (= -1-shifted) forces
      d = n+1: PSM (n=1, d=2), CS (n=2, d=3).  The infinite-dimensional
      mapping-space transgression itself is out of exact finite scope --
      honestly so; its jet-space realization for Yang-Mills, (S,S)=0, is the
      certified content of bv_core/bv_verify.

Depends on shifted_symp (hence bv_core), lie.  Run `python3 aksz.py`.
"""

from fractions import Fraction
from typing import List

from bv_core import Generator, GradedRing, Poly
from shifted_symp import ShiftedDarboux, invert_QQ, ghost_degree
from lie import LieAlgebra, su2, A2_sl3R


# ---------------------------------------------------------------------------
# Q-manifold: shifted symplectic target + Hamiltonian Theta
# ---------------------------------------------------------------------------
class QManifold:
    def __init__(self, ring: GradedRing, structure: ShiftedDarboux, theta: Poly):
        self.ring = ring
        self.S = structure
        self.theta = theta

    def Q(self, F: Poly) -> Poly:
        """The homological vector field Q = {Theta, .}."""
        return self.S.bracket(self.theta, F)

    def master(self) -> Poly:
        """The classical master expression {Theta, Theta}."""
        return self.S.bracket(self.theta, self.theta)

    def q_squared_residuals(self) -> List[Poly]:
        return [self.Q(self.Q(self.ring.var(z))) for z in self.S.gens]

    def is_Q_manifold(self) -> bool:
        return all(r.is_zero() for r in self.q_squared_residuals())


# ---------------------------------------------------------------------------
# Target 1: Poisson sigma model  T*[1]g*  (1-shifted)
# ---------------------------------------------------------------------------
def psm_target(g: LieAlgebra):
    """T*[1]R^dim with the Lie-Poisson Theta = 1/2 f^[j][k][l] x_l xi_j xi_k."""
    d = g.dim
    ring = GradedRing()
    xs = [ring.register(Generator("x", 0, 0, 0, (i,))) for i in range(d)]
    xis = [ring.register(Generator("xi", 1, 1, 0, (i,))) for i in range(d)]
    W = [[0] * (2 * d) for _ in range(2 * d)]
    for i in range(d):
        W[i][d + i] = 1
        W[d + i][i] = -1
    S = ShiftedDarboux(ring, xs + xis, W, shift=1)
    vx = [ring.var(z) for z in xs]
    vxi = [ring.var(z) for z in xis]
    theta = ring.zero()
    for j in range(d):
        for k in range(d):
            for l in range(d):
                c = g.f[j][k][l]
                if c:
                    theta = theta + (vx[l] * vxi[j] * vxi[k]).scale(Fraction(c, 2))
    return QManifold(ring, S, theta), vx, vxi


def psm_constant(pi_const):
    """T*[1]R^d with a CONSTANT bivector (always Jacobi => always a Q-manifold)."""
    d = len(pi_const)
    ring = GradedRing()
    xs = [ring.register(Generator("x", 0, 0, 0, (i,))) for i in range(d)]
    xis = [ring.register(Generator("xi", 1, 1, 0, (i,))) for i in range(d)]
    W = [[0] * (2 * d) for _ in range(2 * d)]
    for i in range(d):
        W[i][d + i] = 1
        W[d + i][i] = -1
    S = ShiftedDarboux(ring, xs + xis, W, shift=1)
    vxi = [ring.var(z) for z in xis]
    theta = ring.zero()
    for j in range(d):
        for k in range(d):
            if pi_const[j][k]:
                theta = theta + (vxi[j] * vxi[k]).scale(Fraction(pi_const[j][k], 2))
    return QManifold(ring, S, theta)


# ---------------------------------------------------------------------------
# Target 2: Chern-Simons  g[1]  (2-shifted, inverse-Killing pairing)
# ---------------------------------------------------------------------------
def cs_target(g: LieAlgebra):
    """g[1] with kappa = K^{-1} and Theta = -(1/6) f_{abc} c^a c^b c^c."""
    d = g.dim
    K = [[Fraction(v) for v in row] for row in g.killing_form()]
    kappa = invert_QQ(K)
    if kappa is None:
        raise ValueError("Killing form degenerate: CS target needs semisimple g")
    ring = GradedRing()
    cs = [ring.register(Generator("c", 1, 1, 0, (a,))) for a in range(d)]
    S = ShiftedDarboux(ring, cs, kappa, shift=2)
    vc = [ring.var(z) for z in cs]
    theta = ring.zero()
    for a in range(d):
        for b in range(d):
            for c in range(d):
                # f_{abc} = K([e_a,e_b], e_c)
                fl = sum(Fraction(g.f[a][b][e]) * K[e][c] for e in range(d))
                if fl:
                    theta = theta + (vc[a] * vc[b] * vc[c]).scale(Fraction(-1, 6) * fl)
    return QManifold(ring, S, theta), vc, kappa, K


def cs_odd_tensor(dim: int, triples):
    """g[1]-style odd ring with kappa = -1/2 I and Theta = sum of given c-triples.
    Used for the NON-Jacobi teeth fixture."""
    ring = GradedRing()
    cs = [ring.register(Generator("c", 1, 1, 0, (a,))) for a in range(dim)]
    kappa = [[Fraction(-1, 2) if a == b else Fraction(0) for b in range(dim)] for a in range(dim)]
    S = ShiftedDarboux(ring, cs, kappa, shift=2)
    vc = [ring.var(z) for z in cs]
    theta = ring.zero()
    for (a, b, c) in triples:
        theta = theta + vc[a] * vc[b] * vc[c]
    return QManifold(ring, S, theta), vc


# ---------------------------------------------------------------------------
# AKSZ degree bookkeeping
# ---------------------------------------------------------------------------
def aksz_shift(target_shift: int, source_dim: int) -> int:
    """Maps(T[1]Sigma_d, target_n) carries an (n - d)-shifted structure."""
    return target_shift - source_dim

def bv_source_dim(target_shift: int) -> int:
    """BV mapping space (shift -1) forces source dimension d = n + 1."""
    return target_shift + 1


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("aksz.py  -  TIER-4 AKSZ / Q-manifold self-test")
    print("=" * 84)

    # ---------------- PSM on su(2) ----------------
    print("\n--- Poisson sigma model target T*[1]su(2)* (1-shifted) ---")
    g = su2()
    M, vx, vxi = psm_target(g)
    T("*** classical master equation {Theta,Theta} = 0  (<=> su(2) Jacobi) ***",
      M.master().is_zero())
    T("Q^2 = 0 on ALL generators (Q-manifold)", M.is_Q_manifold())
    oracle = True
    for i in range(3):
        expect = M.ring.zero()
        for j in range(3):
            for l in range(3):
                if g.f[i][j][l]:
                    expect = expect + (vx[l] * vxi[j]).scale(g.f[i][j][l])
        oracle = oracle and (M.Q(vx[i]) - expect).is_zero()
    T("ORACLE: Q(x^i) = pi^{ij} xi_j reproduces the Lie-Poisson bivector", oracle)
    T("Theta has degree 2 = shift+1 (AKSZ Hamiltonian degree)",
      ghost_degree(M.ring, M.theta) == 2)
    T("Q raises degree by +1", ghost_degree(M.ring, M.Q(vx[0])) == 1)
    # Q is an odd derivation: Q(FG) = Q(F)G + (-1)^{|F|} F Q(G)
    F, G = vx[0] * vxi[1], vx[2]
    T("Q is an odd derivation (graded Leibniz, computed)",
      (M.Q(F * G) - (M.Q(F) * G + (F * M.Q(G)).scale((-1) ** F.parity()))).is_zero())

    print("\n--- constant bivector: every constant pi is Poisson ---")
    Mc = psm_constant([[0, 1, 0], [-1, 0, 0], [0, 0, 0]])
    T("constant pi: {Theta,Theta} = 0 and Q^2 = 0",
      Mc.master().is_zero() and Mc.is_Q_manifold())

    print("\n--- TEETH: tampered bivector pi' = pi + x_0 d_0^d_1 breaks Jacobi ---")
    Mt = QManifold(M.ring, M.S, M.theta + vx[0] * vxi[0] * vxi[1])
    T("{Theta',Theta'} != 0 (Schouten [pi',pi'] != 0, hand-checked = x_1 sector)",
      not Mt.master().is_zero())
    T("Q'^2 != 0 on some generator", not Mt.is_Q_manifold())

    # ---------------- CS on su(2) ----------------
    print("\n--- Chern-Simons target su(2)[1] (2-shifted, kappa = K^{-1}) ---")
    Mcs, vc, kappa, K = cs_target(g)
    T("Killing inverse exact: K kappa = I",
      all(sum(K[a][e] * kappa[e][b] for e in range(3)) == (1 if a == b else 0)
          for a in range(3) for b in range(3)))
    ce_ok = True
    for e in range(3):
        expect = Mcs.ring.zero()
        for b in range(3):
            for c in range(3):
                if g.f[b][c][e]:
                    expect = expect + (vc[b] * vc[c]).scale(Fraction(-g.f[b][c][e], 2))
        ce_ok = ce_ok and (Mcs.Q(vc[e]) - expect).is_zero()
    T("*** THEOREM: Q(c^e) = -(1/2) f^[b][c][e] c^b c^c = CHEVALLEY-EILENBERG d ***", ce_ok)
    T("{Theta,Theta} = 0 (su(2) Jacobi + Killing invariance)", Mcs.master().is_zero())
    T("Q^2 = 0 on all c^a (CE differential squares to zero)", Mcs.is_Q_manifold())

    # ---------------- CS on sl(3,R): the 8-dimensional stress test ----------------
    print("\n--- Chern-Simons target sl(3,R)[1]: 8 generators, non-scalar Killing ---")
    g8 = A2_sl3R()
    M8, vc8, kappa8, K8 = cs_target(g8)
    ce8 = True
    for e in range(8):
        expect = M8.ring.zero()
        for b in range(8):
            for c in range(8):
                if g8.f[b][c][e]:
                    expect = expect + (vc8[b] * vc8[c]).scale(Fraction(-g8.f[b][c][e], 2))
        ce8 = ce8 and (M8.Q(vc8[e]) - expect).is_zero()
    T("sl(3,R): Q(c^e) = CE differential for ALL 8 generators", ce8)
    T("sl(3,R): {Theta,Theta} = 0", M8.master().is_zero())
    T("sl(3,R): Q^2 = 0 on all 8 generators", M8.is_Q_manifold())

    # ---------------- CS teeth: non-Jacobi totally antisymmetric tensor ----------------
    print("\n--- TEETH: dim-5 tensor F = e^{012}+e^{034}+e^{123} is NOT Jacobi ---")
    Mbad, _ = cs_odd_tensor(5, [(0, 1, 2), (0, 3, 4), (1, 2, 3)])
    T("hand-verified J(e0,e1,e2) = -e4 != 0  =>  Q^2 != 0", not Mbad.is_Q_manifold())
    T("and {Theta,Theta} != 0 (master equation has content)", not Mbad.master().is_zero())

    # ---------------- AKSZ degree bookkeeping ----------------
    print("\n--- AKSZ transgression bookkeeping ---")
    T("PSM: 1-shifted target, 2d source  ->  (-1)-shifted (BV) mapping space",
      aksz_shift(1, 2) == -1 and bv_source_dim(1) == 2)
    T("CS:  2-shifted target, 3d source  ->  (-1)-shifted (BV) mapping space",
      aksz_shift(2, 3) == -1 and bv_source_dim(2) == 3)

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  AKSZ TIER-4 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
