#!/usr/bin/env python3
from __future__ import annotations
"""symp.py - TIER-0 substrate: exact symplectic linear algebra over Q.
=========================================================================
The symplectic substrate for Hamiltonian mechanics, the 3-body problem's
phase-space geometry, KAM theory, and the AKSZ sigma-model formalism.

A symplectic form on R^{2n} is a non-degenerate skew-symmetric bilinear
form ω : R^{2n} x R^{2n} -> R.  This kernel provides, all exact over Q:

    standard_form(n)      the standard J = [[0,I_n],[-I_n,0]]
    darboux(M)            Darboux basis for any symplectic form M:
                          returns 2n vectors (e_0,f_0,...,e_{n-1},f_{n-1})
                          with ω(e_i,f_j)=δ_{ij}, ω(e_i,e_j)=ω(f_i,f_j)=0
    is_symplectic(M, J)   Sp(2n,Q) membership check: M^T J M = J
    lagrangian_dim(L, ω)  verify L is isotropic (dim n, ω|_L = 0)
    PhaseSpace(n)         polynomial Poisson algebra R[q_0..p_{n-1}] via gring
                          with canonical brackets {q_i,p_j}=δ_{ij}

Connection to the 3-body problem: the Newtonian Hamiltonian
    H = Σ p_i²/2m_i  -  G Σ_{i<j} m_i m_j / |q_i - q_j|
lives on a 18-dimensional phase space (3 bodies × (R³_q × R³_p)) with
symplectic form Σ dq_i^a ∧ dp_i^a.  The PhaseSpace kernel provides the
POLYNOMIAL sector of this algebra (conserved quantities, integrability
analysis, Poincaré section structure).  The gravitational 1/|r| potential
is not polynomial, which is precisely where the mathematical hardness of
the 3-body problem lives: it introduces singularities, requires KAM theory
for the near-integrable regime, and Poincaré's theorem shows NO new analytic
first integral beyond H, P_total, L_total can exist for generic masses.

Depends on xla, gring.  Run `python3 symp.py`.
"""

from fractions import Fraction
from typing import List, Optional, Tuple

import xla
from gring import GradedAlgebra, GradedDerivation, QQ


# ---------------------------------------------------------------------------
# Matrix helpers (over Fraction)
# ---------------------------------------------------------------------------
def _F(x) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(x)

def _fmat(M) -> List[List[Fraction]]:
    return [[_F(M[i][j]) for j in range(len(M[i]))] for i in range(len(M))]

def _matmul(A, B) -> List[List[Fraction]]:
    m, k, n = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(n)] for i in range(m)]

def _matT(M) -> List[List[Fraction]]:
    if not M: return []
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]

def _mat_eq(A, B) -> bool:
    if len(A) != len(B) or (A and len(A[0]) != len(B[0])): return False
    return all(A[i][j] == B[i][j] for i in range(len(A)) for j in range(len(A[0])))

def _zero_mat(m, n) -> List[List[Fraction]]:
    return [[Fraction(0)] * n for _ in range(m)]

def _eye(n) -> List[List[Fraction]]:
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


# ---------------------------------------------------------------------------
# Symplectic forms
# ---------------------------------------------------------------------------
def standard_form(n: int) -> List[List[Fraction]]:
    """Standard symplectic form J = [[0,I_n],[-I_n,0]] on R^{2n}."""
    J = _zero_mat(2 * n, 2 * n)
    for i in range(n):
        J[i][n + i] = Fraction(1)
        J[n + i][i] = Fraction(-1)
    return J

def interleaved_form(n: int) -> List[List[Fraction]]:
    """Interleaved form: block-diag of [[0,1],[-1,0]] × n."""
    J = _zero_mat(2 * n, 2 * n)
    for i in range(n):
        J[2 * i][2 * i + 1] = Fraction(1)
        J[2 * i + 1][2 * i] = Fraction(-1)
    return J

def is_skewsym(M) -> bool:
    M = _fmat(M); n = len(M)
    return all(M[i][j] == -M[j][i] for i in range(n) for j in range(n))

def is_nondegenerate(M) -> bool:
    return xla.rank_QQ(_fmat(M)) == len(M)

def omega(M, v, w) -> Fraction:
    """Evaluate the symplectic form M at vectors v, w: v^T M w."""
    M, v, w = _fmat(M), [_F(x) for x in v], [_F(x) for x in w]
    n = len(M)
    return sum(v[i] * M[i][j] * w[j] for i in range(n) for j in range(n))


# ---------------------------------------------------------------------------
# Darboux algorithm (exact over Q)
# ---------------------------------------------------------------------------
def darboux(M) -> List[List[Fraction]]:
    """Find a Darboux (symplectic) basis for the symplectic form M.

    Returns a list of 2n vectors [e_0, f_0, e_1, f_1, ..., e_{n-1}, f_{n-1}]
    such that ω(e_i, f_j) = δ_{ij} and all other pairings vanish.
    Equivalently, P^T M P = J_interleaved where P has these as columns.
    """
    M = _fmat(M)
    N = len(M)

    def _recurse(M_cur, B):
        # M_cur: 2k×2k symplectic form; B: N×2k map from cur coords to full space.
        N2 = len(M_cur)
        if N2 == 0:
            return []
        # e_1 = first standard basis vector in current coords
        # Find f_1: M_cur[0,k] != 0 for some k; set f_1 = e_k / M_cur[0,k]
        row0 = M_cur[0]
        k_idx = next(j for j in range(N2) if row0[j] != Fraction(0))
        scale = Fraction(1) / row0[k_idx]
        # Map to full space: e1_full = B * e_0, f1_full = B * (scale * e_{k_idx})
        e1_full = [B[i][0] for i in range(len(B))]
        f1_full = [B[i][k_idx] * scale for i in range(len(B))]
        # Symplectic complement: nullspace of [M_cur[0,:]; M_cur[k_idx,:]]
        cond = [list(M_cur[0]), list(M_cur[k_idx])]
        ns = xla.nullspace_QQ(cond)    # each ns[j] has length N2
        if not ns:
            return [e1_full, f1_full]
        # B_V: N×(N2-2), columns = B * ns[j]
        B_V = [[sum(B[i][l] * ns[j][l] for l in range(N2)) for j in range(len(ns))]
               for i in range(len(B))]
        # M_V = B_V^T M_cur B_V  (restriction)
        B_V_T = _matT(B_V)
        B_V_pure = [[ns[j][i] for j in range(len(ns))] for i in range(N2)]
        M_V = _matmul(_matmul(_matT(B_V_pure), M_cur), B_V_pure)
        inner = _recurse(M_V, B_V)
        return [e1_full, f1_full] + inner

    return _recurse(M, _eye(N))


def darboux_verify(M, basis_vecs) -> bool:
    """Check that the returned Darboux basis satisfies P^T M P = J_interleaved."""
    n = len(basis_vecs) // 2
    M = _fmat(M)
    P = [[basis_vecs[j][i] for j in range(2 * n)] for i in range(2 * n)]
    PTMP = _matmul(_matmul(_matT(P), M), P)
    return _mat_eq(PTMP, interleaved_form(n))


def is_symplectic(M, J) -> bool:
    """Check M ∈ Sp(2n): M^T J M = J."""
    M, J = _fmat(M), _fmat(J)
    return _mat_eq(_matmul(_matmul(_matT(M), J), M), J)


# ---------------------------------------------------------------------------
# Lagrangian subspaces
# ---------------------------------------------------------------------------
def is_lagrangian(L_cols: List[List[Fraction]], omega_mat) -> bool:
    """True if span(L_cols) is Lagrangian: isotropic and dim n (half the symplectic dim)."""
    n_full = len(omega_mat) // 2
    if len(L_cols) != n_full:
        return False
    for i in range(n_full):
        for j in range(n_full):
            if omega(_fmat(omega_mat), L_cols[i], L_cols[j]) != Fraction(0):
                return False
    return True


# ---------------------------------------------------------------------------
# Phase space: polynomial Poisson algebra (via gring)
# ---------------------------------------------------------------------------
class PhaseSpace:
    """Polynomial Poisson algebra R[q_0,...,q_{n-1}, p_0,...,p_{n-1}] with
    canonical brackets  {q_i, p_j} = δ_{ij},  {q_i, q_j} = {p_i, p_j} = 0.

    All operations are exact over Q via gring.  The Poisson bracket is
    {f, g} = Σ_i ( ∂f/∂q_i · ∂g/∂p_i  -  ∂f/∂p_i · ∂g/∂q_i ).

    This gives the POLYNOMIAL sector of the 3-body phase space; the full
    gravitational Hamiltonian H = T - G Σ m_i m_j/|r_{ij}| is not polynomial
    (1/|r| singularities) and requires KAM/regularization beyond this kernel.
    """

    def __init__(self, n: int):
        self.n = n
        self.alg = GradedAlgebra(QQ, n_deg=1)
        self.q_gen = [self.alg.register(f"q{i}", parity=0, degree=(0,), index=(i,))
                      for i in range(n)]
        self.p_gen = [self.alg.register(f"p{i}", parity=0, degree=(0,), index=(n + i,))
                      for i in range(n)]
        one = self.alg.one()
        self._dq = [GradedDerivation(self.alg, {self.q_gen[i].gid: one}, parity=0)
                    for i in range(n)]
        self._dp = [GradedDerivation(self.alg, {self.p_gen[i].gid: one}, parity=0)
                    for i in range(n)]

    def Q(self, i): return self.alg.var(self.q_gen[i])
    def P(self, i): return self.alg.var(self.p_gen[i])
    def one(self): return self.alg.one()
    def zero(self): return self.alg.zero()

    def poisson(self, f, g):
        """{f, g} = Σ_i (∂f/∂q_i · ∂g/∂p_i  -  ∂f/∂p_i · ∂g/∂q_i)."""
        out = self.alg.zero()
        for i in range(self.n):
            out = (out
                   + self._dq[i].apply(f) * self._dp[i].apply(g)
                   - self._dp[i].apply(f) * self._dq[i].apply(g))
        return out


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    from fractions import Fraction as F
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 80)
    print("symp.py  -  TIER-0 symplectic linear algebra self-test")
    print("=" * 80)

    print("\n--- standard form J ---")
    J2 = standard_form(2)
    T("J is skew-symmetric",                       is_skewsym(J2))
    T("J is non-degenerate",                        is_nondegenerate(J2))
    J2m = _matmul(J2, J2)
    T("J^2 = -I",  _mat_eq(J2m, [[-F(1),0,0,0],[0,-F(1),0,0],[0,0,-F(1),0],[0,0,0,-F(1)]]))

    print("\n--- Darboux algorithm ---")
    J1 = standard_form(1)
    b1 = darboux(J1)
    T("darboux(J_{n=1}): P^T J P = J_interleaved", darboux_verify(J1, b1))
    J2_std = standard_form(2)
    b2 = darboux(J2_std)
    T("darboux(J_{n=2}): P^T J P = J_interleaved", darboux_verify(J2_std, b2))
    # Non-trivial: M = A^T J A for a random rational A in Sp(4,Q)
    # A = [[1,1,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]] (shear, Sp since det=1)
    A = _fmat([[1,1,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
    M_nontrivial = _matmul(_matmul(_matT(A), J2_std), A)
    T("M = A^T J A is skew-symmetric",              is_skewsym(M_nontrivial))
    bn = darboux(M_nontrivial)
    T("darboux(A^T J A): P^T M P = J_interleaved",  darboux_verify(M_nontrivial, bn))

    print("\n--- Sp(2n) membership ---")
    # Upper triangular [[1,a],[0,1]] is symplectic with standard J_1 for any a
    J1 = standard_form(1)
    M_sp = _fmat([[1, F(3)], [0, 1]])
    T("upper-triangular symplectic matrix in Sp(2,Q)", is_symplectic(M_sp, J1))
    M_not_sp = _fmat([[1, 1], [1, 0]])           # det = -1 ≠ 1
    T("matrix with det=-1 is NOT symplectic",      not is_symplectic(M_not_sp, J1))
    # A correct Sp(4,Q) element: shear q0 -> q0 + p0 (M = I + e_0 e_2^T)
    A_sp = _fmat([[1,0,1,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
    T("A_sp = (q0 -> q0+p0 shear) in Sp(4,Q)",    is_symplectic(A_sp, J2_std))

    print("\n--- Lagrangian subspace ---")
    # In (R^4, J_std): the q-plane span{e_0,e_1} is Lagrangian
    # L_cols = [e_0, e_1]  (2 vectors of length 4)
    e0_4 = [F(1),F(0),F(0),F(0)]
    e1_4 = [F(0),F(1),F(0),F(0)]
    e2_4 = [F(0),F(0),F(1),F(0)]
    T("q-plane {e_0,e_1} is Lagrangian in (R^4, J_std)", is_lagrangian([e0_4, e1_4], J2_std))
    # The symplectic plane {e_0,e_2} (a q-p pair) is NOT Lagrangian: ω(e_0,e_2)=1≠0
    T("symplectic plane {e_0,e_2} is NOT Lagrangian", not is_lagrangian([e0_4, e2_4], J2_std))

    print("\n--- phase space & Poisson bracket ---")
    ps = PhaseSpace(2)
    Q0, Q1 = ps.Q(0), ps.Q(1)
    P0, P1 = ps.P(0), ps.P(1)
    one = ps.one()
    T("{Q_0, P_0} = 1",   ps.poisson(Q0, P0) == one)
    T("{Q_1, P_1} = 1",   ps.poisson(Q1, P1) == one)
    T("{Q_0, P_1} = 0",   ps.poisson(Q0, P1).is_zero())
    T("{Q_i, Q_j} = 0",   ps.poisson(Q0, Q1).is_zero())
    T("{P_i, P_j} = 0",   ps.poisson(P0, P1).is_zero())
    # Harmonic oscillator H = (P0^2 + Q0^2) / 2
    half = Fraction(1, 2)
    H = (P0 * P0 + Q0 * Q0).scale(half)
    T("{H, H} = 0  (auto-antisymmetry)", ps.poisson(H, H).is_zero())
    T("{H, Q0} = -P0  (Hamilton: dq/dt = ∂H/∂p)", ps.poisson(H, Q0) == P0.scale(-1))
    T("{H, P0} =  Q0  (Hamilton: dp/dt = -∂H/∂q)", ps.poisson(H, P0) == Q0)
    # Angular momentum L = Q0 P1 - Q1 P0 conserved by free Hamiltonian H_free
    H_free = (P0 * P0 + P1 * P1).scale(half)
    L = Q0 * P1 - Q1 * P0
    T("{H_free, L} = 0  (angular momentum conserved)", ps.poisson(H_free, L).is_zero())
    # Jacobi identity: {{f,g},h} + {{g,h},f} + {{h,f},g} = 0
    f, g, h = Q0 * P1, P0 * Q1, Q0 * Q1
    jacobi = (ps.poisson(ps.poisson(f, g), h)
              + ps.poisson(ps.poisson(g, h), f)
              + ps.poisson(ps.poisson(h, f), g))
    T("Jacobi identity on sample polynomials", jacobi.is_zero())

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 80)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  SYMP TIER-0 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 80)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
