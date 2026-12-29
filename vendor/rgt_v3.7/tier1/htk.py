#!/usr/bin/env python3
from __future__ import annotations
"""htk.py - TIER-1 Homotopy Transfer Kernel (A∞), CORRECT and TESTED.
=========================================================================
Transfers the A∞ structure of a dg-algebra (V, d, ·) onto its cohomology H via
the Homological Perturbation Lemma / Merkulov's recursion.  Given a strong
deformation retract (i, p, h) and the product μ = m_2^V, the minimal A∞ model
{m_k} on H is

        λ_1 = i
        λ_n = - h ∘ Σ_{k=1}^{n-1} ± μ(λ_k ⊗ λ_{n-k})       (n ≥ 2)
        m_n =   p ∘ Σ_{k=1}^{n-1} ± μ(λ_k ⊗ λ_{n-k})       (n ≥ 2),  m_1 = 0,

where ± is the Koszul sign (-1)^{(1-(n-k))·(deg x_1+...+deg x_k)} coming from the
graded tensor product of the maps λ_k (degree 1-k) and λ_{n-k} (degree 1-(n-k)).

WHY THE -h MATTERS (the peer code omitted it): with a trivial SDR (h=0) every
arity ≥ 2 term vanishes, so neither the sign nor the -h is exercised; a vacuous
test "passes" with arbitrary sign logic.  This kernel is validated on a REAL SDR
(h ≠ 0) against a KNOWN nonzero triple Massey product:

  The Heisenberg Lie algebra CE complex (the canonical non-formal example) has
  Massey product ⟨[g_0],[g_0],[g_1]⟩ = ±[g_0∧g_2] ≠ 0 with ZERO indeterminacy,
  so m_3([g_0],[g_0],[g_1]) is a sharply-determined nonzero class.  We verify it.

Validation (all exact over Q):
  - m_2 = the induced cup product on H, and it is strictly associative (A∞ rel R_3);
  - m_3([g_0],[g_0],[g_1]) = ±[g_0 g_2] ≠ 0 (the Massey product — headline);
  - formality: for a formal algebra (CE of an abelian Lie algebra) m_3 ≡ 0;
  - reproduces the peer's trivial-SDR result (m_2 = 1, m_3 = 0) as a special case.

Depends on sdr (hence xla, cx).  Run `python3 htk.py`.
"""

from fractions import Fraction
from itertools import combinations
from typing import Callable, List, Tuple

from sdr import SDR, cohomological_sdr

Vec = List[Fraction]
Inp = Tuple[int, Vec]          # (degree, H-vector)


class AInftyTransfer:
    """Merkulov transfer of a dg-algebra's A∞ structure onto its cohomology."""

    def __init__(self, sdr: SDR, mu: Callable[[int, Vec, int, Vec], Vec]):
        self.deg_V, self.deg_H, self.i_tot, self.p_tot, self.h_tot = sdr.total()
        self.NV = len(self.deg_V)
        self.NH = len(self.deg_H)
        self.mu = mu                          # mu(deg_u, u_vec, deg_v, v_vec) -> product vec in V

    # --- basis access ---
    def basis_elt(self, idx: int) -> Inp:
        v = [Fraction(0)] * self.NH
        v[idx] = Fraction(1)
        return (self.deg_H[idx], v)

    # --- linear maps ---
    def _apply_i(self, hvec: Vec) -> Vec:
        return [sum(self.i_tot[a][b] * hvec[b] for b in range(self.NH)) for a in range(self.NV)]
    def _apply_h(self, vvec: Vec) -> Vec:
        return [sum(self.h_tot[a][b] * vvec[b] for b in range(self.NV)) for a in range(self.NV)]
    def _apply_p(self, vvec: Vec) -> Vec:
        return [sum(self.p_tot[a][b] * vvec[b] for b in range(self.NV)) for a in range(self.NH)]

    # --- the transfer recursion ---
    def _inner(self, inputs: List[Inp]) -> Vec:
        """S = Σ_{k=1}^{n-1} (-1)^{(1-(n-k))·D_k} μ(λ_k(first k), λ_{n-k}(rest))."""
        n = len(inputs)
        S = [Fraction(0)] * self.NV
        D = [inp[0] for inp in inputs]
        for k in range(1, n):
            dL, vL = self._lam(inputs[:k])
            dR, vR = self._lam(inputs[k:])
            Dk = sum(D[:k])
            exponent = ((1 - (n - k)) * Dk) % 2
            sgn = -1 if exponent else 1
            w = self.mu(dL, vL, dR, vR)
            if sgn == 1:
                S = [S[a] + w[a] for a in range(self.NV)]
            else:
                S = [S[a] - w[a] for a in range(self.NV)]
        return S

    def _lam(self, inputs: List[Inp]) -> Inp:
        """λ_n : H^⊗n -> V.  λ_1 = i, λ_n = -h ∘ (inner sum)."""
        n = len(inputs)
        if n == 1:
            d, hv = inputs[0]
            return (d, self._apply_i(hv))
        S = self._inner(inputs)
        hv = self._apply_h(S)
        deg = sum(inp[0] for inp in inputs) - (n - 1)
        return (deg, [-x for x in hv])

    def m(self, inputs: List[Inp]) -> Vec:
        """m_n : H^⊗n -> H.  m_1 = 0, m_n = p ∘ (inner sum) for n ≥ 2."""
        n = len(inputs)
        if n == 1:
            return [Fraction(0)] * self.NH
        return self._apply_p(self._inner(inputs))

    # convenience: m_2 as a binary op on (deg, hvec)
    def m2(self, a: Inp, b: Inp) -> Inp:
        return (a[0] + b[0], self.m([a, b]))

    # --- A∞ relation verification (Stasheff, standard sign (-1)^{r+st}) ---
    def relation(self, inputs: List[Inp]) -> Vec:
        """The A∞ relation sum  Σ_{r+s+t=n, s≥2} (-1)^{r+st} m_{r+1+t}(1^r⊗m_s⊗1^t)
        evaluated on `inputs` (m_1 = 0).  Must be the zero vector for a valid A∞ algebra."""
        n = len(inputs)
        D = [inp[0] for inp in inputs]
        total = [Fraction(0)] * self.NH
        for s in range(2, n + 1):
            for r in range(0, n - s + 1):
                t = n - s - r
                if r + 1 + t == 1:                 # outer op is m_1 = 0
                    continue
                mid_vec = self.m(inputs[r:r + s])
                mid = (sum(D[r:r + s]) - s + 2, mid_vec)
                outer = self.m(inputs[:r] + [mid] + inputs[r + s:])
                sgn = -1 if ((r + s * t) % 2) else 1
                total = [total[a] + sgn * outer[a] for a in range(self.NH)]
        return total

    def verify_relations(self, max_arity: int) -> bool:
        """Check the A∞ relations R_n hold on all H-basis tuples for 2 ≤ n ≤ max_arity."""
        from itertools import product
        for n in range(2, max_arity + 1):
            for tup in product(range(self.NH), repeat=n):
                rel = self.relation([self.basis_elt(i) for i in tup])
                if any(x != 0 for x in rel):
                    return False
        return True


# ---------------------------------------------------------------------------
# Exterior algebra product (canonical subset-lex basis), for tests
# ---------------------------------------------------------------------------
def exterior_algebra(n: int):
    """Return (basis, index, deg, N, mu) for Λ(R^n) in (degree, lex) basis order,
    matching the per-degree standard basis used by cohomological_sdr."""
    basis = [c for k in range(n + 1) for c in combinations(range(n), k)]
    index = {c: i for i, c in enumerate(basis)}
    deg = [len(c) for c in basis]
    N = len(basis)

    def wsign(S, U):
        return (-1) ** sum(1 for s in S for u in U if s > u)

    Tn = [[[Fraction(0)] * N for _ in range(N)] for _ in range(N)]
    for i, S in enumerate(basis):
        for j, U in enumerate(basis):
            if set(S) & set(U):
                continue
            k = index[tuple(sorted(set(S) | set(U)))]
            Tn[k][i][j] = Fraction(wsign(S, U))

    def mu(dL, vL, dR, vR):
        out = [Fraction(0)] * N
        for i in range(N):
            if vL[i] == 0:
                continue
            for j in range(N):
                if vR[j] == 0:
                    continue
                prod = vL[i] * vR[j]
                for k in range(N):
                    c = Tn[k][i][j]
                    if c != 0:
                        out[k] += c * prod
        return out

    return basis, index, deg, N, mu


# ---------------------------------------------------------------------------
# L-infinity homotopy transfer (the symmetric sibling of the A-infinity engine)
# ---------------------------------------------------------------------------
class LInftyTransfer:
    """Homotopy transfer of a dg-Lie algebra's L∞ structure onto its cohomology.

    Same tree recursion as the A∞ engine, but the binary vertex is the
    graded-antisymmetric bracket l_2^V = [·,·] and the sum runs over UNSHUFFLES
    with the antisymmetric Koszul sign ε(σ) = χ(σ)·sgn(σ):

        λ_1 = i
        λ_n = - h ∘ (1/2) Σ_{p=1}^{n-1} Σ_{σ∈Sh(p,n-p)} ε(σ) [λ_p(x_σ..), λ_{n-p}(x_σ..)]
        l_n =   p ∘ (1/2) Σ ...                                     ,  l_1 = 0.

    The transferred l_2 is the induced bracket on cohomology; l_n for n ≥ 3 are
    the higher (homotopy-Jacobi / Lie-Massey) brackets.  Validated by the L∞
    relations (generalized Jacobi) and against the Lie bracket on H.
    """

    def __init__(self, sdr: SDR, bracket: Callable[[int, Vec, int, Vec], Vec]):
        self.deg_V, self.deg_H, self.i_tot, self.p_tot, self.h_tot = sdr.total()
        self.NV = len(self.deg_V)
        self.NH = len(self.deg_H)
        self.br = bracket

    def basis_elt(self, idx: int) -> Inp:
        v = [Fraction(0)] * self.NH
        v[idx] = Fraction(1)
        return (self.deg_H[idx], v)

    def _apply_i(self, hvec): return [sum(self.i_tot[a][b] * hvec[b] for b in range(self.NH)) for a in range(self.NV)]
    def _apply_h(self, vvec): return [sum(self.h_tot[a][b] * vvec[b] for b in range(self.NV)) for a in range(self.NV)]
    def _apply_p(self, vvec): return [sum(self.p_tot[a][b] * vvec[b] for b in range(self.NV)) for a in range(self.NH)]

    @staticmethod
    def _koszul_sgn(perm: Tuple[int, ...], degs: List[int]) -> Tuple[int, int]:
        """Koszul sign χ and permutation signature sgn of rearranging
        x_0..x_{n-1} into x_{perm[0]}..; ε = χ·sgn is the antisymmetric sign."""
        n = len(perm)
        chi_exp = 0
        inv = 0
        for a in range(n):
            for b in range(a + 1, n):
                if perm[a] > perm[b]:
                    inv += 1
                    chi_exp += degs[perm[a]] * degs[perm[b]]
        return ((-1) ** (chi_exp & 1)), ((-1) ** (inv & 1))

    @staticmethod
    def _unshuffles(n: int, p: int):
        for first in combinations(range(n), p):
            firstset = set(first)
            rest = tuple(i for i in range(n) if i not in firstset)
            yield first + rest

    def _inner(self, inputs: List[Inp]) -> Vec:
        n = len(inputs)
        degs = [inp[0] for inp in inputs]
        S = [Fraction(0)] * self.NV
        half = Fraction(1, 2)
        for p in range(1, n):
            for perm in self._unshuffles(n, p):
                chi, sgn = self._koszul_sgn(perm, degs)
                eps = chi * sgn
                left = [inputs[perm[t]] for t in range(p)]
                right = [inputs[perm[t]] for t in range(p, n)]
                dL, vL = self._lam(left)
                dR, vR = self._lam(right)
                w = self.br(dL, vL, dR, vR)
                coef = half if eps == 1 else -half
                S = [S[a] + coef * w[a] for a in range(self.NV)]
        return S

    def _lam(self, inputs: List[Inp]) -> Inp:
        n = len(inputs)
        if n == 1:
            d, hv = inputs[0]
            return (d, self._apply_i(hv))
        S = self._inner(inputs)
        deg = sum(inp[0] for inp in inputs) - (n - 1)
        return (deg, [-x for x in self._apply_h(S)])

    def l(self, inputs: List[Inp]) -> Vec:
        if len(inputs) == 1:
            return [Fraction(0)] * self.NH
        return self._apply_p(self._inner(inputs))

    # --- L∞ relations (generalized Jacobi), sign (-1)^{i(n-i)} ε(σ) ---
    def relation(self, inputs: List[Inp]) -> Vec:
        n = len(inputs)
        degs = [inp[0] for inp in inputs]
        total = [Fraction(0)] * self.NH
        for i in range(2, n):                      # inner arity i (i=1 -> l_1=0; i=n -> outer l_1=0)
            for perm in self._unshuffles(n, i):
                chi, sgn = self._koszul_sgn(perm, degs)
                eps = chi * sgn
                inner_inputs = [inputs[perm[t]] for t in range(i)]
                inner_vec = self.l(inner_inputs)
                inner_deg = sum(degs[perm[t]] for t in range(i)) - i + 2
                outer_inputs = [(inner_deg, inner_vec)] + [inputs[perm[t]] for t in range(i, n)]
                outer = self.l(outer_inputs)
                sign = -1 if ((i * (n - i)) % 2) else 1
                s = eps * sign
                total = [total[a] + s * outer[a] for a in range(self.NH)]
        return total

    def verify_relations(self, max_arity: int) -> bool:
        from itertools import product
        for n in range(3, max_arity + 1):
            for tup in product(range(self.NH), repeat=n):
                if any(x != 0 for x in self.relation([self.basis_elt(i) for i in tup])):
                    return False
        return True


def lie_bracket_from_struct(NV: int, struct) -> Callable[[int, Vec, int, Vec], Vec]:
    """Bracket callable from structure constants struct[i][j][k] = f^k_{ij}."""
    def br(dL, vL, dR, vR):
        out = [Fraction(0)] * NV
        for i in range(NV):
            if vL[i] == 0:
                continue
            for j in range(NV):
                if vR[j] == 0:
                    continue
                prod = vL[i] * vR[j]
                col = struct[i][j]
                for k in range(NV):
                    if col[k] != 0:
                        out[k] += col[k] * prod
        return out
    return br


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("htk.py  -  TIER-1 Homotopy Transfer Kernel (A∞) self-test")
    print("=" * 84)

    Z = Fraction(0); ONE = Fraction(1)

    # ---- reproduce the peer's trivial-SDR result, but via a REAL cohomological SDR ----
    print("\n--- trivial SDR (V = H = Q in degree 0): m_2 = 1, m_3 = 0 ---")
    sdr0 = cohomological_sdr({0: 1}, {})
    _, _, _, _, mu1 = exterior_algebra(0)        # Λ(R^0) = Q, product = field mult
    eng0 = AInftyTransfer(sdr0, mu1)
    e = eng0.basis_elt(0)
    T("m_2([1],[1]) = [1]", eng0.m([e, e]) == [ONE])
    T("m_3([1],[1],[1]) = [0]", eng0.m([e, e, e]) == [Z])

    # ---- Heisenberg CE complex: the canonical NON-FORMAL example ----
    print("\n--- Heisenberg CE complex: nonzero triple Massey product (headline) ---")
    # basis (deg,lex): ()=0; (0)=1,(1)=2,(2)=3; (01)=4,(02)=5,(12)=6; (012)=7
    dimV = {0: 1, 1: 3, 2: 3, 3: 1}
    dmaps = {0: [[0], [0], [0]],
             1: [[0, 0, -1], [0, 0, 0], [0, 0, 0]],     # d g_2 = -g_0 g_1  (= -e_(01))
             2: [[0, 0, 0]]}
    sdrH = cohomological_sdr(dimV, dmaps)
    T("Heisenberg SDR axioms hold", sdrH.verify())
    _, _, degx, Nx, muH = exterior_algebra(3)
    engH = AInftyTransfer(sdrH, muH)
    # H basis global order: [1](idx0,deg0); [g_0](idx1),[g_1](idx2) (deg1);
    #                       [g_0 g_2]=idx3,[g_1 g_2]=idx4 (deg2); [g_0g_1g_2]=idx5(deg3)
    g0 = engH.basis_elt(1)
    g1 = engH.basis_elt(2)
    # m_2 is the induced cup product; g_0·g_1 = e_(01) is EXACT -> class 0
    T("m_2([g_0],[g_1]) = 0  (product is exact in cohomology)",
      engH.m([g0, g1]) == [Z] * engH.NH)
    T("m_2([g_0],[g_0]) = 0  (g_0^2 = 0)", engH.m([g0, g0]) == [Z] * engH.NH)
    # THE MASSEY PRODUCT: m_3([g_0],[g_0],[g_1]) = ±[g_0 g_2], a nonzero H^2 class
    m3 = engH.m([g0, g0, g1])
    # [g_0 g_2] is H-basis index 3; expect ± e_3
    expected_plus = [Z, Z, Z, ONE, Z, Z]
    expected_minus = [Z, Z, Z, -ONE, Z, Z]
    T("m_3([g_0],[g_0],[g_1]) = ±[g_0 g_2] ≠ 0  (Massey product, sharp)",
      m3 == expected_plus or m3 == expected_minus)
    T("  ... and it is NONZERO (non-formality detected)", any(x != 0 for x in m3))
    print(f"      computed m_3([g_0],[g_0],[g_1]) = {m3}")

    # ---- m_2 associativity (A∞ relation R_3), convention-independent ----
    print("\n--- A∞ relations hold for the transferred structure (Stasheff) ---")
    T("R_3 holds on all H-basis triples (m_2 associative)",
      engH.verify_relations(3))
    T("R_4 holds on all H-basis 4-tuples (m_3 / m_2 Stasheff pentagon)",
      engH.verify_relations(4))

    # ---- formality: abelian(2) CE has trivial Massey products ----
    print("\n--- formality: abelian(2) CE complex (d = 0) has m_3 ≡ 0 ---")
    sdrA = cohomological_sdr({0: 1, 1: 2, 2: 1}, {0: [[0], [0]], 1: [[0, 0]]})
    _, _, _, _, muA = exterior_algebra(2)
    engA = AInftyTransfer(sdrA, muA)
    m3_all_zero = True
    for a in range(engA.NH):
        for b in range(engA.NH):
            for c in range(engA.NH):
                if any(x != 0 for x in engA.m([engA.basis_elt(a), engA.basis_elt(b), engA.basis_elt(c)])):
                    m3_all_zero = False
    T("abelian(2): all m_3 = 0 (formal, no Massey products)", m3_all_zero)

    # ---- L∞ transfer: the symmetric sibling, validated on Lie algebras ----
    print("\n--- L∞ homotopy transfer (dg-Lie algebras) ---")
    import lie as liemod

    def struct_tensor(g, NV):
        s = [[[Fraction(0)] * NV for _ in range(NV)] for _ in range(NV)]
        for i in range(g.dim):
            for j in range(g.dim):
                for k in range(g.dim):
                    s[i][j][k] = g.f[i][j][k]
        return s

    # (a) su(2) as a graded Lie algebra (d=0): l_2 = bracket, R_3 = Jacobi = 0
    su2 = liemod.su2()
    sdr_su2 = cohomological_sdr({0: 3}, {})            # trivial SDR; H = su(2)
    Lsu2 = LInftyTransfer(sdr_su2, lie_bracket_from_struct(3, struct_tensor(su2, 3)))
    # l_2([e_i],[e_j]) must equal the structure constants
    l2_ok = True
    for i in range(3):
        for j in range(3):
            got = Lsu2.l([Lsu2.basis_elt(i), Lsu2.basis_elt(j)])
            want = [su2.f[i][j][k] for k in range(3)]
            if got != want:
                l2_ok = False
    T("su(2): transferred l_2 = the Lie bracket (structure constants)", l2_ok)
    T("su(2): L∞ relation R_3 holds = the Jacobi identity", Lsu2.verify_relations(3))

    # (b) teeth: a non-Jacobi antisymmetric bracket violates R_3
    fake = liemod.LieAlgebra.from_structure_constants(
        3, [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 0, 1)], "non-Jacobi")
    Lfake = LInftyTransfer(cohomological_sdr({0: 3}, {}),
                           lie_bracket_from_struct(3, struct_tensor(fake, 3)))
    T("non-Jacobi bracket: R_3 FAILS (the checker has teeth)",
      not Lfake.verify_relations(3))

    # (c) a genuine dg-Lie algebra with d ≠ 0, h ≠ 0 (su(2) ⊕ <u> --d--> <s>)
    #     V^0 = (t0,t1,t2,u), V^1 = (s), d(u)=s; bracket = su(2) on the t's.
    NVc = 5                                            # 4 in deg 0 + 1 in deg 1
    struct_c = [[[Fraction(0)] * NVc for _ in range(NVc)] for _ in range(NVc)]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                struct_c[i][j][k] = su2.f[i][j][k]
    sdr_c = cohomological_sdr({0: 4, 1: 1}, {0: [[0, 0, 0, 1]]})
    T("dg-Lie SDR (d≠0, h≠0) axioms hold", sdr_c.verify())
    Lc = LInftyTransfer(sdr_c, lie_bracket_from_struct(NVc, struct_c))
    # H = span([t0],[t1],[t2]) in degree 0; l_2 = su(2) bracket
    l2c_ok = all(Lc.l([Lc.basis_elt(i), Lc.basis_elt(j)]) == [su2.f[i][j][k] for k in range(3)]
                 for i in range(3) for j in range(3))
    T("dg-Lie: transferred l_2 = su(2) bracket (homotopy h active)", l2c_ok)
    T("dg-Lie: L∞ relations R_3, R_4 hold for the transferred structure",
      Lc.verify_relations(4))

    # (d) NON-FORMAL L∞: a 2-step nilpotent dg-Lie algebra with NONZERO l_3
    #     deg1: a(0),b(1),t(2)  deg2: P(3),Q(4);  [a,b]=P, [a,t]=Q;  d(t)=P
    #     => H^1=<[a],[b]>, H^2=<[Q]>;  induced l_2 = 0 but l_3([a],[a],[b]) ∝ [Q].
    print("\n--- non-formal L∞: nonzero higher bracket l_3 (Lie-Massey) ---")
    NVd = 5
    sd = [[[Fraction(0)] * NVd for _ in range(NVd)] for _ in range(NVd)]
    def _setbr(i, j, k, v):          # graded-antisym; odd-odd slot is symmetric
        sd[i][j][k] = Fraction(v); sd[j][i][k] = Fraction(v)
    _setbr(0, 1, 3, 1)               # [a,b] = P
    _setbr(0, 2, 4, 1)               # [a,t] = Q
    sdr_nf = cohomological_sdr({1: 3, 2: 2}, {1: [[0, 0, 1], [0, 0, 0]]})  # d(t)=P
    T("non-formal dg-Lie SDR (d≠0, h≠0) axioms hold", sdr_nf.verify())
    Lnf = LInftyTransfer(sdr_nf, lie_bracket_from_struct(NVd, sd))
    a_, b_ = Lnf.basis_elt(0), Lnf.basis_elt(1)      # H: [a]=0,[b]=1 (deg1); [Q]=2 (deg2)
    T("induced bracket l_2([a],[b]) = 0  (the Massey condition: [a,b] is exact)",
      Lnf.l([a_, b_]) == [Z, Z, Z])
    l3nf = Lnf.l([a_, a_, b_])
    T("l_3([a],[a],[b]) ∝ [Q] ≠ 0  (NONZERO higher L∞ bracket = Lie-Massey ⟨a,a,b⟩)",
      l3nf[2] != 0 and l3nf[0] == 0 and l3nf[1] == 0)
    print(f"      computed l_3([a],[a],[b]) = {l3nf}   (a nonzero multiple of [Q])")

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  HTK TIER-1 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
