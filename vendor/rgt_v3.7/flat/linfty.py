#!/usr/bin/env python3
from __future__ import annotations
"""linfty.py - TIER-4 functor: Maurer-Cartan & deformation theory (exact, over Q).
=========================================================================
The deformation complex of a Lie algebra h is the dg-Lie algebra
    C^k(h,h) = alternating k-linear maps h^k -> h,
with the NIJENHUIS-RICHARDSON bracket (Gerstenhaber-style insertion)

    (phi o psi)(x_1..x_{p+q-1}) = sum_{(q,p-1)-unshuffles s} sgn(s)
                                   phi( psi(x_{s(1..q)}), x_{s(q+1..)} )
    [phi, psi] = phi o psi - (-1)^{(p-1)(q-1)} psi o phi.

THE STRUCTURE THEOREMS, all computed (not asserted):
  * a bilinear antisymmetric mu is a LIE bracket  <=>  [mu,mu] = 0
    (the Jacobiator IS the self-bracket);
  * d := [mu, . ] is the Chevalley-Eilenberg differential of C^*(h,h)
    (verified against an INDEPENDENT direct formula -- two computations agree);
  * d^2 = 0, inner derivations are cocycles;
  * MAURER-CARTAN:  mu + phi is Lie  <=>  MC(phi) = d phi + 1/2 [phi,phi] = 0;
    deformations = MC elements.  This is the dg-Lie (= L-infinity with
    l_{>=3} = 0) deformation functor; the l_3 hooks live in htk's transfer.

HEADLINE COMPUTATIONS:
  * WHITEHEAD RIGIDITY: H^2(su(2), su(2)) = 0, by exact rank arithmetic --
    the semisimple algebra admits NO nontrivial infinitesimal deformations;
  * the HEISENBERG algebra h3 is NOT rigid: phi(e0,e2) = e1 satisfies the
    FULL Maurer-Cartan equation ([mu,phi] = 0 AND [phi,phi] = 0, so
    mu + t*phi is Lie for EVERY t), and phi is certified NON-EXACT by an
    augmented-rank computation: [phi] != 0 in H^2(h3,h3).  A genuine curve
    of Lie algebras through h3, with a cohomological certificate.
  * dim H^2(h3,h3) is computed exactly from the rank ladder.

Teeth: a non-Jacobi antisymmetric bracket has [f,f] != 0; a cochain that
does NOT deform h3 has a nonzero MC residual.

Depends on lie, xla.  Run `python3 linfty.py`.
"""

from fractions import Fraction
from itertools import combinations, product
from typing import Dict, List, Tuple

from lie import LieAlgebra, su2
import xla

F = Fraction


# ---------------------------------------------------------------------------
# cochains C^k(h,h) as exact tensors
# ---------------------------------------------------------------------------
class Cochain:
    """k-linear map h^k -> h, stored on basis tuples; zero entries omitted."""

    def __init__(self, n: int, k: int, data: Dict[Tuple[int, ...], Tuple] = None):
        self.n = n
        self.k = k
        self.data: Dict[Tuple[int, ...], Tuple[Fraction, ...]] = {}
        if data:
            for t, v in data.items():
                v = tuple(F(x) for x in v)
                if any(x != 0 for x in v):
                    self.data[t] = v

    def val(self, t: Tuple[int, ...]) -> Tuple[Fraction, ...]:
        return self.data.get(t, (F(0),) * self.n)

    def add(self, other: "Cochain") -> "Cochain":
        out = Cochain(self.n, self.k)
        for t in set(self.data) | set(other.data):
            v = tuple(a + b for a, b in zip(self.val(t), other.val(t)))
            if any(x != 0 for x in v):
                out.data[t] = v
        return out

    def scale(self, c) -> "Cochain":
        c = F(c)
        out = Cochain(self.n, self.k)
        for t, v in self.data.items():
            w = tuple(c * x for x in v)
            if any(x != 0 for x in w):
                out.data[t] = w
        return out

    def is_zero(self) -> bool:
        return len(self.data) == 0

    def eq(self, other: "Cochain") -> bool:
        return self.add(other.scale(-1)).is_zero()

    def is_alternating(self) -> bool:
        for t in product(range(self.n), repeat=self.k):
            for i in range(self.k - 1):
                s = list(t); s[i], s[i + 1] = s[i + 1], s[i]
                lhs = self.val(t)
                rhs = self.val(tuple(s))
                if any(a + b != 0 for a, b in zip(lhs, rhs)):
                    return False
        return True


def from_pairs(n: int, upper: Dict[Tuple[int, int], Tuple]) -> Cochain:
    """Antisymmetric 2-cochain from values on pairs i<j."""
    data = {}
    for (i, j), v in upper.items():
        v = tuple(F(x) for x in v)
        data[(i, j)] = v
        data[(j, i)] = tuple(-x for x in v)
    return Cochain(n, 2, data)


def mu_from_lie(g: LieAlgebra) -> Cochain:
    return Cochain(g.dim, 2, {(a, b): tuple(g.f[a][b]) for a in range(g.dim) for b in range(g.dim)})


def perm_sign(perm: List[int]) -> int:
    inv = sum(1 for i in range(len(perm)) for j in range(i + 1, len(perm)) if perm[i] > perm[j])
    return -1 if inv % 2 else 1


def insert(phi: Cochain, psi: Cochain) -> Cochain:
    """(phi o psi) via signed (q, p-1)-unshuffles."""
    n, p, q = phi.n, phi.k, psi.k
    L = p + q - 1
    out = Cochain(n, L)
    for t in product(range(n), repeat=L):
        acc = [F(0)] * n
        for S in combinations(range(L), q):
            rest = [i for i in range(L) if i not in S]
            sg = perm_sign(list(S) + rest)
            w = psi.val(tuple(t[i] for i in S))
            if all(x == 0 for x in w):
                continue
            tail = tuple(t[i] for i in rest)
            for m in range(n):
                if w[m] != 0:
                    pv = phi.val((m,) + tail)
                    for o in range(n):
                        if pv[o] != 0:
                            acc[o] += sg * w[m] * pv[o]
        if any(a != 0 for a in acc):
            out.data[t] = tuple(acc)
    return out


def nr_bracket(phi: Cochain, psi: Cochain) -> Cochain:
    sgn = (-1) ** ((phi.k - 1) * (psi.k - 1))
    return insert(phi, psi).add(insert(psi, phi).scale(-sgn))


def mc_residual(mu: Cochain, phi: Cochain) -> Cochain:
    """MC(phi) = [mu,phi] + 1/2 [phi,phi]:  zero  <=>  mu + phi is Lie."""
    return nr_bracket(mu, phi).add(nr_bracket(phi, phi).scale(F(1, 2)))


# ---------------------------------------------------------------------------
# the independent CE-differential oracle
# ---------------------------------------------------------------------------
def d_direct(g: LieAlgebra, lam: Cochain) -> Cochain:
    """d(lambda)(x,y) = [lambda x, y] - [lambda y, x] - lambda([x,y]),
    written straight from the structure constants (no NR machinery)."""
    n = g.dim
    def liev(u, v):
        out = [F(0)] * n
        for a in range(n):
            if u[a] == 0:
                continue
            for b in range(n):
                if v[b] == 0:
                    continue
                for c in range(n):
                    if g.f[a][b][c]:
                        out[c] += u[a] * v[b] * g.f[a][b][c]
        return tuple(out)
    def lamv(v):
        out = [F(0)] * n
        for j in range(n):
            if v[j] == 0:
                continue
            w = lam.val((j,))
            for o in range(n):
                out[o] += v[j] * w[o]
        return tuple(out)
    e = [tuple(F(1) if i == j else F(0) for i in range(n)) for j in range(n)]
    data = {}
    for a in range(n):
        for b in range(n):
            t1 = liev(lamv(e[a]), e[b])
            t2 = liev(lamv(e[b]), e[a])
            t3 = lamv(liev(e[a], e[b]))
            v = tuple(t1[o] - t2[o] - t3[o] for o in range(n))
            data[(a, b)] = v
    return Cochain(n, 2, data)


# ---------------------------------------------------------------------------
# rank ladders: H^2(h,h) and exactness certificates
# ---------------------------------------------------------------------------
PAIRS3 = [(0, 1), (0, 2), (1, 2)]

def flat_c2(phi: Cochain) -> List[Fraction]:
    return [phi.val(p)[o] for p in PAIRS3 for o in range(3)]

def flat_c3(psi: Cochain) -> List[Fraction]:
    return [psi.val((0, 1, 2))[o] for o in range(3)]

def d_matrices(g: LieAlgebra):
    """D1: C^1 -> C^2 (9x9) and D2: C^2 -> C^3 (3x9), columns = d(basis)."""
    n = 3
    mu = mu_from_lie(g)
    e = [tuple(F(1) if i == j else F(0) for i in range(n)) for j in range(n)]
    cols1, cols2 = [], []
    for a in range(n):
        for b in range(n):
            lam = Cochain(n, 1, {(b,): e[a]})
            cols1.append(flat_c2(nr_bracket(mu, lam)))
    for p in range(3):
        for o in range(n):
            phi = from_pairs(n, {PAIRS3[p]: e[o]})
            cols2.append(flat_c3(nr_bracket(mu, phi)))
    D1 = [[cols1[c][r] for c in range(9)] for r in range(9)]
    D2 = [[cols2[c][r] for c in range(9)] for r in range(3)]
    return D1, D2

def h2_dim(g: LieAlgebra) -> int:
    D1, D2 = d_matrices(g)
    return (9 - xla.rank_QQ(D2)) - xla.rank_QQ(D1)

def is_exact_2cocycle(g: LieAlgebra, phi: Cochain) -> bool:
    """phi in im(d: C^1 -> C^2)?  Augmented-rank certificate (exact over Q)."""
    D1, _ = d_matrices(g)
    b = flat_c2(phi)
    aug = [D1[r] + [b[r]] for r in range(9)]
    return xla.rank_QQ(aug) == xla.rank_QQ(D1)


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("linfty.py  -  TIER-4 Maurer-Cartan / deformation self-test")
    print("=" * 84)

    g = su2()
    mu = mu_from_lie(g)
    e = [tuple(F(1) if i == j else F(0) for i in range(3)) for j in range(3)]

    print("\n--- the Nijenhuis-Richardson bracket detects Jacobi ---")
    T("mu_su2 is alternating", mu.is_alternating())
    T("*** [mu,mu] = 0  <=>  su(2) Jacobi (the Jacobiator IS the self-bracket) ***",
      nr_bracket(mu, mu).is_zero())
    bad = from_pairs(3, {(0, 1): e[2], (1, 2): e[0], (0, 2): tuple(-x for x in e[0])})
    T("teeth: non-Jacobi antisymmetric bracket has [f,f] != 0",
      not nr_bracket(bad, bad).is_zero())

    print("\n--- d = [mu, .] is the CE differential: two independent computations agree ---")
    lam_batt = [Cochain(3, 1, {(1,): e[0]}),
                Cochain(3, 1, {(0,): e[0], (1,): tuple(2 * x for x in e[1]),
                               (2,): tuple(3 * x for x in e[2])}),
                Cochain(3, 1, {(j,): tuple(g.f[0][j]) for j in range(3)})]   # ad(e0)
    T("ORACLE: NR-computed d(lambda) == direct CE formula (battery of 3)",
      all(nr_bracket(mu, lam).eq(d_direct(g, lam)) for lam in lam_batt))
    T("d^2 = 0 on the battery ([mu,[mu,lambda]] = 0)",
      all(nr_bracket(mu, nr_bracket(mu, lam)).is_zero() for lam in lam_batt))
    T("inner derivation ad(e0) is a 1-cocycle (d ad = 0)",
      nr_bracket(mu, lam_batt[2]).is_zero())
    T("graded antisymmetry [phi,psi] = -(-1)^{(p-1)(q-1)}[psi,phi] (sample)",
      nr_bracket(mu, lam_batt[0]).add(nr_bracket(lam_batt[0], mu)).is_zero())

    print("\n--- WHITEHEAD RIGIDITY: H^2(su(2), su(2)) = 0 (exact rank arithmetic) ---")
    D1s, D2s = d_matrices(g)
    r1, r2 = xla.rank_QQ(D1s), xla.rank_QQ(D2s)
    print(f"      rank d1 = {r1}, rank d2 = {r2}:  dim H^2 = (9 - {r2}) - {r1} = {(9-r2)-r1}")
    T("*** H^2(su(2),su(2)) = 0: the semisimple algebra is RIGID ***", h2_dim(g) == 0)

    print("\n--- Maurer-Cartan over the abelian point: MC elements = Lie structures ---")
    ab = LieAlgebra(3, [[[0] * 3 for _ in range(3)] for _ in range(3)], "abelian")
    mu0 = mu_from_lie(ab)
    aff = from_pairs(3, {(0, 1): e[1]})            # [e0,e1] = e1 (aff(1) inside Q^3)
    T("MC(aff) = d aff + 1/2 [aff,aff] = 0: aff(1) IS a Lie structure",
      mc_residual(mu0, aff).is_zero())
    T("teeth: the non-Jacobi f is NOT an MC element over the abelian point",
      not mc_residual(mu0, bad).is_zero())

    print("\n--- the Heisenberg algebra deforms: a certified nontrivial MC family ---")
    fh = [[[0] * 3 for _ in range(3)] for _ in range(3)]
    fh[0][1][2], fh[1][0][2] = 1, -1               # [e0,e1] = e2
    h3 = LieAlgebra(3, fh, "heis")
    muh = mu_from_lie(h3)
    T("h3 is Lie: [mu_h, mu_h] = 0", nr_bracket(muh, muh).is_zero())
    phi = from_pairs(3, {(0, 2): e[1]})            # deform: [e0,e2] = t e1
    T("phi is a 2-cocycle: d phi = [mu_h, phi] = 0", nr_bracket(muh, phi).is_zero())
    T("[phi,phi] = 0:  MC holds for EVERY t  =>  mu_h + t phi is Lie for all t",
      nr_bracket(phi, phi).is_zero())
    mut = muh.add(phi)
    T("direct check at t=1: [mu_h + phi, mu_h + phi] = 0 (a genuine Lie algebra)",
      nr_bracket(mut, mut).is_zero())
    T("*** phi is NOT exact (augmented rank): [phi] != 0 in H^2(h3,h3) ***",
      not is_exact_2cocycle(h3, phi))
    dh = h2_dim(h3)
    print(f"      dim H^2(h3,h3) = {dh}  (computed from the exact rank ladder)")
    T("dim H^2(h3,h3) >= 1: Heisenberg is NOT rigid", dh >= 1)
    psi_bad = from_pairs(3, {(1, 2): e[1]})        # would give [e1,e2] = t e1: breaks Jacobi
    T("teeth: psi(e1,e2)=e1 has MC residual != 0 (not every cochain deforms h3)",
      not mc_residual(muh, psi_bad).is_zero())
    print("      (l_3 and higher: the generalized MC sum l1 + 1/2 l2 + 1/6 l3 plugs")
    print("       into htk's certified L-infinity transfer; dg-Lie case = l_{>=3} = 0.)")

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  LINFTY TIER-4 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
