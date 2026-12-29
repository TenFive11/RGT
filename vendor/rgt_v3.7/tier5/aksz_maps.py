#!/usr/bin/env python3
from __future__ import annotations
"""aksz_maps.py - TIER-5: AKSZ transgression onto 2d jets (exact, over Q).
=========================================================================
The Poisson Sigma Model, transgressed: maps T[1]Sigma^2 -> T*[1]M with a
Poisson bivector pi on the target.  Implementation per the peer-proposed
SUPERFIELD architecture (credited), rebuilt on the real bv_core APIs:

    bold-X^i = X^i + th^mu A^i_mu + th^1 th^2 B^i        (ghost 0, -1, -2)
    bold-p_i = c_i + th^mu eta_i_mu + th^1 th^2 beta_i   (ghost 1,  0, -1)

    S = int d^2th [ bold-p_i (th^mu D_mu bold-X^i) + Theta(bold-X, bold-p) ],
    Theta = sum_{j<k} pi^{jk}(x) p_j p_k,

with Berezin integration performed EXACTLY as two left-derivatives in the
graded ring (every Koszul sign supplied by the certified bv_core kernel), and
the target Hamiltonian Theta carried as a TIER-4 dagexpr DAG, evaluated once
per shared node directly over the superfields (the Sharing Theorem applied to
field theory).  Component fields live in proper jet bundles with component
packers -- the peer draft's jet-index abuse (bA.get(i,(0,)) is the jet
d_0 A_i, NOT the component A_{i,0}) is repaired here.

WHAT IS PROVED (each a computed PASS on the jet ring):
  * grading: the superfields have parity (even, odd) and the Berezin density
    is even -- the Koszul bookkeeping closes;
  * the kinetic theory alone (Theta = 0) satisfies the CME EL-exactly: the
    2d abelian BF-type sector c dA + eta dX is a consistent BV theory;
  * DAG <-> ring fusion ORACLE: Theta evaluated through the dagexpr DAG over
    superfields EQUALS the directly ring-built expansion (two routes);
  * *** THE AKSZ CORRESPONDENCE, COMPUTATIONALLY CERTIFIED ON THIS TARGET,
    BOTH SIDES: for the su(2)* LIE-POISSON target (pi^{jk} = eps^{jk}_m x_m),
    the target is a Q-manifold ({Theta,Theta} = 0, via the certified
    aksz.psm_target) AND the transgressed source action satisfies (S,S) = 0
    EL-exactly on the jet space ***;
  * TEETH (the direction the peer's 2d example cannot test): tampering the
    bivector (pi^{01} += x_0, the Schouten-breaking deformation certified on
    the target side in aksz.py) makes the SOURCE CME FAIL -- Jacobi on the
    target is equivalent to the master equation on the mapping space;
  * the peer's 2d nonlinear target (Theta = x1 x2 p1 p2) passes the CME --
    as it must: EVERY bivector on a 2d target is Poisson ([pi,pi] is a
    3-vector = 0), which is exactly why that example has no Jacobi teeth and
    the 3d Lie-Poisson target is the real test.

Depends on bv_core, dagexpr, aksz, lie.  Run `python3 aksz_maps.py`.
"""

from fractions import Fraction
from typing import Dict, List, Tuple

from bv_core import (Generator, GradedRing, Poly, FormalJetBundle,
                     UniversalTotalDerivative, LocalFunctional,
                     CorrectBVBracket, CohomologicalFactory, eps3)
import dagexpr as dag
import aksz as akszmod
import lie as liemod

F = Fraction
DIM = 2                      # source dimension (Sigma^2)


# ---------------------------------------------------------------------------
# DAG -> superspace evaluator (Tier-4 substrate applied to field theory)
# ---------------------------------------------------------------------------
def eval_dag_on_superfields(e: dag.Expr, env: Dict[str, Poly], ring: GradedRing) -> Poly:
    """Evaluate a dagexpr DAG over graded-ring superfields, one visit per
    shared node.  Multiplication order = the DAG's canonical arg order, which
    is deterministic; odd target coordinates are encoded ONCE per unordered
    pair in Theta so commutative canonicalization never reorders odd factors."""
    memo: Dict[int, Poly] = {}
    def ev(x: dag.Expr) -> Poly:
        k = id(x)
        if k in memo:
            return memo[k]
        if x.kind == "const":
            v = ring.one().scale(x.payload)
        elif x.kind == "var":
            v = env[x.payload]
        elif x.kind == "add":
            v = ring.zero()
            for a in x.args:
                v += ev(a)
        elif x.kind == "mul":
            v = ring.one()
            for a in x.args:
                v = v * ev(a)
        else:                                       # pow, small exponents
            v = ring.one()
            for _ in range(x.payload):
                v = v * ev(x.args[0])
        memo[k] = v
        return v
    return ev(e)


# ---------------------------------------------------------------------------
# the transgression functor
# ---------------------------------------------------------------------------
def build_psm(T: int, theta_dag, max_order: int = 2):
    """PSM mapping space for a T-dimensional target with Hamiltonian theta_dag
    (a dagexpr DAG in vars x1..xT, p1..pT).  Returns everything the CME check
    needs, plus the superfield env for the fusion oracle."""
    ring = GradedRing()
    th1g = ring.register(Generator("th", 1, 1, 0, (1,)))
    th2g = ring.register(Generator("th", 1, 1, 0, (2,)))
    th1, th2 = ring.var(th1g), ring.var(th2g)

    def ax(i, mu):                                  # component packer (NOT jets)
        return i * DIM + mu

    bX = FormalJetBundle(ring, "X",    0,  0, 0, T,       DIM, max_order)
    bA = FormalJetBundle(ring, "A",    1, -1, 0, T * DIM, DIM, max_order)
    bB = FormalJetBundle(ring, "B",    0, -2, 0, T,       DIM, max_order)
    bc = FormalJetBundle(ring, "c",    1,  1, 0, T,       DIM, max_order)
    bE = FormalJetBundle(ring, "eta",  0,  0, 0, T * DIM, DIM, max_order)
    bb = FormalJetBundle(ring, "beta", 1, -1, 0, T,       DIM, max_order)
    bundles = {"X": bX, "A": bA, "B": bB, "c": bc, "eta": bE, "beta": bb}
    D = [UniversalTotalDerivative(mu, ring, max_order) for mu in range(DIM)]

    SX, SP = [], []
    for i in range(T):
        SX.append(ring.var(bX.get(i))
                  + th1 * ring.var(bA.get(ax(i, 0)))
                  + th2 * ring.var(bA.get(ax(i, 1)))
                  + th1 * th2 * ring.var(bB.get(i)))
        SP.append(ring.var(bc.get(i))
                  + th1 * ring.var(bE.get(ax(i, 0)))
                  + th2 * ring.var(bE.get(ax(i, 1)))
                  + th1 * th2 * ring.var(bb.get(i)))

    S_super = ring.zero()
    for i in range(T):
        S_super += SP[i] * (th1 * D[0].apply(SX[i]) + th2 * D[1].apply(SX[i]))
    env = {f"x{i+1}": SX[i] for i in range(T)}
    env.update({f"p{i+1}": SP[i] for i in range(T)})
    if theta_dag is not None:
        S_super += eval_dag_on_superfields(theta_dag, env, ring)

    density = S_super.left_derivative(th2g).left_derivative(th1g)   # Berezin
    S = LocalFunctional(density)

    pairs: List[Tuple[Generator, Generator]] = []
    for i in range(T):
        # Orientation derived from the Berezin-transgressed odd symplectic form
        #   omega ~ dc dB + dbeta dX + deta_0 dA_1 - deta_1 dA_0
        # and pinned UNIQUELY by the CME among the 4 orientation combos:
        pairs.append((bb.get(i), bX.get(i)))                 # (beta_i, X^i)
        pairs.append((bc.get(i), bB.get(i)))                 # (c_i, B^i)
        pairs.append((bA.get(ax(i, 0)), bE.get(ax(i, 1))))   # (A_0, eta_1)
        pairs.append((bE.get(ax(i, 0)), bA.get(ax(i, 1))))   # (eta_0, A_1): eps twist
    return ring, bundles, D, S, pairs, env, (SX, SP)


def lie_poisson_theta(T: int = 3):
    """Theta = sum_{j<k} pi^{jk}(x) p_j p_k for su(2)*: pi^{jk} = eps^{jk}_m x_m.
    Each unordered p-pair appears ONCE (ascending), so the commutative DAG
    canonicalization can never silently reorder odd factors."""
    terms = []
    for j in range(T):
        for k in range(j + 1, T):
            for m in range(T):
                e = eps3(j, k, m)
                if e:
                    terms.append(dag.mul(dag.const(e), dag.var(f"x{m+1}"),
                                         dag.var(f"p{j+1}"), dag.var(f"p{k+1}")))
    return dag.add(*terms)


def tampered_theta():
    """pi^{01} += x_0: the Schouten-breaking deformation (aksz.py certifies
    {Theta',Theta'} != 0 on the TARGET; here it must break the SOURCE CME)."""
    return dag.add(lie_poisson_theta(3),
                   dag.mul(dag.var("x1"), dag.var("p1"), dag.var("p2")))


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T_(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("aksz_maps.py  -  TIER-5: AKSZ transgression (PSM superfields on 2d jets)")
    print("=" * 84)

    print("\n--- the kinetic sector: gradings and the BF-type warmup ---")
    ring0, bundles0, D0, S0, pairs0, _, (SX0, SP0) = build_psm(3, None, 2)
    T_("superfields graded correctly: bold-X even, bold-p odd (Koszul closes)",
       all(x.parity() == 0 for x in SX0) and all(p.parity() == 1 for p in SP0))
    T_("Berezin density is even and nonzero", S0.parity() == 0 and not S0.density.is_zero())
    bvc0 = CorrectBVBracket(pairs0, bundles0, D0)
    fac0 = CohomologicalFactory(bundles0, D0, pairs0)
    T_("kinetic theory (Theta = 0): (S,S) = 0 EL-exact  (2d BF-type sector)",
       fac0.create(bvc0.bracket(S0, S0).density).is_zero())

    print("\n--- DAG <-> jet fusion oracle (two routes to Theta) ---")
    ring, bundles, D, S, pairs, env, _ = build_psm(3, lie_poisson_theta(3), 2)
    direct = ring.zero()
    for j in range(3):
        for k in range(j + 1, 3):
            for m in range(3):
                e = eps3(j, k, m)
                if e:
                    direct += (env[f"x{m+1}"] * env[f"p{j+1}"] * env[f"p{k+1}"]).scale(e)
    via_dag = eval_dag_on_superfields(lie_poisson_theta(3), env, ring)
    T_("ORACLE: Theta via dagexpr evaluator == direct ring expansion (exact)",
       (via_dag - direct).is_zero())

    print("\n--- THE AKSZ CORRESPONDENCE, BOTH SIDES (certified on this target) ---")
    su2 = liemod.su2()
    tgt, vx, vxi = akszmod.psm_target(su2)
    T_("TARGET side: T*[1]su(2)* is a Q-manifold ({Theta,Theta} = 0, certified aksz)",
       tgt.is_Q_manifold())
    bvc = CorrectBVBracket(pairs, bundles, D)
    fac = CohomologicalFactory(bundles, D, pairs)
    T_("*** SOURCE side: the transgressed PSM satisfies (S,S) = 0 EL-exactly ***",
       fac.create(bvc.bracket(S, S).density).is_zero())
    print("      Jacobi on the target <=> the master equation on the mapping space,")
    print("      computed on both sides of the bridge FOR THE TESTED TARGET CLASS")
    print("      (instances certified; the general statement is the literature's).")

    print("\n--- TEETH: break Jacobi, BOTH sides must fail (the full equivalence) ---")
    from aksz import QManifold as _QM
    tgt_bad = _QM(tgt.ring, tgt.S, tgt.theta + vx[0] * vxi[0] * vxi[1])
    T_("TARGET side: pi^{01} += x_0 makes {Theta',Theta'} != 0 (not a Q-manifold)",
       not tgt_bad.is_Q_manifold())
    ringX, bundlesX, DX, SX_, pairsX, _, _ = build_psm(3, tampered_theta(), 2)
    bvcX = CorrectBVBracket(pairsX, bundlesX, DX)
    facX = CohomologicalFactory(bundlesX, DX, pairsX)
    T_("SOURCE side: the same deformation makes the transgressed (S,S) != 0 -- DETECTED",
       not facX.create(bvcX.bracket(SX_, SX_).density).is_zero())

    print("\n--- the peer's 2d nonlinear target (credited; and why it has no teeth) ---")
    theta2d = dag.mul(dag.var("x1"), dag.var("x2"), dag.var("p1"), dag.var("p2"))
    ring2, bundles2, D2, S2, pairs2, _, _ = build_psm(2, theta2d, 2)
    bvc2 = CorrectBVBracket(pairs2, bundles2, D2)
    fac2 = CohomologicalFactory(bundles2, D2, pairs2)
    T_("Theta = x1 x2 p1 p2 on a 2d target: CME holds (every 2d bivector is "
       "Poisson -- [pi,pi] is a 3-vector = 0)",
       fac2.create(bvc2.bracket(S2, S2).density).is_zero())
    print("      No 2d target can falsify Jacobi; the 3d Lie-Poisson target above")
    print("      is where the correspondence has teeth.")

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  AKSZ TRANSGRESSION TIER-5 CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
