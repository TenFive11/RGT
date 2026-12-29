#!/usr/bin/env python3
from __future__ import annotations
"""bv_quantum.py - LAYER 2+ extension of the SGT BV kernel: the BV Laplacian and
================================================================
the Quantum Master Equation for SO(3) Yang-Mills.  Builds on Layer 1 (bv_core).

THE BV LAPLACIAN.  On the order-0 field-antifield pairs (A,A*),(c,c*) -- the odd
symplectic phase space -- define the second-order odd operator

    Delta = sum_{(phi,phi*)} (-1)^{eps_phi} d/dphi* d/dphi        (left derivatives)

It is the unique (up to the conventions below) generator of the verified Layer-1
antibracket through the canonical Batalin-Vilkovisky identity

    Delta(F G) = (Delta F) G + (-1)^{|F|} F (Delta G) + (-1)^{|F|} (F,G) ,

equivalently   (F,G) = (-1)^{|F|} [ Delta(FG) - (Delta F)G - (-1)^{|F|} F(Delta G) ].

This file verifies, EXACTLY and on a basis, that (algebra, *, Delta) is a genuine
BV algebra: Delta^2=0; Delta generates the Layer-1 bracket; that bracket is
graded-antisymmetric, satisfies graded Jacobi, and is a graded biderivation.

THE QUANTUM MASTER EQUATION.   Delta S + 1/2 (S,S) = 0.

Honest treatment of the regulator.  For a local field theory the functional
Laplacian Delta S carries a single overall short-distance factor delta^{(D)}(0):
    Delta S  =  delta^{(D)}(0) * INT rho_Delta ,
where the BV-measure density rho_Delta = Delta(Lagrangian) is computed here
EXACTLY by the algebraic Delta above.  We prove rho_Delta = 0 identically; the
only regularization-dependent quantity (delta(0)) multiplies zero, so Delta S = 0
regulator-independently.  The mechanism is unimodularity of the gauge group:
rho_Delta is proportional to the trace of the adjoint representation,
sum_a f^a_{ae} = sum_a eps_{aae} = 0.  A non-unimodular deformation gives
rho_Delta != 0 (anomaly) -- verified here, so the test has teeth.

Combined with the verified classical master equation (S,S)=0 (Layer 1, an
Euler-Lagrange-exact divergence), the QME  Delta S + 1/2 (S,S) = 0  holds as a
local functional.  SO(3) Yang-Mills is BV-anomaly-free.

Pure stdlib, exact fractions.Fraction, deterministic, no RNG.
Run:  python3 bv_quantum.py [max_order]   (default 2).  Exit 0 iff all checks pass.
"""

import hashlib
import os
import sys
from fractions import Fraction
from typing import List, Tuple

from bv_core import (
    Generator, GradedRing, Poly, LocalFunctional, CorrectBVBracket,
    CohomologicalFactory, FormalJetBundle, UniversalTotalDerivative,
    eps3, DIM, NCOL, ca, build_ym_bv, verify_master_equation,
)


class BVLaplacian:
    """Odd BV Laplacian on the order-0 conjugate pairs, generating the Layer-1 bracket.

        Delta = sum_{(phi,phi*)} (-1)^{eps_phi} d_L/dphi* d_L/dphi
    """
    def __init__(self, ring: GradedRing, pairs: List[Tuple[Generator, Generator]]):
        self.ring = ring
        self.pairs = pairs

    def apply(self, F: Poly) -> Poly:
        total = self.ring.zero()
        for phi, ph in self.pairs:
            d2 = F.left_derivative(ph).left_derivative(phi)
            if not d2.is_zero():
                total += d2.scale((-1) ** phi.parity)
        return total

    def bracket(self, F: Poly, G: Poly) -> Poly:
        """The antibracket Delta generates:
           (F,G) = (-1)^{|F|}[ Delta(FG) - (Delta F)G - (-1)^{|F|} F(Delta G) ]."""
        eF = F.parity()
        return (self.apply(F * G) - self.apply(F) * G
                - (F * self.apply(G)).scale((-1) ** eF)).scale((-1) ** eF)


def build_quantum(max_order: int = 2):
    """Return ring, bundles, D, S, Skin, Sgh, pairs, Delta."""
    ring, bundles, D, Skin, Sgh, pairs = build_ym_bv(max_order)
    S = LocalFunctional(Skin.density + Sgh.density)
    return ring, bundles, D, S, Skin, Sgh, pairs, BVLaplacian(ring, pairs)


def _anomalous_ghost_density(ring, bundles, D, max_order):
    """A deliberately NON-unimodular deformation: replace f^a_{de} by the
    non-traceless tilde-f^a_{de} = delta^a_d v_e (sum_a tilde-f^a_{ae}=v_e!=0),
    giving the term  sum  A*^mu_a (delta^a_d v_e) A^d_mu c^e .  Used only to show
    Delta detects an anomaly (rho_Delta != 0)."""
    bA, bc, bAs = bundles["A"], bundles["c"], bundles["A*"]
    v = [Fraction(1), Fraction(0), Fraction(0)]   # any nonzero trace vector
    T = ring.zero()
    for a in range(NCOL):
        for mu in range(DIM):
            for e in range(NCOL):
                if v[e]:
                    T += (ring.var(bAs.get(ca(a, mu))) * ring.var(bA.get(ca(a, mu)))
                          * ring.var(bc.get(e))).scale(v[e])
    return T


def _sha(path: str) -> str:
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()
    except OSError:
        return "(unavailable)"


def run(max_order: int = 2) -> bool:
    print("=" * 84)
    print(f"bv_quantum.py  -  BV Laplacian & Quantum Master Equation  (SO(3) YM, max_order={max_order})")
    print("=" * 84)
    ring, bundles, D, S, Skin, Sgh, pairs, Delta = build_quantum(max_order)
    bvc = CorrectBVBracket(pairs, bundles, D)
    fac = CohomologicalFactory(bundles, D, pairs)
    bA, bc, bAs, bcs = bundles["A"], bundles["c"], bundles["A*"], bundles["c*"]
    V = lambda g: ring.var(g)
    R = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    # order-0 generator set (the odd-symplectic phase space) + sector-covering subset
    o0 = ([V(bA.get(ca(a, mu))) for a in range(NCOL) for mu in range(DIM)]
          + [V(bc.get(a)) for a in range(NCOL)]
          + [V(bAs.get(ca(a, mu))) for a in range(NCOL) for mu in range(DIM)]
          + [V(bcs.get(a)) for a in range(NCOL)])
    sub = [V(bA.get(ca(0, 0))), V(bA.get(ca(1, 1))), V(bc.get(0)), V(bc.get(1)),
           V(bAs.get(ca(0, 0))), V(bAs.get(ca(1, 1))), V(bcs.get(0)), V(bcs.get(1))]

    print("\n--- PART 1.  (algebra, *, Delta) is a Batalin-Vilkovisky algebra ---")
    deg2 = [ring.one()] + o0 + [x * y for x in sub for y in sub]
    T("Delta^2 = 0   (nilpotent odd Laplacian; basis up to degree 2)",
      all(Delta.apply(Delta.apply(m)).is_zero() for m in deg2))
    T("Delta generates the Layer-1 antibracket   (all 30 order-0 generators)",
      all((Delta.bracket(F, G) - bvc.bracket(LocalFunctional(F), LocalFunctional(G)).density).is_zero()
          for F in o0 for G in o0))
    prods = [x * y for x in sub for y in sub]
    T("Delta generates the antibracket   (products x generators, sector-covering)",
      all((Delta.bracket(P, Q) - bvc.bracket(LocalFunctional(P), LocalFunctional(Q)).density).is_zero()
          for P in prods for Q in sub))
    T("bracket graded-antisymmetric   (F,G) = -(-1)^{(|F|+1)(|G|+1)} (G,F)   (all 30x30)",
      all((Delta.bracket(F, G) + Delta.bracket(G, F).scale((-1) ** ((F.parity() + 1) * (G.parity() + 1)))).is_zero()
          for F in o0 for G in o0))
    def jac(F, G, H):
        return (Delta.bracket(F, Delta.bracket(G, H))
                - Delta.bracket(Delta.bracket(F, G), H)
                - Delta.bracket(G, Delta.bracket(F, H)).scale((-1) ** ((F.parity() + 1) * (G.parity() + 1))))
    T("bracket graded-Jacobi   (sector-covering triples)",
      all(jac(F, G, H).is_zero() for F in sub for G in sub for H in sub))
    T("Delta is 2nd-order: bracket is a graded biderivation   (sector-covering triples)",
      all((Delta.bracket(F, G * H)
           - (Delta.bracket(F, G) * H + (G * Delta.bracket(F, H)).scale((-1) ** ((F.parity() + 1) * G.parity())))).is_zero()
          for F in sub for G in sub for H in sub))

    print("\n--- PART 2.  Quantum Master Equation   Delta S + 1/2 (S,S) = 0 ---")
    T("classical master equation (S,S)=0   [Layer 1, Euler-Lagrange-exact]",
      verify_master_equation(max_order))
    T("unimodularity: tr(ad_e) = sum_a eps_{aae} = 0  for all e  (the mechanism)",
      all(sum(eps3(a, a, e) for a in range(NCOL)) == 0 for e in range(NCOL)))
    rho = Delta.apply(S.density)                          # BV-measure density = Delta(Lagrangian)
    T("BV-measure density  rho_Delta = Delta S = 0  (no anomaly; exact)", rho.is_zero())
    # teeth: a non-unimodular deformation has rho_Delta != 0
    Tdef = _anomalous_ghost_density(ring, bundles, D, max_order)
    T("teeth: non-unimodular deformation gives Delta != 0  (anomaly detected)",
      not Delta.apply(Tdef).is_zero())
    # the literal QME left-hand side is Euler-Lagrange-exact (vanishes as a local functional)
    qme_lhs = Delta.apply(S.density) + bvc.bracket(S, S).density.scale(Fraction(1, 2))
    T("QME holds:  Delta S + 1/2 (S,S) = 0  as a local functional  [EL-exact]",
      fac.create(qme_lhs).is_zero())

    print("\n--- diagnostics ---")
    print("  Delta is non-trivial: Delta( sum_pair phi* phi ) =",
          Delta.apply(sum((V(bAs.get(ca(a, mu))) * V(bA.get(ca(a, mu)))
                           for a in range(NCOL) for mu in range(DIM)), ring.zero())),
          "(= # bosonic pairs)")
    print("  Delta S density =", rho, " ;  (S,S) is a nonzero total divergence (EL-exact).")

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} verified"
          + ("   -  BV ALGEBRA + QUANTUM MASTER EQUATION CERTIFIED (anomaly-free)" if ok
             else "   -  SOME FAILED"))
    print("=" * 84)
    here = os.path.dirname(os.path.abspath(__file__))
    print("\nReproducibility (SHA-256, exact-rational, deterministic, no RNG):")
    for fn in ("bv_core.py", "bv_quantum.py"):
        print(f"  {fn:<16} {_sha(os.path.join(here, fn))}")
    return ok


if __name__ == "__main__":
    mo = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    sys.exit(0 if run(mo) else 1)
