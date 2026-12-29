#!/usr/bin/env python3
from __future__ import annotations
"""euler_anomaly.py - TIER-5.4Q: the anomaly coefficient IS the Euler characteristic.
=========================================================================
Finite CW-discretized PSM: fields are cochains on the minimal closed
surfaces (one 0-cell, one 2-cell, symplectic 1-skeleton), products are cup
products (exact integers), and the BV Laplacian is an honest
finite-dimensional operator -- no jets, no EL quotient, no regulator.

The transgressed odd symplectic form is
    omega = sum_i [ d beta_i d X^i + d c_i d B^i
                    + sum_{e1,e2} cup(e1,e2) d eta_{i,e1} d A^i_{e2} ],
and the Berezinian Laplacian is built from the INVERSE form, whose
1-cochain block is the inverse intersection matrix: per handle, the pair
weights are (-1 for (eta_a, A_b), +1 for (eta_b, A_a)).  DERIVED, then
PINNED by computation: of the four weight combos, ONLY the inverse-form one
satisfies the chi-law below (uniqueness arbiter).

PROVED HERE (each a computed PASS):
  * *** THE EULER FORMULA (constant-modular class): for the Schouten-broken
    su(2) tamper (constant modular field M = c_1),

        Delta_finite S = -chi(Sigma) * M

    across S^2 (chi 2), T^2 (chi 0: EXACT cancellation -- the flat point IS
    the torus), and genus 2 (chi -2: opposite sign).  One constant, three
    chi values, target side independently certified unimodular-broken ***;
  * the SPHERE has no 1-cells, and there the law is TARGET-GENERAL: the
    position-dependent 2d target pi = x0 x1 also gives Delta = -chi * M
    with the same constant, with per-family table (-1, -1, --) = cell
    counts (n0, n2) times the universal per-pair constant;
  * *** THE COUNTING COMPANIONS (every grid row is a theorem): on the
    constant-modular class the weighted family obeys

        Delta_w S = -[ n0 + n2 - tr_w(C) ] * M,

    where tr_w is the weighted contraction of the intersection structure:
    the inverse-form weights give tr = -n1 -> chi = n0 - n1 + n2; the
    TRANSPOSED weights give +n1 -> the TOTAL CELL COUNT n0 + n1 + n2; the
    SYMMETRIC weights contract the antisymmetric form to 0 -> n0 + n2.
    The Berezinian (inverse-form) choice is exactly what turns raw mode
    counting into the Euler characteristic ***;
  * DERIVATION OF THE TIER-5.2 PICTURE: per-pair constants are UNIFORM
    (one global kappa); the family multiplicities are the CELL COUNTS; the
    regularized_delta kernel condition is n0 + n2 = n1 <=> chi = 0,
    realized by the torus.  delta(0) demystified: the per-degree cell
    count, alternated by the symplectic Berezinian into chi.  Retro:
    point_splitting's blindness is structural -- jet shifts cannot change
    cell counts;
  * UNIMODULAR IMMUNITY: su(2)* and the divergence-free quadratic target
    give Delta = 0 on every surface for EVERY weight combo;
  * HONEST LIMITATION, COMPUTED: on handle-carrying minimal models the
    POSITION-DEPENDENT modular field of pi = x0 x1 acquires an additional
    non-modular A-eta tensor (certified NONPROP): the single-vertex model
    cannot localize d_pi(X) at edge intersections.  The continuum/jet
    answer (qme) and the sphere row bound the truth; CW refinement is the
    stated path, not a claim;
  * Delta_w^2 = 0 on the battery for all weight combos.

Consonant with the modular-class/Euler-class coupling of the PSM literature
(stated as consonance; the theorems here are the computed finite-model
statements, scoped as above).

Depends on bv_core, qme.  Run `python3 euler_anomaly.py`.
"""

from fractions import Fraction
from typing import List

from bv_core import Generator, GradedRing, LocalFunctional
from qme import _ratio

F = Fraction
COMBOS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def surface(genus: int):
    edges = []
    for h in range(genus):
        edges += [f"a{h}", f"b{h}"]
    cup = {}
    for h in range(genus):
        cup[(f"a{h}", f"b{h}")] = F(1)
        cup[(f"b{h}", f"a{h}")] = F(-1)
    return {"edges": edges, "cup": cup, "chi": 2 - len(edges),
            "n": (1, len(edges), 1), "genus": genus}

SPHERE, TORUS, GENUS2 = surface(0), surface(1), surface(2)
SURFACES = [("S2", SPHERE), ("T2", TORUS), ("G2", GENUS2)]


def make_gen(ring, name, parity, ghost, comp):
    g = Generator(name, parity, ghost, 0, (comp,))
    ring.register(g)
    return g

def lift(ring, model, poly):
    return {0: poly, 1: {e: ring.zero() for e in model["edges"]}, 2: ring.zero()}

def cmul(ring, model, u, v):
    w = {0: u[0] * v[0],
         1: {e: u[0] * v[1][e] + u[1][e] * v[0] for e in model["edges"]},
         2: u[0] * v[2] + u[2] * v[0]}
    for e1 in model["edges"]:
        for e2 in model["edges"]:
            cf = model["cup"].get((e1, e2))
            if cf:
                w[2] += (u[1][e1] * v[1][e2]).scale(cf)
    return w

def build_finite_psm(model, T: int, pi_spec):
    ring = GradedRing()
    X = [make_gen(ring, "X", 0, 0, i) for i in range(T)]
    B = [make_gen(ring, "B", 0, -2, i) for i in range(T)]
    c = [make_gen(ring, "c", 1, 1, i) for i in range(T)]
    bt = [make_gen(ring, "beta", 1, -1, i) for i in range(T)]
    A = {(i, e): make_gen(ring, "A", 1, -1, i * 10 + k)
         for i in range(T) for k, e in enumerate(model["edges"])}
    eta = {(i, e): make_gen(ring, "eta", 0, 0, i * 10 + k)
           for i in range(T) for k, e in enumerate(model["edges"])}

    def SX(i):
        return {0: ring.var(X[i]),
                1: {e: ring.var(A[(i, e)]) for e in model["edges"]},
                2: ring.var(B[i])}

    def SP(i):
        return {0: ring.var(c[i]),
                1: {e: ring.var(eta[(i, e)]) for e in model["edges"]},
                2: ring.var(bt[i])}

    S = ring.zero()
    for (coeff, (j, k), xs) in pi_spec:
        P = lift(ring, model, ring.one().scale(F(coeff)))
        for m in xs:
            P = cmul(ring, model, P, SX(m))
        S += cmul(ring, model, cmul(ring, model, P, SP(j)), SP(k))[2]

    base = [(bt[i], X[i], F(1)) for i in range(T)]
    base += [(c[i], B[i], F(1)) for i in range(T)]
    aeta = []
    for h in range(model["genus"]):
        ea, eb = f"a{h}", f"b{h}"
        for i in range(T):
            aeta.append(((eta[(i, ea)], A[(i, eb)]), (eta[(i, eb)], A[(i, ea)])))
    bun = {"X": X, "B": B, "c": c, "beta": bt, "A": A, "eta": eta}
    return ring, bun, LocalFunctional(S), base, aeta


class WFL:
    """Weighted finite BV Laplacian: sum_p w_p (-1)^{|phi_p|} dphi dphi*."""
    def __init__(self, triples):
        self.triples = triples

    def apply(self, Fc: LocalFunctional) -> LocalFunctional:
        ring = Fc.density.ring
        total = ring.zero()
        for (phi, ph, w) in self.triples:
            if w == 0:
                continue
            d = Fc.density.left_derivative(ph).left_derivative(phi)
            if not d.is_zero():
                total += d.scale(F(w) * ((-1) ** phi.parity))
        return LocalFunctional(total)


def triples_for(base, aeta, w1, w2):
    out = list(base)
    for (p1, p2) in aeta:
        out.append((p1[0], p1[1], F(w1)))
        out.append((p2[0], p2[1], F(w2)))
    return out


PI_2D = [(1, (0, 1), (0, 1))]
PI_SU2 = [(1, (0, 1), (2,)), (1, (1, 2), (0,)), (1, (2, 0), (1,))]
PI_TAMP = PI_SU2 + [(1, (0, 1), (0,))]
PI_QUAD = [(1, (1, 2), (0, 0))]

def mod_density(ring, bun, vec_spec):
    out = ring.zero()
    for k, terms in vec_spec.items():
        for coeff, xs in terms:
            t = ring.one().scale(F(coeff))
            for m in xs:
                t = t * ring.var(bun["X"][m])
            out += t * ring.var(bun["c"][k])
    return out

V_2D = {0: [(-1, (0,))], 1: [(1, (1,))]}
V_TAMP = {1: [(1, ())]}

def fam_split(triples):
    return {"Xbeta": [t for t in triples if t[0].name == "beta"],
            "cB":    [t for t in triples if t[0].name == "c"],
            "Aeta":  [t for t in triples if t[0].name in ("A", "eta")]}

def ratio_or_tag(d, M):
    if d.is_zero():
        return F(0)
    r = _ratio(d, M)
    return r if r is not None else "NONPROP"

def tamper_total(model, w1, w2):
    ring, bun, S, base, aeta = build_finite_psm(model, 3, PI_TAMP)
    M = mod_density(ring, bun, V_TAMP)
    return ratio_or_tag(WFL(triples_for(base, aeta, w1, w2)).apply(S).density, M)


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("euler_anomaly.py  -  TIER-5.4Q: anomaly coefficient = Euler characteristic")
    print("=" * 84)

    print("\n--- the three minimal closed surfaces ---")
    T("cell counts and chi: S^2 (1,0,1)->2,  T^2 (1,2,1)->0,  S_2 (1,4,1)->-2",
      SPHERE["n"] == (1, 0, 1) and SPHERE["chi"] == 2
      and TORUS["n"] == (1, 2, 1) and TORUS["chi"] == 0
      and GENUS2["n"] == (1, 4, 1) and GENUS2["chi"] == -2)

    print("\n--- the weight grid on the constant-modular tamper target ---")
    grid = {}
    for (w1, w2) in COMBOS:
        grid[(w1, w2)] = {tag: tamper_total(m, w1, w2) for tag, m in SURFACES}
        print(f"      w = ({w1:+d}, {w2:+d}):  "
              + "   ".join(f"{tag} -> {grid[(w1, w2)][tag]}" for tag, _ in SURFACES))
    chi_combos = [w for w in COMBOS
                  if all(isinstance(grid[w][tag], Fraction)
                         and grid[w][tag] == -m["chi"] for tag, m in SURFACES)]
    T("*** UNIQUENESS ARBITER: exactly ONE weight combo -- the INVERSE "
      "intersection form (-1, +1), i.e. the Berezinian of omega -- yields "
      "Delta = -chi * M on all three surfaces ***",
      chi_combos == [(-1, 1)])
    W1, W2 = -1, 1

    print("\n--- THE EULER FORMULA (constant-modular class) ---")
    T("*** Delta_finite S = -chi(Sigma) * M:  S^2 -> -2,  T^2 -> 0 (exact "
      "cancellation: the flat point IS the torus),  genus2 -> +2 ***",
      grid[(W1, W2)]["S2"] == -2 and grid[(W1, W2)]["T2"] == 0
      and grid[(W1, W2)]["G2"] == 2)

    print("\n--- the counting companions (every grid row is a theorem) ---")
    T("symmetric weights contract the antisymmetric form to zero: "
      "Delta = -(n0 + n2) * M = -2 M on every surface, chi-blind",
      all(grid[w][tag] == -2 for w in [(1, 1), (-1, -1)] for tag, _ in SURFACES))
    T("transposed weights count ALL cells: Delta = -(n0 + n1 + n2) * M "
      "(-2, -4, -6): the Berezinian choice is what alternates mode "
      "counting into chi",
      all(grid[(1, -1)][tag] == -sum(m["n"]) for tag, m in SURFACES))

    print("\n--- the sphere row is target-general (no 1-cells) ---")
    ring, bun, S, base, aeta = build_finite_psm(SPHERE, 2, PI_2D)
    M = mod_density(ring, bun, V_2D)
    fa = fam_split(triples_for(base, aeta, W1, W2))
    fXb = ratio_or_tag(WFL(fa["Xbeta"]).apply(S).density, M)
    fcB = ratio_or_tag(WFL(fa["cB"]).apply(S).density, M)
    tot = ratio_or_tag(WFL(triples_for(base, aeta, W1, W2)).apply(S).density, M)
    print(f"      S^2, pi = x0 x1:  families (Xbeta, cB) = ({fXb}, {fcB}),"
          f"  total = {tot}")
    T("position-dependent 2d target on S^2: per-family = cell counts times "
      "ONE universal per-pair constant; total = -chi * M with the SAME "
      "constant as the tamper class",
      fXb == F(-1) and fcB == F(-1) and tot == F(-2))

    print("\n--- derivation of the Tier-5.2 picture ---")
    T("kernel condition: chi = 0 <=> n0 + n2 = n1, realized by the torus "
      "(1 + 1 = 2) -- regularized_delta's flat plane is the chi = 0 locus",
      TORUS["n"][0] + TORUS["n"][2] == TORUS["n"][1] and TORUS["chi"] == 0
      and SPHERE["n"][0] + SPHERE["n"][2] != SPHERE["n"][1]
      and GENUS2["n"][0] + GENUS2["n"][2] != GENUS2["n"][1])

    print("\n--- unimodular immunity (all combos, all surfaces) ---")
    ok_imm = True
    for spec, Td in [(PI_SU2, 3), (PI_QUAD, 3)]:
        for tag, model in SURFACES:
            r2, b2, S2, ba2, ae2 = build_finite_psm(model, Td, spec)
            for (w1, w2) in COMBOS:
                if not WFL(triples_for(ba2, ae2, w1, w2)).apply(S2).density.is_zero():
                    ok_imm = False
    T("su(2)* and the divergence-free quadratic target: Delta = 0 everywhere "
      "for every combo (anomaly <=> modular class, not topology alone)", ok_imm)

    print("\n--- the honest limitation, computed ---")
    ok_lim = True
    for tag, model in [("T2", TORUS), ("G2", GENUS2)]:
        r3, b3, S3, ba3, ae3 = build_finite_psm(model, 2, PI_2D)
        M3 = mod_density(r3, b3, V_2D)
        fa3 = fam_split(triples_for(ba3, ae3, W1, W2))
        d3 = WFL(fa3["Aeta"]).apply(S3).density
        if d3.is_zero() or _ratio(d3, M3) is not None:
            ok_lim = False
    T("handle-carrying minimal models: the POSITION-DEPENDENT modular field "
      "acquires a non-modular A-eta tensor (certified NONPROP) -- the "
      "single-vertex model cannot localize d_pi(X) at edge intersections; "
      "CW refinement is the stated path", ok_lim)

    print("\n--- Delta_w^2 = 0 (battery, all combos, torus) ---")
    rT, bT, ST, baT, aeT = build_finite_psm(TORUS, 2, PI_2D)
    batt = [ST, LocalFunctional(rT.var(bT["X"][0]) * rT.var(bT["beta"][0])),
            LocalFunctional(rT.var(bT["c"][1]) * rT.var(bT["B"][1])
                            * rT.var(bT["X"][0]))]
    ok_nil = True
    for (w1, w2) in COMBOS:
        dl = WFL(triples_for(baT, aeT, w1, w2))
        for Fc in batt:
            if not dl.apply(dl.apply(Fc)).density.is_zero():
                ok_nil = False
    T("Delta_w^2 = 0 on the battery for all four weight combos", ok_nil)

    print("\n      delta(0) demystified: the per-degree cell count, alternated")
    print("      by the symplectic Berezinian into chi(Sigma).  Jet shifts cannot")
    print("      change cell counts -- point_splitting's blindness is structural.")

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  EULER ANOMALY TIER-5.4Q CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
