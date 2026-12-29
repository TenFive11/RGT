#!/usr/bin/env python3
from __future__ import annotations
"""klein.py - TIER 0: Klein four-group, GF(4), Belnap four-state substrate.
=========================================================================
The common 4-state algebraic substrate recurring across the project (DNA
bases, 2-qubit/Bell labelings, GF(4), Belnap logic), with HONEST scope:

  * KleinElement: the group Z2 x Z2 (exact, frozen, total order).
  * GF4: the field with 4 elements (addition IS Klein addition; full field
    axioms certified including distributivity and inverses).
  * Belnap: four values T/F/B/N with TWO separate operation layers:
      - k_meet / k_join: the TRUE knowledge-order lattice (N bottom, B top),
        implemented through the bit-pair encoding T=(1,0), F=(0,1), B=(1,1),
        N=(0,0) as componentwise AND/OR.  All lattice axioms (idempotence,
        commutativity, associativity, BOTH absorption laws, distributivity,
        bounds) are certified by exhaustive enumeration.
      - prop_meet / prop_join: the project's conflict/void PROPAGATION rules
        (B dominates / N dominates).  These are commutative idempotent
        semigroup operations, NOT lattice operations (absorption fails),
        and are certified as such -- the earlier hand-off overstated them.
  * Canonical functors: Klein <-> GF4 (an additive isomorphism, the
    homomorphism property is certified, not just the round-trip),
    Klein <-> Belnap, Klein <-> bits, bijective DNA/qubit/Bell labelings.
  * FourStateGrading + classify_anomaly: filtration/metadata helpers for
    cx.py / sseq.py and the Brigade semantic columns.

NOT a coefficient ring for homology (per standing peer ruling): this module
is a semantic grading/label substrate.  klein_combine is the group law and
is named as such (no "tensor product" claim).

Pure stdlib, exact, deterministic.  Run `python3 klein.py`.
"""

from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Klein four-group
# ---------------------------------------------------------------------------
@dataclass(frozen=True, order=True)
class KleinElement:
    a: int
    b: int

    def __post_init__(self):
        if self.a not in (0, 1) or self.b not in (0, 1):
            raise ValueError("KleinElement components must be 0 or 1")

    def __add__(self, other: "KleinElement") -> "KleinElement":
        return KleinElement((self.a + other.a) % 2, (self.b + other.b) % 2)

    def __neg__(self) -> "KleinElement":
        return self

    def __repr__(self) -> str:
        return f"K({self.a},{self.b})"


ZERO, ONE = KleinElement(0, 0), KleinElement(1, 0)
OMEGA, OMEGA_BAR = KleinElement(0, 1), KleinElement(1, 1)
KLEIN_ELEMENTS: List[KleinElement] = [ZERO, ONE, OMEGA, OMEGA_BAR]


def klein_combine(x: KleinElement, y: KleinElement) -> KleinElement:
    """The group law (NOT a tensor product)."""
    return x + y


# ---------------------------------------------------------------------------
# GF(4)
# ---------------------------------------------------------------------------
_GF4_MUL = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]

@dataclass(frozen=True)
class GF4:
    val: int

    def __post_init__(self):
        if self.val not in (0, 1, 2, 3):
            raise ValueError("GF4 value must be in {0,1,2,3}")

    def __add__(self, o: "GF4") -> "GF4":
        return GF4(self.val ^ o.val)

    def __mul__(self, o: "GF4") -> "GF4":
        return GF4(_GF4_MUL[self.val][o.val])

    def __repr__(self) -> str:
        return {0: "0", 1: "1", 2: "w", 3: "w+1"}[self.val]


GF4_ALL = [GF4(i) for i in range(4)]


# ---------------------------------------------------------------------------
# Belnap: knowledge lattice (true) + propagation rules (project-specific)
# ---------------------------------------------------------------------------
class Belnap(Enum):
    T = (1, 0)   # told true only
    F = (0, 1)   # told false only
    B = (1, 1)   # both / conflict / overconstrained
    N = (0, 0)   # neither / void / decoupled

    def k_meet(self, o: "Belnap") -> "Belnap":
        """Knowledge-order meet (greatest lower bound): bitwise AND."""
        return Belnap((self.value[0] & o.value[0], self.value[1] & o.value[1]))

    def k_join(self, o: "Belnap") -> "Belnap":
        """Knowledge-order join (least upper bound): bitwise OR."""
        return Belnap((self.value[0] | o.value[0], self.value[1] | o.value[1]))

    def __repr__(self) -> str:
        return self.name


def prop_meet(x: Belnap, y: Belnap) -> Belnap:
    """Conflict propagation: B dominates; equal values persist; else N.
    Commutative idempotent semigroup op -- NOT a lattice meet."""
    if x is Belnap.B or y is Belnap.B:
        return Belnap.B
    return x if x is y else Belnap.N


def prop_join(x: Belnap, y: Belnap) -> Belnap:
    """Void propagation: N dominates; equal values persist; else B.
    Commutative idempotent semigroup op -- NOT a lattice join."""
    if x is Belnap.N or y is Belnap.N:
        return Belnap.N
    return x if x is y else Belnap.B


# ---------------------------------------------------------------------------
# Functors / labelings
# ---------------------------------------------------------------------------
KLEIN_TO_BELNAP: Dict[KleinElement, Belnap] = {
    ZERO: Belnap.T, ONE: Belnap.F, OMEGA: Belnap.B, OMEGA_BAR: Belnap.N}
BELNAP_TO_KLEIN = {v: k for k, v in KLEIN_TO_BELNAP.items()}
KLEIN_TO_DNA = {ZERO: "A", ONE: "T", OMEGA: "C", OMEGA_BAR: "G"}
KLEIN_TO_QUBIT = {ZERO: "|00>", ONE: "|01>", OMEGA: "|10>", OMEGA_BAR: "|11>"}
KLEIN_TO_BELL = {ZERO: "Phi+", ONE: "Phi-", OMEGA: "Psi+", OMEGA_BAR: "Psi-"}


def klein_to_gf4(k: KleinElement) -> GF4:
    return GF4(k.a + 2 * k.b)

def gf4_to_klein(g: GF4) -> KleinElement:
    return KleinElement(g.val & 1, (g.val >> 1) & 1)

def klein_to_belnap(k: KleinElement) -> Belnap:
    return KLEIN_TO_BELNAP[k]

def belnap_to_klein(b: Belnap) -> KleinElement:
    return BELNAP_TO_KLEIN[b]

def klein_to_bits(k: KleinElement) -> Tuple[int, int]:
    return (k.a, k.b)

def bits_to_klein(bits: Tuple[int, int]) -> KleinElement:
    return KleinElement(*bits)


# ---------------------------------------------------------------------------
# Grading / classification helpers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FourStateGrading:
    level: Belnap

    _ORDER = {Belnap.T: 0, Belnap.F: 1, Belnap.B: 2, Belnap.N: 3}

    def __lt__(self, other: "FourStateGrading") -> bool:
        return self._ORDER[self.level] < self._ORDER[other.level]


def as_grading(b: Belnap) -> FourStateGrading:
    return FourStateGrading(b)


def classify_anomaly(anisotropy: float, bound_drop: bool,
                     constraint_collision: bool = False) -> Belnap:
    if constraint_collision or anisotropy > 1.4:
        return Belnap.B
    if bound_drop:
        return Belnap.N
    return Belnap.T


# ===========================================================================
# SELF-TEST
# ===========================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    K, BV = KLEIN_ELEMENTS, list(Belnap)

    print("=" * 78)
    print("klein.py  -  TIER 0: Klein four / GF(4) / Belnap substrate")
    print("=" * 78)

    print("\n--- Klein group (exhaustive axioms) ---")
    T("closure", all(isinstance(x + y, KleinElement) for x, y in product(K, K)))
    T("associativity (all 64 triples)",
      all((x + y) + z == x + (y + z) for x, y, z in product(K, K, K)))
    T("identity and self-inverse", all(x + ZERO == x and x + x == ZERO for x in K))
    T("commutativity", all(x + y == y + x for x, y in product(K, K)))
    T("order 4, all distinct", len(set(K)) == 4)

    print("\n--- GF(4) field axioms (exhaustive) ---")
    G = GF4_ALL
    T("addition is Klein addition (XOR), associative + commutative",
      all((x + y) + z == x + (y + z) and x + y == y + x
          for x, y, z in product(G, G, G)))
    T("multiplication associative + commutative",
      all((x * y) * z == x * (y * z) and x * y == y * x
          for x, y, z in product(G, G, G)))
    T("distributivity x*(y+z) == x*y + x*z (all 64)",
      all(x * (y + z) == x * y + x * z for x, y, z in product(G, G, G)))
    T("multiplicative identity and inverses for nonzero",
      all(x * GF4(1) == x for x in G)
      and all(any(x * y == GF4(1) for y in G) for x in G if x.val != 0))
    T("Frobenius: squaring permutes the field, fixes prime subfield",
      sorted((x * x).val for x in G) == [0, 1, 2, 3]
      and GF4(0) * GF4(0) == GF4(0) and GF4(1) * GF4(1) == GF4(1))

    print("\n--- Belnap KNOWLEDGE lattice (true lattice, exhaustive) ---")
    T("k_meet/k_join idempotent + commutative",
      all(b.k_meet(b) is b and b.k_join(b) is b for b in BV)
      and all(x.k_meet(y) is y.k_meet(x) and x.k_join(y) is y.k_join(x)
              for x, y in product(BV, BV)))
    T("k_meet/k_join associative (all 64 triples each)",
      all(x.k_meet(y.k_meet(z)) is (x.k_meet(y)).k_meet(z)
          and x.k_join(y.k_join(z)) is (x.k_join(y)).k_join(z)
          for x, y, z in product(BV, BV, BV)))
    T("BOTH absorption laws hold (the lattice test the old ops failed)",
      all(x.k_meet(x.k_join(y)) is x and x.k_join(x.k_meet(y)) is x
          for x, y in product(BV, BV)))
    T("distributivity over the knowledge order",
      all(x.k_meet(y.k_join(z)) is (x.k_meet(y)).k_join(x.k_meet(z))
          for x, y, z in product(BV, BV, BV)))
    T("N is bottom, B is top",
      all(Belnap.N.k_meet(b) is Belnap.N and Belnap.B.k_join(b) is Belnap.B
          and Belnap.N.k_join(b) is b and Belnap.B.k_meet(b) is b for b in BV))

    print("\n--- propagation rules (semigroup, NOT lattice -- certified as such) ---")
    T("prop_meet/prop_join idempotent + commutative + associative",
      all(prop_meet(b, b) is b and prop_join(b, b) is b for b in BV)
      and all(prop_meet(x, y) is prop_meet(y, x)
              and prop_join(x, y) is prop_join(y, x) for x, y in product(BV, BV))
      and all(prop_meet(x, prop_meet(y, z)) is prop_meet(prop_meet(x, y), z)
              and prop_join(x, prop_join(y, z)) is prop_join(prop_join(x, y), z)
              for x, y, z in product(BV, BV, BV)))
    T("B dominates prop_meet; N dominates prop_join",
      all(prop_meet(Belnap.B, b) is Belnap.B
          and prop_join(Belnap.N, b) is Belnap.N for b in BV))
    T("absorption FAILS for propagation ops (hence not a lattice)",
      prop_meet(Belnap.T, prop_join(Belnap.T, Belnap.F)) is not Belnap.T)

    print("\n--- functors and labelings ---")
    T("Klein <-> GF4 round-trip", all(gf4_to_klein(klein_to_gf4(k)) == k for k in K))
    T("klein_to_gf4 is an ADDITIVE HOMOMORPHISM (all 16 pairs)",
      all(klein_to_gf4(x + y) == klein_to_gf4(x) + klein_to_gf4(y)
          for x, y in product(K, K)))
    T("Klein <-> Belnap and Klein <-> bits round-trips",
      all(belnap_to_klein(klein_to_belnap(k)) == k for k in K)
      and all(bits_to_klein(klein_to_bits(k)) == k for k in K))
    T("DNA / qubit / Bell labelings bijective",
      all(len(set(d.values())) == 4
          for d in (KLEIN_TO_DNA, KLEIN_TO_QUBIT, KLEIN_TO_BELL)))

    print("\n--- grading / classifier / combine ---")
    T("FourStateGrading strict order T < F < B < N",
      as_grading(Belnap.T) < as_grading(Belnap.F) < as_grading(Belnap.B)
      < as_grading(Belnap.N))
    T("classify_anomaly: collision/aniso -> B, bound drop -> N, else T",
      classify_anomaly(1.5, False) is Belnap.B
      and classify_anomaly(1.0, False, True) is Belnap.B
      and classify_anomaly(1.0, True) is Belnap.N
      and classify_anomaly(1.0, False) is Belnap.T)
    T("klein_combine is the group law (named honestly)",
      all(klein_combine(x, y) == x + y for x, y in product(K, K)))

    nn = sum(R)
    print("\n" + "=" * 78)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  KLEIN TIER-0 CERTIFIED" if nn == len(R) else "   -  SOME FAILED"))
    print("=" * 78)
    return nn == len(R)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
