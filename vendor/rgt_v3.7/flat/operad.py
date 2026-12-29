#!/usr/bin/env python3
from __future__ import annotations
"""operad.py - TIER-4 functor: the endomorphism operad End(V) (exact, over Q).
=========================================================================
An operad abstracts "operations with many inputs and one output" together
with PARTIAL COMPOSITION  f o_i g  (plug g's output into f's i-th input).
The fundamental model is the endomorphism operad

    End(V)(n) = multilinear maps V^{(x) n} -> V,

realized here as exact tensors T[out][i_1..i_n] over Q.  The module
implements partial composition, the symmetric-group action on inputs, and
the unit -- and then VERIFIES THE OPERAD AXIOMS as tensor identities on
generic deterministic operations (no special structure to hide behind):

    unit:        f o_i id = f,    id o_1 f = f
    sequential:  (f o_i g) o_j h = f o_i (g o_{j-i+1} h)     (j inside g)
    parallel:    (f o_i g) o_k h = (f o_{k-q+1} h) o_i g     (k beyond g, q = ar(g))

with TEETH: mixing the two laws fails on generic tensors.

Algebraic structures are then operations satisfying operadic identities:
  * ASSOCIATIVE: the dual-numbers multiplication (hoch's certified tensor)
        satisfies  mu o_1 mu = mu o_2 mu;
  * LIE: the su(2) bracket satisfies antisymmetry  b + b^(12) = 0  and the
        operadic JACOBI  b o_1 b + (b o_1 b)^rho + (b o_1 b)^{rho^2} = 0
        (rho = cyclic input rotation);
  * teeth: the su(2) bracket is NOT associative (b o_1 b != b o_2 b), and a
        non-Jacobi antisymmetric tensor fails the Jacobi sum.

This is the composition substrate for BV-infinity / Koszul duality on top of
bar.py.  Depends on hoch, lie.  Run `python3 operad.py`.
"""

from fractions import Fraction
from itertools import product
from typing import Dict, List, Tuple

from hoch import dual_numbers
from lie import su2

F = Fraction


# ---------------------------------------------------------------------------
# operations as exact tensors
# ---------------------------------------------------------------------------
class Op:
    """A multilinear map V^{(x) n} -> V:  data[(out, inputs_tuple)] = coeff."""

    def __init__(self, dim: int, arity: int, data: Dict = None):
        self.dim = dim
        self.arity = arity
        self.data: Dict[Tuple[int, Tuple[int, ...]], Fraction] = {}
        if data:
            for k, v in data.items():
                v = F(v)
                if v != 0:
                    self.data[k] = v

    def val(self, out: int, ins: Tuple[int, ...]) -> Fraction:
        return self.data.get((out, ins), F(0))

    def add(self, other: "Op") -> "Op":
        out = Op(self.dim, self.arity)
        for k in set(self.data) | set(other.data):
            v = self.data.get(k, F(0)) + other.data.get(k, F(0))
            if v != 0:
                out.data[k] = v
        return out

    def scale(self, c) -> "Op":
        out = Op(self.dim, self.arity)
        for k, v in self.data.items():
            w = F(c) * v
            if w != 0:
                out.data[k] = w
        return out

    def is_zero(self) -> bool:
        return len(self.data) == 0

    def eq(self, other: "Op") -> bool:
        return self.arity == other.arity and self.add(other.scale(-1)).is_zero()

    def act(self, sigma: Tuple[int, ...]) -> "Op":
        """(f^sigma)(x_1..x_n) = f(x_{sigma(1)}, ..., x_{sigma(n)})."""
        out = Op(self.dim, self.arity)
        for t in product(range(self.dim), repeat=self.arity):
            for o in range(self.dim):
                v = self.val(o, tuple(t[s] for s in sigma))
                if v != 0:
                    out.data[(o, t)] = v
        return out


def identity_op(dim: int) -> Op:
    return Op(dim, 1, {(o, (o,)): F(1) for o in range(dim)})


def compose(f: Op, g: Op, i: int) -> Op:
    """Partial composition f o_i g (i is 1-based): arity ar(f)+ar(g)-1."""
    p, q = f.arity, g.arity
    if not (1 <= i <= p):
        raise ValueError("composition slot out of range")
    L = p + q - 1
    out = Op(f.dim, L)
    for t in product(range(f.dim), repeat=L):
        gin = t[i - 1:i - 1 + q]
        rest_pre, rest_post = t[:i - 1], t[i - 1 + q:]
        for o in range(f.dim):
            acc = F(0)
            for m in range(f.dim):
                gv = g.val(m, gin)
                if gv != 0:
                    fv = f.val(o, rest_pre + (m,) + rest_post)
                    if fv != 0:
                        acc += gv * fv
            if acc != 0:
                out.data[(o, t)] = acc
    return out


def generic_op(dim: int, arity: int, seed: int) -> Op:
    """Deterministic 'generic' tensor (no RNG): a fixed arithmetic formula."""
    op = Op(dim, arity)
    for t in product(range(dim), repeat=arity):
        for o in range(dim):
            v = ((seed + 2 * o + sum((j + 3) * x for j, x in enumerate(t))) % 5) - 2
            if v != 0:
                op.data[(o, t)] = F(v)
    return op


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("operad.py  -  TIER-4 endomorphism operad self-test")
    print("=" * 84)

    dim = 2
    f = generic_op(dim, 2, 1)
    g = generic_op(dim, 2, 2)
    h = generic_op(dim, 2, 3)
    e = identity_op(dim)

    print("\n--- operad axioms on GENERIC deterministic tensors ---")
    T("unit: f o_1 id = f and f o_2 id = f",
      compose(f, e, 1).eq(f) and compose(f, e, 2).eq(f))
    T("unit: id o_1 f = f", compose(e, f, 1).eq(f))
    T("sequential associativity: (f o_1 g) o_1 h = f o_1 (g o_1 h)",
      compose(compose(f, g, 1), h, 1).eq(compose(f, compose(g, h, 1), 1)))
    T("sequential associativity: (f o_1 g) o_2 h = f o_1 (g o_2 h)",
      compose(compose(f, g, 1), h, 2).eq(compose(f, compose(g, h, 2), 1)))
    T("parallel associativity: (f o_1 g) o_3 h = (f o_2 h) o_1 g",
      compose(compose(f, g, 1), h, 3).eq(compose(compose(f, h, 2), g, 1)))
    T("teeth: mixing the laws FAILS -- (f o_1 g) o_2 h != (f o_2 h) o_1 g",
      not compose(compose(f, g, 1), h, 2).eq(compose(compose(f, h, 2), g, 1)))

    print("\n--- the associative operad: dual-numbers multiplication (hoch tensor) ---")
    hm, hd = dual_numbers()
    mu = Op(hd, 2, {(k, (i, j)): F(hm[i][j][k])
                    for i in range(hd) for j in range(hd) for k in range(hd)})
    T("mu o_1 mu = mu o_2 mu  (associativity as a TENSOR identity)",
      compose(mu, mu, 1).eq(compose(mu, mu, 2)))

    print("\n--- the Lie operad: the su(2) bracket ---")
    gsu = su2()
    b = Op(3, 2, {(c, (a, bb)): F(gsu.f[a][bb][c])
                  for a in range(3) for bb in range(3) for c in range(3)})
    T("antisymmetry: b + b^(12) = 0", b.add(b.act((1, 0))).is_zero())
    bb1 = compose(b, b, 1)
    rho = (1, 2, 0)                     # cyclic rotation of the three inputs
    jac = bb1.add(bb1.act(rho)).add(bb1.act(rho).act(rho))
    T("*** operadic JACOBI: b o_1 b + cyclic = 0 (su(2)) ***", jac.is_zero())
    T("teeth: su(2) bracket is NOT associative (b o_1 b != b o_2 b)",
      not compose(b, b, 1).eq(compose(b, b, 2)))

    print("\n--- teeth: a non-Jacobi antisymmetric tensor fails the Jacobi sum ---")
    bad = Op(3, 2, {})
    for (i, j, vec) in [(0, 1, (0, 0, 1)), (1, 2, (1, 0, 0)), (2, 0, (1, 0, 0))]:
        for c in range(3):
            if vec[c]:
                bad.data[(c, (i, j))] = F(vec[c])
                bad.data[(c, (j, i))] = F(-vec[c])
    bad1 = compose(bad, bad, 1)
    jbad = bad1.add(bad1.act(rho)).add(bad1.act(rho).act(rho))
    T("non-Jacobi bracket: Jacobi sum != 0 (detected)", not jbad.is_zero())

    print("\n--- equivariance sanity ---")
    sig, tau = (1, 0), (1, 0)
    T("(f^sigma)^tau = f^(sigma o tau) (sample: double swap = identity)",
      f.act(sig).act(tau).eq(f))

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  OPERAD TIER-4 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
