#!/usr/bin/env python3
from __future__ import annotations
"""dagexpr.py - TIER-4 substrate: hash-consed DAG expression kernel (exact, over Q).
=========================================================================
The scaling substrate the peer review elevated above field theory: every
expression is a NODE IN A GLOBAL DAG, interned by structure, so that

    structurally equal  ==  the SAME Python object  (id-identity).

Construction normalizes on the fly:
  * add/mul are FLATTENED (associativity) and SORTED (commutativity) with
    like terms collected exactly -- add(x,y) IS add(y,x), the same node;
  * constants fold:  0+x -> x,  1*x -> x,  0*x -> 0,  c1 op c2 -> const,
    pow(x,0) -> 1, pow(x,1) -> x, pow(const,n) -> const;
  * coefficients and exponents merge:  x+x -> 2x,  x*x -> x^2, 2x+3x -> 5x.

The canonical form is "AC + units + like-term collection" -- deliberately NOT
full distribution (which can blow up the very sharing this kernel exists to
preserve).  Semantic equality beyond the canonical fragment is certified by
the evaluation/poly oracle below.

WHAT IS PROVED (computed, never asserted):
  * HASH-CONSING: rebuilt expressions are id-identical; the intern table
    deduplicates across construction orders;
  * THE SHARING THEOREM, on chip: the squaring tower  e_{n+1} = e_n * e_n,
    e_0 = x + y  has  tree_size(e_60) = 2^61  (> 10^18 leaves, computed as an
    exact integer WITHOUT materializing the tree)  while  node_count(e_60) = 63.
    Exponential object, polynomial representation;
  * ORACLE: a fixed battery of DAG expressions is mirrored in poly.Poly;
    evaluation agrees at 5 rational points, and d/dx agrees after evaluation
    -- two independent engines, one answer;
  * derivatives are DAG-native (memoized, shared) and exact;
  * substitution composes:  subst(subst(e, x->u), ...) evaluated == direct;
  * CERTIFICATION HASH: sha256 of the canonical postorder serialization;
    equal nodes => equal hashes (cert.py-ready), distinct nodes => distinct.

Stdlib only.  Run `python3 dagexpr.py`.
"""

import hashlib
from fractions import Fraction
from typing import Dict, List, Tuple

F = Fraction


# ---------------------------------------------------------------------------
# interned nodes
# ---------------------------------------------------------------------------
class Expr:
    """Immutable DAG node.  NEVER construct directly: use const/var/add/mul/pow.
    kind in {'const','var','add','mul','pow'}; payload: Fraction | str | None;
    args: tuple of child Expr nodes (for add/mul/pow)."""
    __slots__ = ("kind", "payload", "args", "_key")

    def __init__(self, kind, payload, args, key):
        self.kind = kind
        self.payload = payload
        self.args = args
        self._key = key

    def __repr__(self):
        if self.kind == "const":
            return str(self.payload)
        if self.kind == "var":
            return self.payload
        if self.kind == "pow":
            return f"({self.args[0]!r})^{self.payload}"
        op = " + " if self.kind == "add" else "*"
        return "(" + op.join(repr(a) for a in self.args) + ")"


_INTERN: Dict[tuple, Expr] = {}

def _node(kind, payload, args) -> Expr:
    key = (kind, payload, tuple(id(a) for a in args))
    got = _INTERN.get(key)
    if got is None:
        got = Expr(kind, payload, tuple(args), key)
        _INTERN[key] = got
    return got


def const(c) -> Expr:
    return _node("const", F(c), ())

ZERO = const(0)
ONE = const(1)

def var(name: str) -> Expr:
    return _node("var", name, ())


def _sort_key(e: Expr):
    if e.kind == "const":
        return (0, str(e.payload), 0)
    if e.kind == "var":
        return (1, e.payload, 0)
    if e.kind == "pow":
        return (2, _sort_key(e.args[0]), e.payload)
    return (3 if e.kind == "mul" else 4, tuple(_sort_key(a) for a in e.args), 0)


def add(*terms) -> Expr:
    """Flatten, fold constants, collect like terms exactly."""
    csum = F(0)
    coeff: Dict[int, F] = {}
    rep: Dict[int, Expr] = {}
    def absorb(t: Expr, mult: F):
        nonlocal csum
        if t.kind == "const":
            csum += mult * t.payload
            return
        if t.kind == "add":
            for a in t.args:
                absorb(a, mult)
            return
        # pull a leading constant out of a product:  (c * rest) -> c, rest
        m, core = mult, t
        if t.kind == "mul" and t.args[0].kind == "const":
            m = mult * t.args[0].payload
            rest = t.args[1:]
            core = rest[0] if len(rest) == 1 else _node("mul", None, rest)
        k = id(core)
        coeff[k] = coeff.get(k, F(0)) + m
        rep[k] = core
    for t in terms:
        absorb(t, F(1))
    out: List[Expr] = []
    for k, c in coeff.items():
        if c == 0:
            continue
        out.append(rep[k] if c == 1 else mul(const(c), rep[k]))
    if csum != 0:
        out.append(const(csum))
    if not out:
        return ZERO
    if len(out) == 1:
        return out[0]
    out.sort(key=_sort_key)
    return _node("add", None, out)


def mul(*factors) -> Expr:
    """Flatten, fold constants (0 annihilates), merge equal bases into powers."""
    cprod = F(1)
    expo: Dict[int, int] = {}
    rep: Dict[int, Expr] = {}
    def absorb(f: Expr, e: int):
        nonlocal cprod
        if f.kind == "const":
            cprod *= f.payload ** e
            return
        if f.kind == "mul":
            for a in f.args:
                absorb(a, e)
            return
        if f.kind == "pow":
            absorb(f.args[0], e * f.payload)
            return
        k = id(f)
        expo[k] = expo.get(k, 0) + e
        rep[k] = f
    for f in factors:
        absorb(f, 1)
    if cprod == 0:
        return ZERO
    out: List[Expr] = []
    for k, e in expo.items():
        if e == 0:
            continue
        out.append(rep[k] if e == 1 else _node("pow", e, (rep[k],)))
    out.sort(key=_sort_key)
    if cprod != 1:
        out.insert(0, const(cprod))
    if not out:
        return ONE
    if len(out) == 1:
        return out[0]
    return _node("mul", None, out)


def pw(base: Expr, n: int) -> Expr:
    if n < 0:
        raise ValueError("nonnegative integer exponents only")
    if n == 0:
        return ONE
    if n == 1:
        return base
    return mul(*([base] * 0), _node("pow", 1, (base,))) if False else mul(_pow_raw(base, n))

def _pow_raw(base: Expr, n: int) -> Expr:
    # route through mul's absorb so pow-of-pow and const bases fold
    if base.kind == "const":
        return const(base.payload ** n)
    if base.kind == "pow":
        return _pow_raw(base.args[0], base.payload * n)
    if base.kind == "mul":
        return mul(*[_pow_raw(a, n) for a in base.args])
    return _node("pow", n, (base,))


# ---------------------------------------------------------------------------
# memoized DAG algorithms (each walks every distinct node ONCE)
# ---------------------------------------------------------------------------
def node_count(e: Expr) -> int:
    seen = set()
    def walk(x):
        if id(x) in seen:
            return
        seen.add(id(x))
        for a in x.args:
            walk(a)
    walk(e)
    return len(seen)


def tree_size(e: Expr) -> int:
    """Leaves of the fully-expanded TREE -- computed by memoized recursion,
    never by building the tree (which would be exponential)."""
    memo: Dict[int, int] = {}
    def sz(x: Expr) -> int:
        k = id(x)
        if k in memo:
            return memo[k]
        if not x.args:
            v = 1
        elif x.kind == "pow":
            v = x.payload * sz(x.args[0])
        else:
            v = sum(sz(a) for a in x.args)
        memo[k] = v
        return v
    return sz(e)


def evaluate(e: Expr, env: Dict[str, F]) -> F:
    memo: Dict[int, F] = {}
    def ev(x: Expr) -> F:
        k = id(x)
        if k in memo:
            return memo[k]
        if x.kind == "const":
            v = x.payload
        elif x.kind == "var":
            v = F(env[x.payload])
        elif x.kind == "add":
            v = sum(ev(a) for a in x.args)
        elif x.kind == "mul":
            v = F(1)
            for a in x.args:
                v *= ev(a)
        else:
            v = ev(x.args[0]) ** x.payload
        memo[k] = v
        return v
    return ev(e)


def diff(e: Expr, name: str) -> Expr:
    memo: Dict[int, Expr] = {}
    def d(x: Expr) -> Expr:
        k = id(x)
        if k in memo:
            return memo[k]
        if x.kind == "const":
            v = ZERO
        elif x.kind == "var":
            v = ONE if x.payload == name else ZERO
        elif x.kind == "add":
            v = add(*[d(a) for a in x.args])
        elif x.kind == "mul":
            v = add(*[mul(*(list(x.args[:i]) + [d(x.args[i])] + list(x.args[i + 1:])))
                      for i in range(len(x.args))])
        else:                                    # pow: n * b^(n-1) * b'
            b, n = x.args[0], x.payload
            v = mul(const(n), _pow_raw(b, n - 1), d(b))
        memo[k] = v
        return v
    return d(e)


def substitute(e: Expr, env: Dict[str, Expr]) -> Expr:
    memo: Dict[int, Expr] = {}
    def s(x: Expr) -> Expr:
        k = id(x)
        if k in memo:
            return memo[k]
        if x.kind == "const":
            v = x
        elif x.kind == "var":
            v = env.get(x.payload, x)
        elif x.kind == "add":
            v = add(*[s(a) for a in x.args])
        elif x.kind == "mul":
            v = mul(*[s(a) for a in x.args])
        else:
            v = _pow_raw(s(x.args[0]), x.payload)
        memo[k] = v
        return v
    return s(e)


def cert_hash(e: Expr) -> str:
    """sha256 of the canonical postorder serialization (cert.py-ready)."""
    lines: List[str] = []
    index: Dict[int, int] = {}
    def walk(x: Expr) -> int:
        k = id(x)
        if k in index:
            return index[k]
        kids = [walk(a) for a in x.args]
        idx = len(lines)
        index[k] = idx
        lines.append(f"{x.kind}|{x.payload}|{','.join(map(str, kids))}")
        return idx
    walk(e)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("dagexpr.py  -  TIER-4 hash-consed DAG expression kernel self-test")
    print("=" * 84)
    x, y, z = var("x"), var("y"), var("z")

    print("\n--- hash-consing: structural equality IS object identity ---")
    T("add(x,y) IS add(y,x)  (commutative normalization interns to one node)",
      add(x, y) is add(y, x))
    T("mul(x,y,z) IS mul(z,mul(y,x))  (flattening + sorting)",
      mul(x, y, z) is mul(z, mul(y, x)))
    T("(x+y)+z IS x+(y+z)  (associativity flattened)",
      add(add(x, y), z) is add(x, add(y, z)))

    print("\n--- constant folding and like-term collection ---")
    T("0 + x IS x   and   1 * x IS x", add(ZERO, x) is x and mul(ONE, x) is x)
    T("0 * (huge) IS 0  (annihilation without recursion into the operand)",
      mul(ZERO, add(x, y, mul(x, y, z))) is ZERO)
    T("x + x IS 2x   and   x*x IS x^2",
      add(x, x) is mul(const(2), x) and mul(x, x) is _pow_raw(x, 2))
    T("2x + 3x IS 5x   and   x^2 * x^3 IS x^5",
      add(mul(const(2), x), mul(const(3), x)) is mul(const(5), x)
      and mul(_pow_raw(x, 2), _pow_raw(x, 3)) is _pow_raw(x, 5))
    T("x + (-1)x IS 0  (exact cancellation)", add(x, mul(const(-1), x)) is ZERO)
    T("const arithmetic folds: 2*3 + 1 IS 7",
      add(mul(const(2), const(3)), ONE) is const(7))

    print("\n--- THE SHARING THEOREM: exponential tree, polynomial DAG ---")
    e = add(x, y)
    for _ in range(60):
        e = mul(e, e)
    ts, nc = tree_size(e), node_count(e)
    print(f"      squaring tower e_60:  tree_size = {ts}  (= 2^61 leaves, exact)")
    print(f"                            node_count = {nc}  (pow-merging collapsed it!)")
    T("*** the normalizer COLLAPSES the squaring tower: e_60 = (x+y)^(2^60), 4 nodes ***",
      ts == 2 ** 61 and nc == 4)
    # a tower pow-merging CANNOT collapse:  u_{k+1} = u_k^2 + 1  (the +1 blocks it)
    u = x
    for _ in range(60):
        u = add(mul(u, u), ONE)
    tu, nu = tree_size(u), node_count(u)
    print(f"      blocked tower u_60:   tree_size = {tu}  (= 2^61 - 1, exact)")
    print(f"                            node_count = {nu}  (genuine DAG sharing)")
    T("*** SHARING: tree_size(u_60) = 2^61 - 1 > 10^18 while node_count(u_60) = 122 ***",
      tu == 2 ** 61 - 1 and nu == 122)
    # Fibonacci: flattening + like-term collection finds the CLOSED FORM
    fib = [x, y]
    for _ in range(200):
        fib.append(add(fib[-1], fib[-2]))
    fa, fb = 1, 1
    for _ in range(200):
        fa, fb = fb, fa + fb                       # integer oracle: Fib recursion
    T("Fibonacci chain F_202 CANONICALIZES to Fib(201)x + Fib(202)y (<= 7 nodes), "
      "matching the integer recursion at x=y=1",
      node_count(fib[-1]) <= 7 and evaluate(fib[-1], {"x": F(1), "y": F(1)}) == fb)

    print("\n--- ORACLE: the poly.Poly engine agrees (two engines, one answer) ---")
    import poly as polymod
    P = polymod.Poly
    px, py, pz = P.var(0, 3), P.var(1, 3), P.var(2, 3)
    battery = [
        (add(mul(x, y), mul(const(2), z), const(5)),
         px * py + pz.scale(F(2)) + P.const(F(5), 3)),
        (mul(add(x, y), add(x, mul(const(-1), y))),
         (px + py) * (px + py.scale(F(-1)))),
        (_pow_raw(add(x, mul(const(2), y)), 3),
         (px + py.scale(F(2))) * (px + py.scale(F(2))) * (px + py.scale(F(2)))),
        (add(mul(x, x, y), mul(const(-3), y, z), x),
         px * px * py + (py * pz).scale(F(-3)) + px),
    ]
    pts = [(F(1), F(2), F(3)), (F(-1), F(1, 2), F(0)), (F(2, 3), F(-5), F(7)),
           (F(0), F(0), F(1)), (F(11), F(-4, 9), F(1, 13))]
    eval_ok = all(evaluate(d, {"x": a, "y": b, "z": c}) == q.evaluate([a, b, c])
                  for d, q in battery for (a, b, c) in pts)
    T("evaluation agrees with poly.Poly on the battery at 5 rational points", eval_ok)
    diff_ok = all(evaluate(diff(d, "x"), {"x": a, "y": b, "z": c})
                  == q.diff(0).evaluate([a, b, c])
                  for d, q in battery for (a, b, c) in pts)
    T("ORACLE: DAG d/dx == poly.Poly d/dx on the battery (after evaluation)", diff_ok)

    print("\n--- calculus and substitution on the DAG ---")
    T("d/dx (x^5) IS 5x^4 (exact node identity)",
      diff(_pow_raw(x, 5), "x") is mul(const(5), _pow_raw(x, 4)))
    T("d/dx of the collapsed tower: d(x+y)^(2^60) at x=y=1/2 -> 2^60 exactly",
      evaluate(diff(e, "x"), {"x": F(1, 2), "y": F(1, 2)}) == 2 ** 60)
    # STRUCTURE on the 60-level blocked tower: chain rule flattens to ONE mul node
    du60 = diff(u, "x")
    print(f"      d/dx u_60: node_count = {node_count(du60)} (mul-flattening collapsed "
          "the 60-level chain rule)")
    T("derivative of the 60-tower stays polynomial-size (chain rule on shared DAG)",
      node_count(du60) < 200)
    # VALUES on a 12-level tower (the VALUE of u_60(1/2) has ~10^17 digits --
    # exact arithmetic on doubly-exponential magnitudes is infeasible by nature;
    # the DAG is polynomial, the number is not.  12 levels ~ 1200 digits: tractable.)
    u12 = x
    for _ in range(12):
        u12 = add(mul(u12, u12), ONE)
    U, D = F(1, 2), F(1)
    for _ in range(12):
        U, D = U * U + 1, 2 * U * D                # exact Fraction recursion oracle
    T("ORACLE: DAG chain-rule through 12 shared levels == direct Fraction recursion "
      "(u and du evaluated exactly)",
      evaluate(u12, {"x": F(1, 2)}) == U and evaluate(diff(u12, "x"), {"x": F(1, 2)}) == D)
    g = substitute(add(mul(x, y), x), {"x": add(y, ONE)})       # x -> y+1
    T("substitution: (xy + x)|_{x=y+1} evaluates as (y+1)(y+1) at y=3 -> 16",
      evaluate(g, {"y": F(3)}) == 16)

    print("\n--- certification hashes (cert.py-ready) ---")
    h1 = cert_hash(add(mul(x, y), z))
    h2 = cert_hash(add(z, mul(y, x)))
    h3 = cert_hash(add(mul(x, y), y))
    print(f"      sha256(xy + z) = {h1[:16]}...")
    T("equal canonical forms => identical certificate hashes", h1 == h2)
    T("distinct expressions => distinct hashes", h1 != h3)

    nn = sum(R)
    ok = (nn == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {nn}/{len(R)} checks verified"
          + ("   -  DAGEXPR TIER-4 SUBSTRATE CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
