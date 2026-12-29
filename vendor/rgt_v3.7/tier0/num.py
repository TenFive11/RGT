#!/usr/bin/env python3
from __future__ import annotations
"""num.py - TIER-0 substrate: exact number theory.
=========================================================================
Exact integer / modular number theory, the arithmetic substrate for the
Riemann (rh_tools), Birch-Swinnerton-Dyer, and Langlands lines of the suite.

Provides, all exact (Python bignums + fractions.Fraction):
    egcd, modinv, crt                Bezout, modular inverse, Chinese Remainder
    euler_phi, mobius, divisors      multiplicative arithmetic functions
    is_prime, factorize              deterministic primality + trial factoring
    jacobi                           the Jacobi/Legendre symbol (quadratic character)
    EllipticCurve(a,b,p)             y^2 = x^3 + a x + b over GF(p): the group law
    euler_product / smooth_sum       the finite Euler-product identity for zeta

Verified (exact):
  - egcd gives a Bezout identity;  CRT reconstructs (2 mod 3, 3 mod 5, 2 mod 7) = 23;
  - Σ_{d|n} φ(d) = n  and  Σ_{d|n} μ(d) = [n=1];
  - Fermat's little theorem a^{p-1} ≡ 1 (mod p);
  - Jacobi symbol is completely multiplicative and matches quadratic reciprocity;
  - elliptic-curve points form an ABELIAN GROUP (associativity checked on ALL points,
    identity = point at infinity, inverses) — the headline "real maths" result;
  - the Euler product Π_{p≤P}(1-p^{-s})^{-1} equals the sum of n^{-s} over P-smooth n.

Run `python3 num.py`.
"""

from fractions import Fraction
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Basic modular arithmetic
# ---------------------------------------------------------------------------
def egcd(a: int, b: int) -> Tuple[int, int, int]:
    """Extended Euclid: return (g, x, y) with a*x + b*y = g = gcd(a,b)."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    return old_r, old_s, old_t

def modinv(a: int, n: int) -> int:
    g, x, _ = egcd(a % n, n)
    if g != 1:
        raise ValueError(f"{a} not invertible mod {n}")
    return x % n

def crt(residues: List[int], moduli: List[int]) -> int:
    """Chinese Remainder Theorem: smallest x ≥ 0 with x ≡ residues[i] (mod moduli[i])."""
    x, M = 0, 1
    for m in moduli:
        M *= m
    for ai, mi in zip(residues, moduli):
        Mi = M // mi
        x = (x + ai * Mi * modinv(Mi, mi)) % M
    return x


# ---------------------------------------------------------------------------
# Arithmetic functions
# ---------------------------------------------------------------------------
def factorize(n: int) -> List[Tuple[int, int]]:
    """Trial-division factorization: [(p, e), ...]."""
    n = abs(n)
    out = []
    d = 2
    while d * d <= n:
        if n % d == 0:
            e = 0
            while n % d == 0:
                n //= d; e += 1
            out.append((d, e))
        d += 1 if d == 2 else 2
    if n > 1:
        out.append((n, 1))
    return out

def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin (valid for n < 3.3e24 with these witnesses)."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2; r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True

def divisors(n: int) -> List[int]:
    n = abs(n)
    out = [d for d in range(1, n + 1) if n % d == 0]
    return out

def euler_phi(n: int) -> int:
    """Euler's totient via the product formula."""
    result = n
    for p, _ in factorize(n):
        result -= result // p
    return result

def mobius(n: int) -> int:
    if n == 1:
        return 1
    f = factorize(n)
    if any(e > 1 for _, e in f):
        return 0
    return (-1) ** len(f)


# ---------------------------------------------------------------------------
# Quadratic character (Jacobi / Legendre symbol)
# ---------------------------------------------------------------------------
def jacobi(a: int, n: int) -> int:
    """Jacobi symbol (a/n) for odd n > 0; for prime n this is the Legendre symbol."""
    assert n > 0 and n % 2 == 1
    a %= n
    result = 1
    while a != 0:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


# ---------------------------------------------------------------------------
# Elliptic curves over GF(p):  y^2 = x^3 + a x + b
# ---------------------------------------------------------------------------
class EllipticCurve:
    """y^2 = x^3 + a x + b over GF(p), p prime, nonsingular (4a^3 + 27b^2 ≠ 0)."""

    def __init__(self, a: int, b: int, p: int):
        assert is_prime(p) and p > 3
        self.a, self.b, self.p = a % p, b % p, p
        if (4 * self.a ** 3 + 27 * self.b ** 2) % p == 0:
            raise ValueError("singular curve (discriminant = 0)")
        self.O = None     # point at infinity (identity)

    def is_on(self, P) -> bool:
        if P is None:
            return True
        x, y = P
        return (y * y - (x ** 3 + self.a * x + self.b)) % self.p == 0

    def neg(self, P):
        if P is None:
            return None
        x, y = P
        return (x, (-y) % self.p)

    def add(self, P, Q):
        """The chord-tangent group law."""
        if P is None:
            return Q
        if Q is None:
            return P
        p = self.p
        x1, y1 = P
        x2, y2 = Q
        if x1 == x2 and (y1 + y2) % p == 0:
            return None                              # P + (-P) = O
        if P == Q:
            m = (3 * x1 * x1 + self.a) * modinv(2 * y1, p) % p
        else:
            m = (y2 - y1) * modinv((x2 - x1) % p, p) % p
        x3 = (m * m - x1 - x2) % p
        y3 = (m * (x1 - x3) - y1) % p
        return (x3, y3)

    def points(self) -> List:
        """All affine points plus O (small p)."""
        pts = [None]
        for x in range(self.p):
            rhs = (x ** 3 + self.a * x + self.b) % self.p
            for y in range(self.p):
                if (y * y) % self.p == rhs:
                    pts.append((x, y))
        return pts

    def order(self) -> int:
        return len(self.points())


# ---------------------------------------------------------------------------
# Euler product identity for the Riemann zeta function
# ---------------------------------------------------------------------------
def euler_product(primes: List[int], s: int) -> Fraction:
    """Π_{p in primes} (1 - p^{-s})^{-1}  (the full/infinite Euler factor), exact."""
    prod = Fraction(1)
    for p in primes:
        prod *= Fraction(p ** s, p ** s - 1)
    return prod

def euler_product_truncated(primes: List[int], s: int, max_exp: int) -> Fraction:
    """Π_{p in primes} Σ_{k=0}^{max_exp} p^{-ks}  (geometric series truncated at max_exp)."""
    prod = Fraction(1)
    for p in primes:
        prod *= sum(Fraction(1, p ** (s * k)) for k in range(max_exp + 1))
    return prod

def smooth_sum(primes: List[int], s: int, max_exp: int) -> Fraction:
    """Σ 1/n^s over n = Π p^{e_p} with each exponent 0 ≤ e_p ≤ max_exp.
    The exact finite Euler identity:  smooth_sum = euler_product_truncated."""
    from itertools import product as iproduct
    total = Fraction(0)
    for exps in iproduct(range(max_exp + 1), repeat=len(primes)):
        n = 1
        for p, e in zip(primes, exps):
            n *= p ** e
        total += Fraction(1, n ** s)
    return total


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("num.py  -  TIER-0 number theory self-test")
    print("=" * 84)

    print("\n--- modular arithmetic ---")
    g, x, y = egcd(240, 46)
    T("egcd(240,46): Bezout 240x + 46y = gcd", 240 * x + 46 * y == g and g == 2)
    T("modinv(3, 7) = 5 (3·5 = 15 ≡ 1)", modinv(3, 7) == 5)
    T("CRT (2 mod 3, 3 mod 5, 2 mod 7) = 23", crt([2, 3, 2], [3, 5, 7]) == 23)

    print("\n--- arithmetic functions ---")
    T("euler_phi(12) = 4", euler_phi(12) == 4)
    T("euler_phi(p) = p-1 for prime p=13", euler_phi(13) == 12)
    T("Σ_{d|n} φ(d) = n  for n=12", sum(euler_phi(d) for d in divisors(12)) == 12)
    T("Σ_{d|n} μ(d) = [n=1]  (n=1 and n=30)",
      sum(mobius(d) for d in divisors(1)) == 1 and sum(mobius(d) for d in divisors(30)) == 0)
    T("μ(30) = -1 (3 prime factors, squarefree)", mobius(30) == -1)
    T("μ(12) = 0 (not squarefree)", mobius(12) == 0)

    print("\n--- primality & factorization ---")
    T("is_prime: 97 prime, 91 = 7·13 composite", is_prime(97) and not is_prime(91))
    T("factorize(360) = 2^3·3^2·5", factorize(360) == [(2, 3), (3, 2), (5, 1)])
    T("Fermat little theorem a^(p-1) ≡ 1 mod p (a=2,p=97)", pow(2, 96, 97) == 1)

    print("\n--- Jacobi / Legendre symbol (quadratic character) ---")
    T("(2/7) = 1 (2 is a QR mod 7: 3^2=2)", jacobi(2, 7) == 1)
    T("(3/7) = -1 (3 is a non-residue mod 7)", jacobi(3, 7) == -1)
    T("Jacobi completely multiplicative: (6/7) = (2/7)(3/7)",
      jacobi(6, 7) == jacobi(2, 7) * jacobi(3, 7))
    # quadratic reciprocity: (p/q)(q/p) = (-1)^{(p-1)(q-1)/4}, p=5,q=13 both ≡1 mod 4 -> +1
    T("quadratic reciprocity (5/13)(13/5) = +1",
      jacobi(5, 13) * jacobi(13, 5) == 1)

    print("\n--- elliptic curve group law (the headline) ---")
    E = EllipticCurve(2, 3, 97)        # y^2 = x^3 + 2x + 3 over GF(97)
    pts = E.points()
    T("all generated points lie on the curve", all(E.is_on(P) for P in pts))
    T("O is the identity: P + O = P for all P", all(E.add(P, E.O) == P for P in pts))
    T("inverses: P + (-P) = O for all P", all(E.add(P, E.neg(P)) is None for P in pts))
    T("commutativity P + Q = Q + P (all pairs)",
      all(E.add(P, Q) == E.add(Q, P) for P in pts for Q in pts))
    # associativity on all triples (the deep group axiom)
    assoc = all(E.add(E.add(P, Q), Rr) == E.add(P, E.add(Q, Rr))
                for P in pts for Q in pts for Rr in pts)
    T("*** ASSOCIATIVITY (P+Q)+R = P+(Q+R) on ALL triples ***", assoc)
    T("group order = #points (Hasse: |#E - (p+1)| ≤ 2√p)",
      abs(E.order() - (97 + 1)) <= 2 * int(97 ** 0.5) + 1)

    print("\n--- Euler product identity for zeta ---")
    # full Euler factor over {2,3}: (4/3)(9/8) = 3/2
    P = [2, 3]
    T("full Euler product over {2,3} (s=2) = (4/3)(9/8) = 3/2",
      euler_product(P, 2) == Fraction(3, 2))
    # EXACT finite identity: truncated product = smooth sum (bounded exponents)
    T("exact identity: Π Σ_{k≤5} p^{-2k} = Σ n^{-2} over {2,3}-smooth (exp ≤ 5)",
      euler_product_truncated(P, 2, 5) == smooth_sum(P, 2, 5))
    T("exact identity over {2,3,5} (s=2, exp ≤ 4)",
      euler_product_truncated([2, 3, 5], 2, 4) == smooth_sum([2, 3, 5], 2, 4))
    # the truncated sum is a strict lower bound for the full product (converges up to it)
    T("truncated smooth sum < full Euler product (convergence from below)",
      smooth_sum(P, 2, 5) < euler_product(P, 2))

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  NUM TIER-0 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
