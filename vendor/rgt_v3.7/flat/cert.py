#!/usr/bin/env python3
from __future__ import annotations
"""cert.py - TIER-0 substrate: structured certification objects.
=========================================================================
Machine-readable certificates for verified mathematical claims, addressing the
v0.6 review's ISSUE 4 ("no formal notion of a certified domain").  A module that
verifies an identity should return a `Certification`, not just print a verdict --
so results are auditable, hashable, and bridgeable to theorem provers / archives.

A Certification records:
    identity              what was checked (e.g. "QME", "Massey", "toric=H1")
    verified_domain       the finite domain over which it was checked
                          (orders, tuples, points, basis size, ...)
    stable                whether it is stable across the certified windows
    truncation_sensitive  whether the verdict could change in a larger realization
    assumptions           explicit hypotheses (coefficient ring, finiteness, ...)
    method                how it was checked (basis enumeration, linear algebra, ...)
    sha256                content hash of the canonical record (reproducibility seal)

This makes the suite's honest certification SEMANTICS first-class data.

Also provides `stability_certificate(...)`, the structured analogue of the BV
stability guard with a configurable `required` window count (review ISSUE 1).

Pure stdlib (hashlib, json, dataclasses).  Run `python3 cert.py`.
"""

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional


def _canonical(obj: Any) -> str:
    """Deterministic JSON serialization (sorted keys) for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


@dataclass
class Certification:
    identity: str
    verified_domain: Dict[str, Any] = field(default_factory=dict)
    stable: bool = True
    truncation_sensitive: bool = False
    assumptions: List[str] = field(default_factory=list)
    method: str = ""
    passed: bool = True

    def _record(self) -> Dict[str, Any]:
        return {
            "identity": self.identity,
            "verified_domain": self.verified_domain,
            "stable": self.stable,
            "truncation_sensitive": self.truncation_sensitive,
            "assumptions": sorted(self.assumptions),
            "method": self.method,
            "passed": self.passed,
        }

    def sha256(self) -> str:
        return hashlib.sha256(_canonical(self._record()).encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        d = self._record()
        d["sha256"] = self.sha256()
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, default=str)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Certification":
        seal = d.get("sha256")
        c = Certification(
            identity=d["identity"],
            verified_domain=d.get("verified_domain", {}),
            stable=d.get("stable", True),
            truncation_sensitive=d.get("truncation_sensitive", False),
            assumptions=d.get("assumptions", []),
            method=d.get("method", ""),
            passed=d.get("passed", True),
        )
        if seal is not None and seal != c.sha256():
            raise ValueError("certificate hash mismatch (tampered or non-canonical)")
        return c

    def is_certified(self) -> bool:
        """A claim is certified iff it passed and (if truncation-sensitive) is stable."""
        return self.passed and (self.stable or not self.truncation_sensitive)


def stability_certificate(check: Callable[[int], bool], base: int, margin: int = 1,
                          identity: str = "", required: Optional[int] = None,
                          assumptions: Optional[List[str]] = None) -> Certification:
    """Run `check` over the window base..base+margin and certify stability.

    Generalizes the BV stability guard: `required` (default = window size) is the
    number of consecutive passing windows demanded (review ISSUE 1 — no hardcoded 2)."""
    margin = max(0, int(margin))
    verdicts = {k: bool(check(k)) for k in range(base, base + margin + 1)}
    if required is None:
        required = len(verdicts)
    stable = (len(verdicts) >= required) and all(verdicts.values())
    return Certification(
        identity=identity or "stability",
        verified_domain={"window": [base, base + margin], "verdicts": verdicts},
        stable=stable,
        truncation_sensitive=True,            # finite-window checks always are
        assumptions=assumptions or ["finite realization window"],
        method="stability window (consecutive-order agreement)",
        passed=stable,
    )


# =============================================================================
#  SELF-TEST
# =============================================================================
def _run() -> bool:
    R: List[bool] = []
    def T(name, ok):
        R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    print("=" * 84)
    print("cert.py  -  TIER-0 structured certification self-test")
    print("=" * 84)

    print("\n--- a certificate is deterministic and hashable ---")
    c1 = Certification(
        identity="QME", verified_domain={"orders": [4, 5]}, stable=True,
        truncation_sensitive=True, assumptions=["coeff=Q", "so(3)"],
        method="basis enumeration", passed=True)
    c2 = Certification(
        identity="QME", verified_domain={"orders": [4, 5]}, stable=True,
        truncation_sensitive=True, assumptions=["so(3)", "coeff=Q"],   # reordered
        method="basis enumeration", passed=True)
    T("hash is deterministic and order-independent (canonical form)",
      c1.sha256() == c2.sha256())
    T("hash is 64 hex chars (SHA-256)", len(c1.sha256()) == 64 and all(ch in "0123456789abcdef" for ch in c1.sha256()))

    print("\n--- round-trip serialization with tamper detection ---")
    d = c1.to_dict()
    T("round-trips through dict preserving the seal", Certification.from_dict(d).sha256() == c1.sha256())
    bad = dict(d); bad["passed"] = False            # tamper with the body, keep old hash
    try:
        Certification.from_dict(bad)
        T("tampering is detected (hash mismatch)", False)
    except ValueError:
        T("tampering is detected (hash mismatch)", True)

    print("\n--- certification semantics ---")
    T("truncation-sensitive + stable + passed => certified", c1.is_certified())
    unstable = Certification(identity="X", stable=False, truncation_sensitive=True, passed=False)
    T("truncation-sensitive + unstable => NOT certified", not unstable.is_certified())
    exact = Certification(identity="Jacobi", stable=False, truncation_sensitive=False, passed=True)
    T("exact (not truncation-sensitive) + passed => certified regardless of 'stable'",
      exact.is_certified())

    print("\n--- stability_certificate (generalizes the BV guard) ---")
    cT = stability_certificate(lambda k: True, base=4, margin=1, identity="stable-true")
    T("stable-true window [4,5] certifies", cT.is_certified() and cT.stable)
    cF = stability_certificate(lambda k: False, base=4, margin=1, identity="stable-false")
    T("stable-false window does NOT certify", not cF.is_certified())
    cU = stability_certificate(lambda k: k == 4, base=4, margin=1, identity="transient")
    T("transient (true then false) does NOT certify", not cU.is_certified())
    # review ISSUE 1: configurable required-window count, not hardcoded 2
    c1win = stability_certificate(lambda k: True, base=4, margin=0, identity="single",
                                  required=1)
    T("required=1: a single passing window certifies (no hardcoded ≥2)",
      c1win.is_certified())
    c1win_strict = stability_certificate(lambda k: True, base=4, margin=0, required=2)
    T("required=2 on a single window does NOT certify (extensible threshold)",
      not c1win_strict.is_certified())

    print("\n--- example certificate (machine-readable) ---")
    print(c1.to_json())

    n = sum(R)
    ok = (n == len(R))
    print("\n" + "=" * 84)
    print(f"RESULT: {n}/{len(R)} checks verified"
          + ("   -  CERT TIER-0 KERNEL CERTIFIED" if ok else "   -  SOME FAILED"))
    print("=" * 84)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run() else 1)
