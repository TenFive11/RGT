#!/usr/bin/env python3
"""run_all.py - Master test runner for the Derived Geometry on Chip suite.
============================================================================
Runs every kernel self-test (Tier 0 substrate + Tier 1 functors) and the BV
verification suite as independent subprocesses, reporting pass/fail and timing.
Exit 0 iff every module certifies.
"""

import subprocess
import sys
import time

SUITE = [
    ("TIER 0", "xla.py",          [],     "exact linear algebra + homology/torsion"),
    ("TIER 0", "gring.py",        [],     "parameterized graded algebra + derivations"),
    ("TIER 0", "cx.py",           [],     "chain/cochain complexes + stability guard"),
    ("TIER 0", "symp.py",         [],     "symplectic linear algebra + phase space"),
    ("TIER 0", "tens.py",         [],     "tensor products of complexes (Künneth)"),
    ("TIER 0", "sdr.py",          [],     "strong deformation retracts (cohomological)"),
    ("TIER 0", "poly.py",         [],     "multivariate polynomial arithmetic"),
    ("TIER 0", "num.py",          [],     "number theory (CRT, elliptic curves, Euler)"),
    ("TIER 0", "cert.py",         [],     "structured certification objects (SHA256)"),
    ("TIER 0", "klein.py",        [],     "Klein four/GF(4)/Belnap four-state substrate"),
    ("TIER 1", "lie.py",          [],     "Lie algebra structure-constant kernel"),
    ("TIER 1", "ce.py",           [],     "Chevalley-Eilenberg cohomology"),
    ("TIER 1", "ext.py",          [],     "exterior algebra + Cartan calculus"),
    ("TIER 1", "derham.py",       [],     "de Rham cohomology + Hodge star"),
    ("TIER 1", "htk.py",          [],     "A-infinity homotopy transfer (Massey)"),
    ("TIER 1", "stab.py",         [],     "QEC stabilizer codes (toric = H1(T2))"),
    ("TIER 1", "cliff.py",        [],     "Clifford algebras + spinors (C, H, gamma)"),
    ("TIER 1", "chern_weil.py",   [],     "characteristic classes (Cartan 3-form)"),
    ("TIER 1", "bv_core.py",      [],     "BV core algebra (master equation)"),
    ("TIER 1", "bv_structure.py", [],     "BV Koszul-Tate / BRST differentials"),
    ("TIER 1", "bv_verify.py",    [],     "BV finite verification (20/20, guarded)"),
    ("TIER 1", "bv_quantum.py",   [],     "BV Laplacian + QME (SO(3))"),
    ("TIER 1", "bv_su3.py",       [],     "BV + QME for A2 = SL(3,R)"),
    ("TIER 2", "sseq.py",         [],     "spectral sequences + build_sdr bridge"),
    ("TIER 2", "kosz.py",         [],     "Koszul complexes / Koszul homology"),
    ("TIER 2", "hoch.py",         [],     "Hochschild cohomology (center, deformations)"),
    ("TIER 3", "ideal.py",        [],     "Groebner bases / ideal membership (Buchberger)"),
    ("TIER 3", "poisson.py",      [],     "Poisson geometry (Lie-Poisson, Casimirs)"),
    ("TIER 3", "hamiltonian.py",  [],     "Hamiltonian mechanics + Noether + moment maps"),
    ("TIER 3", "dgmod.py",        [],     "differential graded algebras + DG tensor product"),
    ("TIER 3", "fib.py",          [],     "mapping cones / Mayer-Vietoris"),
    ("TIER 3", "ratfunc.py",      [],     "exact rational function field Q(x)"),
    ("TIER 3", "riemann.py",      [],     "Riemannian curvature (Poincare R=-2)"),
    ("TIER 3", "principal.py",    [],     "gauge curvature + Bianchi (SU(2))"),
    ("TIER 4", "shifted_symp.py", [],     "n-shifted symplectic / graded Darboux"),
    ("TIER 4", "aksz.py",         [],     "AKSZ targets, Q-manifolds, master equation"),
    ("TIER 4", "linfty.py",       [],     "Maurer-Cartan / deformation theory (NR)"),
    ("TIER 4", "bar.py",          [],     "reduced bar construction, Tor"),
    ("TIER 4", "operad.py",       [],     "endomorphism operad End(V)"),
    ("TIER 4", "htk_mc.py",       [],     "transferred l_3 in Maurer-Cartan (closure)"),
    ("TIER 4", "dagexpr.py",      [],     "hash-consed DAG expression substrate"),
    ("TIER 5", "chern_simons.py", [],     "Chern-Simons BV: CME + QME on 3d jets"),
    ("TIER 5", "aksz_maps.py",    [],     "AKSZ transgression: PSM superfields, CME<->Jacobi"),
    ("TIER 5", "qme.py",          [],     "mapping-space BV Laplacian: local QME, (1,1,-2) cancellation"),
    ("TIER 5", "regularized_delta.py", [], "weighted Laplacian: modular anomaly C(w) recovered"),
    ("TIER 5", "point_splitting.py", [],  "jet point-splitting: kernel-plane theorem (anomaly-blind)"),
    ("TIER 5", "bf_theory.py",    [],     "3d BF: representation theorem, two-family cancellation"),
    ("TIER 5", "matter_anomaly.py", [],   "anomaly = representation trace; cancellation on chip"),
    ("TIER 5", "euler_anomaly.py", [],    "finite CW PSM: anomaly coefficient = Euler characteristic"),
    ("TIER 5", "bf4_reducible.py", [], "4d BF: ghost-for-ghost tower, quadratic-antifield t*=1/16 discovered by the CME"),
    ("TIER 5", "bf5_reducible.py", [], "5d BF: two-stage tower; completion SOLVED exactly (-1/72,1/144); all-d cascade law"),
    ("TIER 5", "cascade_law.py",  [],     "all-d cascade law: binomial identity vs measured 3d/4d/5d tables"),
    ("TIER 5", "bf6_reducible.py", [], "6d BF three-stage: four couplings solved; cascade C(6,k)->0"),
    ("TIER 6-HOOK", "rg.py",      [],     "exact RG fixed points: Groebner + spectra"),
    ("TIER 6-PREVIEW", "three_body.py", [], "exact 3-body: Euler, Lagrange, Liouville"),
]


def run(script, args, timeout=600):
    cmd = [sys.executable, script] + [str(a) for a in args]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        dt = time.perf_counter() - t0
        return p.returncode == 0, dt, (p.stdout + p.stderr)
    except subprocess.TimeoutExpired:
        return False, time.perf_counter() - t0, f"TIMEOUT after {timeout}s"


def main():
    print("=" * 84)
    print("DERIVED GEOMETRY ON CHIP - FULL SUITE TEST  (exact, deterministic, no RNG)")
    print("=" * 84)
    results = []
    for tier, script, args, desc in SUITE:
        ok, dt, out = run(script, args)
        results.append((tier, script, ok, dt))
        status = "PASS" if ok else "FAIL"
        # pull the module's own RESULT line if present
        tally = ""
        for line in out.splitlines():
            if "RESULT:" in line:
                tally = line.split("RESULT:")[1].split("  -")[0].strip()
                break
        print(f"  [{status}] {tier:<7} {script:<16} {dt:6.1f}s   {tally or desc}")
        if not ok:
            print("    --- last output ---")
            print("    " + "\n    ".join(out.strip().splitlines()[-12:]))

    total = len(results)
    npass = sum(1 for r in results if r[2])
    ok_all = (npass == total)
    print("\n" + "=" * 84)
    print(f"SUITE RESULT: {npass}/{total} modules certified"
          + ("   -  DERIVED GEOMETRY ON CHIP: ALL GREEN" if ok_all else "   -  SOME MODULES FAILED"))
    print("=" * 84)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
