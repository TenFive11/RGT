# RGT v3.7

Private working copy. Not released.

## What it is

RGT (the "Derived Geometry on Chip" suite) is a Python library for exact
mathematics: graded and linear algebra, Lie algebras and cohomology, BV/BRST
structures, AKSZ constructions, and Riemannian geometry computed exactly over
rational numbers and rational functions, with no floating point. Each module
runs its own self-test and reports a certification result.

## Layout

- `vendor/rgt_v3.7/flat/` — all 58 suite modules plus `run_all.py`, the master test runner.
- `vendor/rgt_v3.7/tier0/` … `tier6/` — the same modules grouped by tier (identical copies of the `flat/` files).
- `vendor/rgt_v3.7/docs/` — handoff notes, roadmap, and specs for v3.7.
- `vendor/rgt_v3.7/SHA256SUMS` — checksums of the bundle files.
- `lmrs/LMRS_RGT_v3.7_vendor_loader.py` — small loader that imports `klein` and `cert` from the vendored suite (Belnap evidence states and certification records).
- `docs/RGT_applied_to_the_G_star_kernel.md` — note on using RGT's exact geometry to certify the G* kernel.
- `docs/Novelty_Engine_Maths.html` — maths notes for the Novelty Engine.
- `docs/The_Woven_Ledger_Census_Exact_Fork_Bounds_Typed_Contracts_and_the_Liveness_Boundary.txt` — the Woven Ledger Census paper (text copy).

## How to run

The suite uses only the Python standard library (Python 3.10 or newer).

```
cd vendor/rgt_v3.7/flat
python3 run_all.py
```

To use the loader (its file name has dots, so load it by path):

```
cd lmrs
python3 -c "import importlib.util as u; s=u.spec_from_file_location('lmrs','LMRS_RGT_v3.7_vendor_loader.py'); m=u.module_from_spec(s); s.loader.exec_module(m); print(m.audit_toolkit_claims())"
```

The loader expects the suite at `vendor/rgt_v3.7/flat/`, one folder above `lmrs/`.

## License

See `LICENSE.md` (Master IP & Unified License Policy, v2) and `COMMERCIAL-LICENSE.md`.

Free for research and non-commercial use. Commercial use requires a paid license; see COMMERCIAL-LICENSE.md. Inquiries: my.name.is.tru3@gmail.com
