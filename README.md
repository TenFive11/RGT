# RGT v3.7

**Author:** Joshua Endsley Klein (ORCID 0009-0005-3361-6930)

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

## Proof

The stamped RGT files are the code bundle zip, the vendor loader, the G* kernel note and the Novelty Engine maths notes. Files in this repository that match a stamped hash are the same bytes as the stamped file.

| Stamped file | SHA-256 | Bitcoin blocks |
| --- | --- | --- |
| `LMRS_RGT_v3.7_vendor_loader.py` | `bc040ae6cd8402eb5dfbb2e04c99ef827ae86c1040e04a5eaa5dabde2b38ad02` | 982103, 982104, 982146 |
| `Novelty_Engine_Maths.html` | `1b9322f6ed8cf36b9a97cdc667460395cb8844d43ba1c3e67b9c33c4aedafe75` | 982103, 982104, 982146 |
| `RGT_applied_to_the_G_star_kernel.md` | `b444fbc3df1dd078aa0758b797c6a796f8539268576634ea48de5e4c17d8650b` | 982103, 982104, 982146 |
| `RGT_v3.7_code_bundle.zip` | `ab256407a9219aa2d25901002bdb7962f1e64be250e06f224faac6b970d337d1` | 982103, 982104, 982146 |

Files in this repository whose bytes match a stamped hash: `docs/Novelty_Engine_Maths.html`, `docs/RGT_applied_to_the_G_star_kernel.md`, `lmrs/LMRS_RGT_v3.7_vendor_loader.py`.

The Bitcoin OpenTimestamps proof files (`.ots`) are in `proofs/` as Base64 text copies. `proofs/PROOFS.md` lists them and explains how to restore and verify them.

## Zenodo

Zenodo DOI: [10.5281/zenodo.25758612](https://doi.org/10.5281/zenodo.25758612)
