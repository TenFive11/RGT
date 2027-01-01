# RGT v3.7

**Author:** Joshua Endsley Klein (ORCID 0009-0005-3361-6930)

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

## License & Commercial Pricing (Flagship Tier)

- **Non-Commercial Research & Personal Use:** Free ($0) with attribution under `PolyForm-Noncommercial-1.0.0` (code) and `CC-BY-NC-SA-4.0` (text/media). See `LICENSE.md`.
- **Commercial License (Flagship Tier):**
  - **Commercial:** $45,000 USD
  - **Enterprise:** $135,000 USD
  - **OEM Floor:** $200,000 USD
  - **Flat Annual Maintenance:** $8,000 USD / year (Commercial) / $20,000 USD / year (Enterprise)
  - **Gross-% Royalties:** In addition to the license fee and any annual maintenance or OEM maintenance fee, every commercial licensee (Commercial, Enterprise, and OEM / Redistribution) shall pay Triple Dog Dare LLC DBA Thunk a royalty of 3% of gross revenue derived from the licensed work if the licensee's total annual revenue is under $1,000,000 USD, or 5% if the licensee's total annual revenue is $1,000,000 USD or more. Royalties are invoiced yearly by the Licensor. The Licensee must keep accurate records and report its derived revenue to the Licensor annually, and the Licensor may audit these records once a year on reasonable notice. Research and non-commercial use remain free ($0).
  - **Discounting:** None — **Hard No-Discounting Clause** applies.

**[Buy a license](https://www.paypal.com/ncp/payment/PLB-HFCACEXLT3R6)** — **RGT Commercial: $45,000 USD** only.

The PayPal pay link above is the way to buy. Buyers must enter their legal company name at checkout. Checkout accepts PayPal, Venmo, Apple Pay, and debit or credit cards. Prices may rise with demand; the price at checkout applies.

For RGT Enterprise ($135,000 USD), RGT OEM ($200,000 USD), yearly maintenance fees and yearly revenue royalties, a PayPal invoice is issued automatically by **Triple Dog Dare LLC DBA Thunk.** Licensing and payment are fully automated, with no negotiation and no calls.

**Enterprise Annual Maintenance ($20,000 USD / year):** [Pay Enterprise maintenance](https://www.paypal.com/ncp/payment/PLB-2V3ZFP88897E). **Commercial Annual Maintenance ($8,000 USD / year):** contact [joshua.endsley.klein@gmail.com](mailto:joshua.endsley.klein@gmail.com). Yearly revenue royalties are invoiced by PayPal.

Questions: joshua.endsley.klein@gmail.com (replies not guaranteed)

All commercial license fees, maintenance payments, and revenue royalties are payable to **Triple Dog Dare LLC (EIN 41-4980815) DBA Thunk**. See `COMMERCIAL-LICENSE.md` for full terms.

- **Author & Publications:** Joshua Endsley Klein — [joshuaendsleyklein.substack.com](https://joshuaendsleyklein.substack.com) | ORCID [0009-0005-3361-6930](https://orcid.org/0009-0005-3361-6930)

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
