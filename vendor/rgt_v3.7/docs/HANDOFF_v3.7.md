# RGT v3.7 HANDOFF (FINAL, 2026-06-12)
SHIPPED: RGT_v3.7_complete.zip, 57 modules, flat 58 w/ run_all, sha 04ebac30586874e7.
## COMPLETE (all executed this session)
- klein.py 25/25 (Tier 0): knowledge lattice vs prop rules separated.
- bf5_reducible.py 14/14 (T5.7): solved (-1/72,1/144,0); Q2 spurious; d=5 cascade ->0.
- cascade_law.py 6/6 (T5.9): all-d law d=3..60 vs measured 3d/4d/5d.
- bf6_reducible.py CERTIFIED one-shot (T5.8): three-stage tower, four AKSZ
  couplings solved (1/1152,1/1728,-1/1152,1/3456); cascade C(6,k)->0; all
  (Qi,Qj)=0; rank-4 system, 82s. All-d law independently confirmed.
- t56_cw_refine.py 5/5 (T5.6a): combinatorial layer -- chi invariant under
  refinement; kappa_v=1-n_e/2+n_f/3 sums to chi; flat config iff chi=0, persists.
- reg_weights.py 5/5 (T5.8a): regulator weight layer -- exact trunc heat-kernel
  weights; kernel plane = unique first-order-silent direction; Berezinian
  scheme uniquely gives chi.
## TIER 5 STATUS: arc COMPLETE at current local-jet level
qme/exposure/blindness/mechanism/derivation/reducibility 3d-6d/all-d law +
combinatorial+weight layers of 5.6/5.8. NOT yet: the FIELD-level pieces below.
## REMAINS (specs in docs/, proven spec->one-shot pattern)
1. T5.6 field layer: Delta_v S per-vertex on euler_anomaly CW (T56_T58_SPECS).
2. T5.8 field layer: Delta_s heat-kernel on regularized_delta families.
3. klein -> cx/sseq filtration="Belnap"; Brigade columns.
4. CS<->PSM boundary (needs boundary jets); three_body unpark; rg eps-windows.
5. Optional: su(2) instances 4d-6d (solver makes each ~1 call).
STANDING INSTRUMENTS: make_euler solve-don't-scan; AKSZ enumeration;
joint-linearity decomposition; bilinearity oracle; Gauss exact solve.
ADJUDICATION: peer "missing w3"/"1/16 roadmap claim" = phantom; their
"uncertified" verdict correct pre-solve, superseded by executed 14/14.
LAW: no certification without execution. Honest FAIL->fix arcs logged (t56a 3/5->5/5).
