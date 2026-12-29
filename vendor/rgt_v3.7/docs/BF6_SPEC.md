# bf6 SPEC (Tier 5.8) - UNEXECUTED, next-session build sheet
Fields/color (d=6): A(6) B 4-form(15) c(gh1) lam1 3-form(20,gh1) lam2
2-form(15,gh2) lam3 1-form(6,gh3) phi 0-form(gh4, EVEN); phi* gh-5 ODD.
Three-stage on-shell reducibility. Jets order 2 (28); ncol=2 solvable.
AKSZ: A~=c+A+B*+lam1*+lam2*+lam3*+phi* (deg1), B~=phi+lam3+lam2+lam1+B+A*+c* (deg4).
Antifield-quadratic candidates from <B~,(1/2)[A~,A~]> (form degrees sum 6):
  Q1=<phi,[B*,lam2*]>(0+2+4)  Q2=<phi,[lam1*,lam1*]>(3+3)
  Q3=<lam3,[B*,lam1*]>(1+2+3) Q4=<lam2,[B*,B*]>(2+2; eps.delta contraction)
No three-antifield terms occur. (Qi,Qj)=0 expected pairwise -> jointly linear;
solve via make_euler residue system (4 columns), verify fac + two-route + teeth.
Predicted cascade: gauge(-6,+1); coad B+15, lam1-20, lam2+15, lam3-6, phi+1
-> total 0 (cascade_law.py d=6 row; sign of phi flips vs d=5 -- machine decides).
Reuse bf5_reducible: perm_parity/levi (generalize to levi6), slot4/slot3/slot2,
build pattern, PROBES, make_euler, Gauss solve. Est. runtime: brackets 10-60s ea.
