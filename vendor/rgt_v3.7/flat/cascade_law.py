#!/usr/bin/env python3
"""cascade_law.py - TIER 5.9: the all-dimension cascade law, certified.
For d-dim BF: gauge tower kappa = (-C(d,1), +C(d,0)) sums to 1-d; coadjoint
tower kappa_k = (-1)^(d-2-k) C(d,k), k=0..d-2, sums to d-1 (binomial
identity). Total = 0 for ALL d. Checked exactly for d=3..60 and against the
MEASURED 3d/4d/5d tables (bf_theory 10/10, bf4 13/13, bf5 14/14).
Scope: arithmetic theorem + measured-table consistency; field-theoretic
instances certified separately per dimension. Pure stdlib, exact."""
from math import comb

def coad(d): return [(-1)**(d-2-k)*comb(d,k) for k in range(d-1)]
def gauge(d): return [-comb(d,1), comb(d,0)]

def _run():
    R=[]
    def T(n,ok): R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {n}")
    print("="*72); print("cascade_law.py - TIER 5.9 all-d cascade law"); print("="*72)
    T("coadjoint tower sums to d-1 for d=3..60",
      all(sum(coad(d))==d-1 for d in range(3,61)))
    T("gauge tower sums to 1-d; TOTAL = 0 for ALL d=3..60",
      all(sum(gauge(d))==1-d and sum(gauge(d))+sum(coad(d))==0 for d in range(3,61)))
    T("matches MEASURED 3d table (-3,+3,+1,-1)",
      gauge(3)==[-3,1] and list(reversed(coad(3)))==[3,-1])
    T("matches MEASURED 4d table (-4,+6,+1,-4,+1)",
      gauge(4)==[-4,1] and list(reversed(coad(4)))==[6,-4,1])
    T("matches MEASURED 5d table (-5,+10,+1,-10,+5,-1)",
      gauge(5)==[-5,1] and list(reversed(coad(5)))==[10,-10,5,-1])
    T("sign alternates by form degree; (d-2)-form always +C(d,d-2)",
      all(coad(d)[d-2]==comb(d,d-2) for d in range(3,61)))
    n=sum(R); print(f"\nRESULT: {n}/{len(R)} checks verified"
      + ("   -  CASCADE LAW CERTIFIED" if n==len(R) else ""))
    return n==len(R)

if __name__=="__main__":
    import sys; sys.exit(0 if _run() else 1)
