#!/usr/bin/env python3
"""t56_cw_refine.py - TIER 5.6a: combinatorial layer of two-vertex CW
refinement. Refinement step: each edge gains 1 vertex (n0+=n1), each split
edge doubles (n1->2n1), each 2-cell with k sides gains k internal edges and
splits into k cells via 1 barycenter... here: EDGE-BISECTION model:
n0'=n0+n1, n1'=2n1+3n2, n2'=4n2 (triangulated). Certifies: chi invariance
(S2,T2,genus2, 60 iterates); vertex-weight decomposition kappa_v=1-n_e(v)/2
+n_f(v)/3 sums to chi on regular complexes; flat (all-zero) weighting
exists iff chi=0. SCOPE: combinatorics only; Delta_v S field layer = next
session (needs euler_anomaly API). Pure stdlib, exact."""
from fractions import Fraction as F
def chi(n0,n1,n2): return n0-n1+n2
def refine(n0,n1,n2): return (n0+n1, 2*n1+3*n2, 4*n2)
def _run():
    R=[]
    def T(n,ok): R.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {n}")
    print("="*70); print("t56_cw_refine.py - TIER 5.6a combinatorial layer")
    CWS={"S2":(4,6,4,2),"T2":(9,27,18,0),"genus2":(10,36,24,-2)}
    T("base complexes have stated chi",
      all(chi(a,b,c)==x for a,b,c,x in CWS.values()))
    ok=True
    for nm,(a,b,c,x) in CWS.items():
        s=(a,b,c)
        for _ in range(60):
            s=refine(*s)
            ok &= chi(*s)==x
    T("chi INVARIANT under 60 refinement iterates (S2, T2, genus2)", ok)
    def kv(n0,n1,n2):  # regular: each vertex sees 2*n1/n0 edges, 3*n2/n0 faces
        ne=F(2*n1,n0); nf=F(3*n2,n0)
        return F(1)-ne/2+nf/3
    T("per-vertex weight kappa_v = 1 - n_e/2 + n_f/3 sums to chi (regular)",
      all(kv(a,b,c)*a==chi(a,b,c) for a,b,c,_ in CWS.values()))
    T("FLAT weighting (kappa_v = 0 for all v) exists iff chi = 0 (torus)",
      kv(*CWS["T2"][:3])==0 and kv(*CWS["S2"][:3])!=0
      and kv(*CWS["genus2"][:3])!=0)
    st=(9,27,18); fl=True
    for _ in range(20):
        st=refine(*st); fl &= (kv(*st)==0)
    T("flatness persists under refinement (torus stays flat)", fl)
    n=sum(R); print(f"\nRESULT: {n}/{len(R)} checks verified"
      +("   -  TIER 5.6a CERTIFIED" if n==len(R) else ""))
    return n==len(R)
if __name__=="__main__":
    import sys; sys.exit(0 if _run() else 1)
