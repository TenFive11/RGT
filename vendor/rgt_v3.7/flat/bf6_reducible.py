#!/usr/bin/env python3
"""bf6_reducible.py - TIER 5.8: 6d BF, THREE-stage tower (phi gh+4, phi* gh-5).
AKSZ candidates: Q1=<phi,[B*,lam2*]> Q2=<phi,[lam1*,lam1*]>
Q3=<lam3,[B*,lam1*]> Q4=<lam2,[B*,B*]>. (Q1,Q4) cross term -> quadratic CME,
handled as extra column z with constraint z=2*t1*t4. Euler-residue solve;
official + two-route verify; d=6 cascade vs C(6,k). Claims = this run only."""
import time
from fractions import Fraction
from itertools import combinations, permutations
from bv_core import (GradedRing, FormalJetBundle, UniversalTotalDerivative,
                     LocalFunctional, CorrectBVBracket, CohomologicalFactory,
                     BerezinianBVLaplacian)
from qme import _Pairing, _ratio
from bf_theory import f_solv, modular_vector, act
from bf5_reducible import perm_parity
F=Fraction; DIM=6; NC=2
P={k:list(combinations(range(DIM),k)) for k in range(5)}
def slot(k,ix):
    if len(set(ix))!=k: return None,F(0)
    return P[k].index(tuple(sorted(ix))), F(perm_parity(ix))
t0=time.time()
ring=GradedRing()
SPEC=[("A",0,0,DIM),("B",0,0,15),("c",1,1,1),("lam1",1,1,20),
      ("lam2",0,2,15),("lam3",1,3,DIM),("phi",0,4,1)]
FD={"A":1,"B":4,"c":0,"lam1":3,"lam2":2,"lam3":1,"phi":0}
bun={}; RKA={}
for nm,par,gh,rk in SPEC:
    bun[nm]=FormalJetBundle(ring,nm,par,gh,0,NC*rk,DIM,2)
    bun[nm+"*"]=FormalJetBundle(ring,nm+"*",1-par,-gh-1,0,NC*rk,DIM,2)
    RKA[nm]=rk; RKA[nm+"*"]=rk
D=[UniversalTotalDerivative(mu,ring,2) for mu in range(DIM)]
def V(nm,a,ix,jet=()):
    i,sg=slot(len(ix),ix)
    if i is None: return ring.zero()
    return ring.var(bun[nm].get(a*RKA[nm]+i,jet)).scale(sg)
fv2=[(cc,a,b,f_solv(cc,a,b)) for cc in range(NC) for a in range(NC)
     for b in range(NC) if f_solv(cc,a,b)]
co=[(a,v,g,act(f_solv,"coad",a,v,g)) for a in range(NC) for v in range(NC)
    for g in range(NC) if act(f_solv,"coad",a,v,g)]
fix=ring.zero()
for pm in permutations(range(DIM)):
    m,n,r,s,t,u=pm; e=F(perm_parity(pm))
    for a in range(NC):
        half=V("A",a,(u,),(t,))
        for cc,b,d,fv in [(x,y,z,w) for x,y,z,w in fv2 if x==a]:
            half+= (V("A",b,(t,))*V("A",d,(u,))).scale(fv/2)
        fix+=(V("B",a,(m,n,r,s))*half).scale(e)
for a in range(NC):
    for mu in range(DIM):
        Dc=ring.var(bun["c"].get(a,(mu,)))
        for cc,b,d,fv in [x for x in fv2 if x[0]==a]:
            Dc+=(V("A",b,(mu,))*ring.var(bun["c"].get(d))).scale(fv)
        fix+=V("A*",a,(mu,))*Dc
    for cc,b,d,fv in [x for x in fv2 if x[0]==a]:
        fix+=(ring.var(bun["c*"].get(a))*ring.var(bun["c"].get(b))
              *ring.var(bun["c"].get(d))).scale(fv/2)
TP=[("B","lam1"),("lam1","lam2"),("lam2","lam3"),("lam3","phi")]
for Unm,Lnm in TP:
    for a in range(NC):
        for T in P[FD[Unm]]:
            dl=ring.zero()
            for i in range(len(T)):
                Ts=T[:i]+T[i+1:]
                dl+=V(Lnm,a,Ts,(T[i],)).scale(F((-1)**i))
                for aa,v,g,rv in [x for x in co if x[0]==a]:
                    dl+=(V(Lnm,v,Ts)*V("A",g,(T[i],))).scale(F((-1)**i)*rv)
            if Unm=="B":
                for aa,v,g,rv in [x for x in co if x[0]==a]:
                    dl-=(V("B",v,T)*ring.var(bun["c"].get(g))).scale(rv)
            fix+=V(Unm+"*",a,T)*dl
Ks=ring.zero()
for L in ["lam1","lam2","lam3","phi"]:
    for a in range(NC):
        for T in P[FD[L]]:
            for aa,v,g,rv in [x for x in co if x[0]==a]:
                Ks-= (V(L+"*",a,T)*V(L,v,T)*ring.var(bun["c"].get(g))).scale(rv)
Q1=ring.zero();Q2=ring.zero();Q3=ring.zero();Q4=ring.zero()
for pm in permutations(range(DIM)):
    m,n,r,s,t,u=pm; e=F(perm_parity(pm))
    for cc,a,b,fv in fv2:
        ph=V("phi",cc,())
        Q1+=(ph*V("B*",a,(m,n,r,s))*V("lam2*",b,(t,u))).scale(e*fv)
        Q2+=(ph*V("lam1*",a,(m,n,r))*V("lam1*",b,(s,t,u))).scale(e*fv)
        for w in range(DIM):
            Q3+=(V("lam3",cc,(w,))*V("B*",a,(m,n,r,s))
                 *V("lam1*",b,(t,u,w))).scale(e*fv)
            for v in range(DIM):
                if len({v,w})==2:
                    Q4+=(V("lam2",cc,(v,w))*V("B*",a,(m,n,r,v))
                         *V("B*",b,(s,t,u,w))).scale(e*fv)
pairs=[]
for nm,_,_,rk in SPEC:
    for a in range(NC):
        for i in range(rk):
            pairs.append((bun[nm].get(a*rk+i),bun[nm+"*"].get(a*rk+i)))
print(f"[{time.time()-t0:5.1f}s] build done; Q nonzero: "
      f"{[not q.is_zero() for q in (Q1,Q2,Q3,Q4)]}")
bvc=CorrectBVBracket(pairs,bun,D); fac=CohomologicalFactory(bun,D,pairs)
LF=LocalFunctional
def BR(x,y): return bvc.bracket(LF(x),LF(y)).density
Sbase=fix+Ks
Qs=[("Q1",Q1),("Q2",Q2),("Q3",Q3),("Q4",Q4)]
R0=BR(Sbase,Sbase)
Rc=[BR(Sbase,q) for _,q in Qs]
print(f"[{time.time()-t0:5.1f}s] S-brackets done")
QQ={}
for i in range(4):
    for j in range(i,4):
        b=BR(Qs[i][1],Qs[j][1])
        if not b.is_zero(): QQ[(i,j)]=b
print(f"[{time.time()-t0:5.1f}s] nonzero (Qi,Qj): "
      f"{[(Qs[i][0],Qs[j][0]) for i,j in QQ]}")
print(f"      t=0 fails (EL0(R0)=False): {not fac.create(R0).is_zero()}")
cols=Rc+[QQ[k] for k in sorted(QQ)]
names=[n for n,_ in Qs]+[f"z{Qs[i][0]}{Qs[j][0]}" for i,j in sorted(QQ)]
def Dap(mu,d): return D[mu].apply(d) if hasattr(D[mu],"apply") else D[mu](d)
def euler(d,bn,c):
    b=bun[bn]; out=d.left_derivative(b.get(c,()))
    for mu in range(DIM): out=out-Dap(mu,d.left_derivative(b.get(c,(mu,))))
    for mu in range(DIM):
        for nu in range(mu,DIM):
            out=out+Dap(mu,Dap(nu,d.left_derivative(b.get(c,(mu,nu)))))
    return out
PR=[("lam1*",0),("lam2*",0),("B*",0),("A*",0),("lam3*",0),("phi",0),
    ("c",0),("lam2",0),("lam3",1),("B*",16),("lam1*",21),("lam2*",16)]
k=len(cols); rows=[]
for nm,c in PR:
    e0=euler(R0,nm,c); es=[euler(x,nm,c) for x in cols]
    if e0.is_zero() and all(e.is_zero() for e in es): continue
    d0=dict(e0.terms); ds=[dict(e.terms) for e in es]
    keys=set(d0)
    for dd in ds: keys|=set(dd)
    for mn in keys:
        rows.append([dd.get(mn,F(0)) for dd in ds]+[d0.get(mn,F(0))])
print(f"[{time.time()-t0:5.1f}s] system: {len(rows)} eqs, {k} unknowns")
mat=[r[:] for r in rows]; piv=[]; rr=0
for col in range(k):
    p=next((i for i in range(rr,len(mat)) if mat[i][col]),None)
    if p is None: continue
    mat[rr],mat[p]=mat[p],mat[rr]; pr=mat[rr]
    mat[rr]=[v/pr[col] for v in pr]
    for i in range(len(mat)):
        if i!=rr and mat[i][col]:
            f0=mat[i][col]; mat[i]=[a-f0*b for a,b in zip(mat[i],mat[rr])]
    piv.append(col); rr+=1
inc=any(all(v==0 for v in row[:k]) and row[k]!=0 for row in mat)
xs=[F(0)]*k
if not inc:
    for i,col in enumerate(piv): xs[col]=-mat[i][k]
ts=[v/2 for v in xs[:4]]
print(f"      rank={rr} incons={inc}; "
      +", ".join(f"{names[i]}={xs[i] if i>=4 else ts[i]}" for i in range(k)))
ok_con=True
for idx,(i,j) in enumerate(sorted(QQ)):
    expect=(ts[i]*ts[j]*4 if i!=j else ts[i]*ts[i]*4)  # xs uses raw coeff
    # residue: R0+sum 2t R + sum_{i<=j} c_ij QQ, c_ij = 2 ti tj (i<j) or ti^2
    want=(2*ts[i]*ts[j]) if i!=j else ts[i]*ts[i]
    got=xs[4+idx]
    print(f"      constraint {names[4+idx]}: got {got}, want {want}: {got==want}")
    ok_con &= (got==want)
final=R0
for v,c in zip(xs,cols):
    if v: final=final+c.scale(v)
v1=fac.create(final).is_zero()
Sfull=Sbase
for tv,(_,q) in zip(ts,Qs):
    if tv: Sfull=Sfull+q.scale(tv)
v2=fac.create(BR(Sfull,Sfull)).is_zero()
print(f"      official={v1}  two-route={v2}   [{time.time()-t0:5.1f}s]")
ok=(not inc) and rr>=4 and ok_con and v1 and v2
if ok:
    M=ring.zero(); mv=modular_vector(f_solv)
    for g in range(NC):
        if mv[g]: M+=ring.var(bun["c"].get(g)).scale(mv[g])
    kap={}
    for nm,_,_,_ in SPEC:
        sub=[p for p in pairs if p[0].name==nm]
        d=BerezinianBVLaplacian(_Pairing(sub)).apply(LF(Sfull)).density
        kap[nm]=F(0) if d.is_zero() else _ratio(d,M)
    tot=sum(kap.values())
    print("      CASCADE: "+", ".join(f"{n}={kap[n]}" for n in kap)
          +f"  total={tot}")
    from math import comb
    mag=(abs(kap["A"])==6 and abs(kap["B"])==15 and kap["c"]==1
         and abs(kap["lam1"])==20 and abs(kap["lam2"])==15
         and abs(kap["lam3"])==6 and abs(kap["phi"])==1)
    ok=ok and tot==0 and mag
print(("BF6 TIER-5.8 CERTIFIED (this run)" if ok else "BF6 NOT CERTIFIED")
      +f"   [{time.time()-t0:5.1f}s total]")
import sys; sys.exit(0 if ok else 1)
