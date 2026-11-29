import numpy as np,json,pathlib,math
from numpy.polynomial.polynomial import polymul as mul,polyadd as add
p=pathlib.Path(__file__).resolve().parent
cs=json.loads((p.parent/'triple_point_benchmark_20261024/stress/manifest.json').read_text())['inputs']
for name,c in cs.items():
 z=np.array([complex(*v) for v in c['lenses']]);z-=z[0];y=complex(*c['source'])-complex(*c['lenses'][0]);m=c['masses'];rho=c['rho']
 P=np.array([1.]);S=np.array([0.]);A=[]
 for v in z:P=mul(P,[-v,1])
 for j in range(3):
  v=np.array([1.]);
  for k in range(3):
   if k!=j:v=mul(v,[-z[k],1])
  A.append(v);S=add(S,m[j]*v)
 B=[add(S,-np.conj(v)*P) for v in z]
 D=[mul(mul(B[0],B[1]),B[2]),mul(P,add(add(mul(B[0],B[1]),mul(B[0],B[2])),mul(B[1],B[2]))),mul(mul(P,P),add(add(B[0],B[1]),B[2])),mul(mul(P,P),P)]
 E=[mul(P,add(add(m[0]*mul(B[1],B[2]),m[1]*mul(B[0],B[2])),m[2]*mul(B[0],B[1]))),mul(mul(P,P),add(add(m[0]*add(B[1],B[2]),m[1]*add(B[0],B[2])),m[2]*add(B[0],B[1]))),sum(m)*mul(mul(P,P),P)]
 G=[sum((math.comb(a,k)*np.conj(y)**(a-k)*np.pad(D[a],(0,10-len(D[a]))) for a in range(k,4))) for k in range(4)]
 H=[sum((math.comb(a,k)*np.conj(y)**(a-k)*np.pad(E[a],(0,10-len(E[a]))) for a in range(k,3))) for k in range(3)]+[np.zeros(10)]
 F=[add(mul([-y,1],G[k]),-H[k]) for k in range(4)]
 roots=np.polynomial.polynomial.polyroots(F[0]);leading=F[0][-1]
 err=sum((np.abs(F[k])*rho**k for k in range(1,4)))+np.pad(sum((np.abs(G[k])*rho**(k+1) for k in range(4))),(0,1))
 rebuilt=np.array([leading]);
 for r in roots:rebuilt=mul(rebuilt,[-r,1])
 err+=np.abs(rebuilt-F[0])+1e-13*(1+np.abs(rebuilt)+np.abs(F[0]))
 success=0;radii=[]
 for i,r in enumerate(roots):
  ds=np.abs(np.delete(roots,i)-r);limit=.45*min(ds);rad=max(1e-14,1.1*np.polynomial.polynomial.polyval(abs(r),err)/(abs(leading)*np.prod(ds)))
  ok=False
  while rad<limit:
   upper=np.polynomial.polynomial.polyval(abs(r)+rad,err);lower=abs(leading)*rad*np.prod(ds-rad)
   if lower>upper:ok=True;break
   rad*=1.2
  success+=ok;radii.append(rad)
 print(name,success,'of10',radii)
