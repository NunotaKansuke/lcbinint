"""Exact Gaussian-rational discriminant and Bernstein regression fixtures."""
import sympy as S,pathlib,json,math,fractions,time
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1];z,s=S.symbols('z s');fixtures=[]
cases=[[.1,.15,.15,.2,.08,1.,-.4,.6],[-.07,.12,.08,.25,.13,.8,.3,.9],[.17,-.11,.06,.04,.02,1.3,-.7,.2]]
for index,inputs in enumerate(cases):
 start=time.time();X,Y,rho,m1,m2,a,bx,by=map(S.Rational,inputs);w=X+S.I*Y;b=bx+S.I*by;m0=1-m1-m2;A=(s-a*z)*(s-S.conjugate(b)*z);B=(z-a)*(z-b)
 N=((s-m0)*z-s*w)*A-s*z*(m1*(s-S.conjugate(b)*z)+m2*(s-a*z));M=(s-m0-S.conjugate(w)*z)*B-m1*z*(z-b)-m2*z*(z-a)
 Q=S.Poly(S.expand(rho*rho*s*z*A*B-N*M),z,domain=S.QQ_I.poly_ring(s));d=S.Poly(Q.discriminant(),s)
 assert d.degree()<=34 and all(d.nth(i)==0 for i in range(6)) and all(S.im(d.nth(i))==0 for i in range(35))
 c=[-1296*16*fractions.Fraction(str(d.nth(i+6))) for i in range(29)];lo=fractions.Fraction(1,4);hi=fractions.Fraction(9,4);width=hi-lo
 shifted=[sum((c[j]*math.comb(j,k)*lo**(j-k)*width**k for j in range(k,29)),fractions.Fraction()) for k in range(29)]
 bernstein=[sum((shifted[k]*fractions.Fraction(math.comb(i,k),math.comb(28,k)) for k in range(i+1)),fractions.Fraction()) for i in range(29)]
 lower=[];upper=[]
 for v in bernstein:
  x=float(v);lower.append(math.nextafter(x,-math.inf) if fractions.Fraction(x)>v else x);upper.append(math.nextafter(x,math.inf) if fractions.Fraction(x)<v else x)
 f=dict(inputs=inputs,lo=float(lo),hi=float(hi),lower=lower,upper=upper,degree=d.degree(),valuation=min(k[0] for k,v in d.terms()),seconds=time.time()-start,discriminant=[str(d.nth(i)) for i in range(35)])
 fixtures.append(f);(P/'exact-fixtures.json').write_text(json.dumps(fixtures,indent=2)+'\n');print(index,'exact',d.degree(),f['seconds'],flush=True)
lines=['#pragma once','#include <array>','struct ResultantReference {std::array<double,8> p;double lo,hi;std::array<double,29> lower,upper;};','inline const std::array<ResultantReference,3> resultant_references{{']
for f in fixtures:lines.append('    {{'+','.join(map(repr,f['inputs']))+'},'+repr(f['lo'])+','+repr(f['hi'])+',{'+','.join(map(repr,f['lower']))+'},{'+','.join(map(repr,f['upper']))+'}},')
lines.append('}};');(R/'tests/triple_algebraic/resultant_reference.hpp').write_text('\n'.join(lines)+'\n')
