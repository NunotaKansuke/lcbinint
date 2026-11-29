# Stieltjes extension of the retained 31-node rule; no fitted function data.
import mpmath as m,re,json
from pathlib import Path
m.mp.dps=120;P=Path(__file__).resolve().parent;source=(P.parent.parent/'src/lcbinint/magnification/algebraic_boundary/triple/patterson_rule.hpp').read_text();values=re.search(r'positive\[16\]=\{([^}]+)',source).group(1).split(',');old=[m.mpf(x.strip()) for x in values]
p=[m.mpf(0),m.mpf(1)]
for a in old[1:]:
 q=[m.mpf(0)]*(len(p)+2)
 for j,c in enumerate(p):q[j]-=a*a*c;q[j+2]+=c
 p=q
# Integral of the existing nodal polynomial against a monomial.
def moment(power):return sum(c*2/(j+power+1) for j,c in enumerate(p) if (j+power)%2==0)
A=m.matrix([[moment(2*j+1+2*k) for k in range(16)]for j in range(16)]);b=m.matrix([-moment(2*j+1+32)for j in range(16)]);coeff=list(m.lu_solve(A,b))+[m.mpf(1)]
def extension(x):
 z=x*x;v=coeff[-1]
 for c in reversed(coeff[:-1]):v=v*z+c
 return v
new=[]
for lo,hi in zip(old,old[1:]+[m.mpf(1)]):
 sign=extension(lo);assert sign*extension(hi)<0
 for step in range(410):
  mid=(lo+hi)/2;f=extension(mid)
  if sign*f>0:lo=mid;sign=f
  else:hi=mid
 new.append((lo+hi)/2)
positive=[x for pair in zip(old,new)for x in pair];n=len(positive)
weights=m.lu_solve(m.matrix([[m.legendre(2*k,x)*(1 if j==0 else 2) for j,x in enumerate(positive)]for k in range(n)]),m.matrix([m.mpf(2)]+[m.mpf(0)]*(n-1)));assert min(weights)>0
errors=[]
for degree in range(0,96,2):errors.append(abs(sum((1 if j==0 else 2)*w*x**degree for j,(w,x) in enumerate(zip(weights,positive)))-m.mpf(2)/(degree+1)))
assert max(errors)<m.mpf('1e-18'),max(errors)
result=dict(method='120 decimal digit Stieltjes orthogonality extension of retained 31-node nodal polynomial, symmetry, positive Legendre moment weights',positive=[m.nstr(x,35)for x in positive],weights=[m.nstr(w,35)for w in weights],maximum_moment_residual=str(max(errors)),minimum_weight=str(min(weights)),degree=95)
(P/'patterson63-generated.json').write_text(json.dumps(result,indent=2)+'\n');print('63 positive rule, moments through95:',result['maximum_moment_residual'],'minweight',result['minimum_weight'])
