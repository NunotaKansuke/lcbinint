from decimal import Decimal as D,localcontext
import math,json
from pathlib import Path
P=Path(__file__).resolve().parent
pi=D('3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679')
def node(level,k):
 while k%2==0:k//=2;level-=1
 return 0. if level==1 else math.cos(math.pi*k/(1<<level))
rows=[]
with localcontext()as ctx:
 ctx.prec=100
 for level in [3,4,5]:
  n=(1<<level)-1;m=(n+1)//2;x=[D.from_float(node(level,k))for k in range(1,n+1)];basis=[];mom=[]
  for mode,count in [(0,m),(1,m-1)]:
   for degree in range(count):
    row=[]
    for v in x:
     a,b=D(1),v
     if degree==0:t=a
     elif degree==1:t=b
     else:
      for j in range(2,degree+1):a,b=b,2*v*b-a
      t=b
     row.append(t*((1-v*v).sqrt()if mode else 1))
    basis.append(row);mom.append((pi/2 if degree==0 else -pi/4 if degree==2 else D(0))if mode else D(0)if degree%2 else D(2)/(1-degree*degree))
  a=[r+[v]for r,v in zip(basis,mom)]
  for j in range(n):
   pivot=max(range(j,n),key=lambda k:abs(a[k][j]));a[j],a[pivot]=a[pivot],a[j];diag=a[j][j]
   a[j]=[v/diag for v in a[j]]
   for k in range(n):
    if k==j:continue
    factor=a[k][j];a[k]=[v-factor*u for v,u in zip(a[k],a[j])]
  weights=[float(a[j][-1])for j in range(n)];rows.append(dict(level=level,x=[float(v)for v in x],w=weights));print(level,'max weight',max(map(abs,weights)),'minimum',min(weights),flush=True)
(P/'mixed-weights.json').write_text(json.dumps(rows,indent=2))
header=Path('src/lcbinint/magnification/algebraic_boundary/triple/mixed_fold_rule.hpp');s=header.read_text();position=s.index(' throw std::invalid_argument')
new=''
for row in rows[1:]:new+=' if(level=='+str(row['level'])+'){static const auto q=[](){auto r=fejer_rule('+str(row['level'])+');r.w={'+','.join(format(v,'.17g')for v in row['w'])+'};return r;}();return q;}\n'
s=s[:position]+new+s[position:];header.write_text(s)
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/patterson_stream.hpp');s=p.read_text();s=s.replace('bool isolated=true;','bool isolated=true;')
# A nearby exterior feature is handled by scalar refinement of the same mixed
# rule, and by the existing complex-chart discovery. Keep all support proofs.
s=s.replace('if(isolated&&left&&right&&left->square_slope','if(left&&right&&left->square_slope');s=s.replace('  if(mixed_&&requested>3){mixed_=false;mixed_declined_=true;cells_.clear();charts_checked_=false;previous_cells_.clear();level_=0;accepted_={};}\n','');p.write_text(s)
