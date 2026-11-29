"""Validation-only horizontal quadrature decomposition of four underestimates."""
import os,json,math,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
from .probe_build import activate

def weights(d):
 if d<=16*np.finfo(float).eps:return 0.,.5
 if d>=.15:
  b=2/3*math.sqrt((d+.5)/d);return (d+.5)*(1-b),(d+.5)*b
 return d/3,.5+2*d/3

def main():
 for k in list(os.environ):
  if k.startswith('LCBININT_') and k!='LCBININT_PROBE_BUILD':os.environ.pop(k)
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1'
 lc=activate();n=lc._lcbinint;base=Path('tests/diagnostics/results/recal2026');out=base/'shared-flux-low-horizontal-cause-v1';out.mkdir(exist_ok=False)
 saved=json.loads((base/'shared-flux-low-resolution-v1/summary.json').read_text())['rows']
 selected=[]
 for old in saved:
  if (old['nbin']==32 and old['input']['s']==1.2370961483485625 and old['c']==.5) or (old['nbin']==16 and old['input']['s']==1.3 and old['c']==0):selected.append((old['input'],old))
 saved2=json.loads((base/'shared-flux-saddle-resolution-v1/summary.json').read_text())['rows']
 old=max(saved2,key=lambda r:r['indicator_over_error']);selected.append((old['input'],old))
 rows=[]
 for r,old in selected:
  c=old['c'];trace=n.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=old['nbin'],limb_darkening_c=c);es=trace['boundary_diagnostics'];assert all(e['fill_level']==0 for e in es);assert trace['magnification']==old['magnification']
  norm=math.pi*r['rho']**2*(1-c/3);rec=math.fsum(e['outer_corrected_area'] for e in es)/norm;assert abs(rec-trace['magnification'])<1e-11
  m1=1/(1+r['q']);m2=r['q']*m1;details=[]
  for e in es:
   h=e['cell_spacing'];y=e['iy']*h
   def g(x):
    z=complex(x,y)
    if z==0 or z==r['s']:return -math.inf
    f=z-m1/(z.conjugate()-r['s'])-m2/z.conjugate()-r['s']*m1-complex(r['x'],r['y']);return 1-abs(f)**2/r['rho']**2
   def brightness(x):return 1-c+c*math.sqrt(max(g(x),0))
   roots=[];fractions=[]
   for ix,sign in [(e['lo'],-1),(e['hi'],1)]:
    a,b=sorted([ix*h,(ix+sign)*h]);root=brentq(g,a,b,xtol=max(h*1e-12,5e-15),rtol=1e-14);roots.append(root);fractions.append(abs(root/h-ix))
   nodes=np.arange(e['lo'],e['hi']+1)*h;vals=np.array([brightness(x) for x in nodes]);sample=math.fsum(vals)
   tight=sample;recorded=sample
   for j,ix in enumerate([e['lo'],e['hi']]):
    for d,is_tight in [(fractions[j],True),(e['left_fraction' if j==0 else 'right_fraction'],False)]:
     w0,w1=weights(d);v=vals[0 if j==0 else -1];res=w0*(1-c)+(w1-1)*v
     if is_tight:tight+=res
     else:recorded+=res
   lo,hi=roots;mid=(lo+hi)/2;half=(hi-lo)/2
   def integrand(t):return brightness(mid+half*math.sin(t))*half*math.cos(t)
   integ,err=quad(integrand,-math.pi/2,math.pi/2,epsabs=max(norm*1e-11/h/len(es),1e-15),epsrel=1e-10,limit=100)
   factor=h*e['outer_weight']/norm
   details.append(dict(iy=e['iy'],lo=e['lo'],hi=e['hi'],outer_pair=e['outer_pair'],outer_weight=e['outer_weight'],table_delta=(recorded*h*h-e['midpoint_area'])*e['outer_weight']/norm,position_delta=(tight-recorded)*h*factor,inner_delta=(integ-tight*h)*factor,quad_uncertainty=err*abs(factor)))
  table=math.fsum(v['table_delta'] for v in details);pos=math.fsum(v['position_delta'] for v in details);inner=math.fsum(v['inner_delta'] for v in details);horizontal=table+pos+inner
  record=dict(input=r,c=c,old=old,trace_magnification=trace['magnification'],trace_scalar_difference=trace['magnification']-old['magnification'],table_delta=table,position_delta=pos,inner_delta=inner,horizontal_delta=horizontal,outer_remaining=old['reference']-trace['magnification']-horizontal,quad_uncertainty=sum(v['quad_uncertainty'] for v in details),details=details)
  rows.append(record);(out/'summary.json').write_text(json.dumps(dict(rows=rows,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Independent per-retained-run quadrature; source row nodes unchanged; no complete coverage claim'),indent=2));print(r['s'],c,'table',table,'position',pos,'inner',inner,'outer',record['outer_remaining'],flush=True)
if __name__=='__main__':main()
