"""Exact LD identity and retained outer quadrature, without lens solves."""
import json,math,hashlib
from pathlib import Path
import mpmath as mp
from .probe_build import activate

def main():
 n=activate()._lcbinint;mp.mp.dps=80;rows=[]
 for c,d in ((0,0),(.5,0),(0,.4),(.3,.2)):
  for k in (0,.2,2):
   rho=.03;counts={};cache={}
   def provider(r,budget):
    counts[r]=counts.get(r,0)+1;area=math.pi*r*r*(1+k*(r/rho)**2);cache[r]=area
    return [area,0.]
   state=n.LimbLayerIntegralState(rho,c,d,provider)
   first=state.refine(math.pi*rho*rho*1e-5,1000);v=state.refine(math.pi*rho*rho*1e-7,1000);again=state.refine(math.pi*rho*rho*1e-7,1000)
   # A(r)=pi*r^2*(1+k*r^2/rho^2), dA=2pi*r*(1+2k*r^2/rho^2) dr.
   norm=1-mp.mpf(c)/3-mp.mpf(d)/5
   extra=(1-mp.mpf(c)-mp.mpf(d))+mp.mpf(c)*mp.mpf(8)/15+mp.mpf(d)*mp.mpf(32)/45
   exact=1+mp.mpf(k)*extra/norm;error=float(abs(mp.mpf(v['magnification'])-exact));tol=1e-7/float(norm)
   assert v['estimated_target_met'] and error<=tol,(c,d,k,v,exact)
   assert again['new_disk_calls']==0 and all(x==1 for x in counts.values())
   if c==d==0:assert v['total_disk_calls']==1
   rows.append(dict(c=c,d=d,k=k,reference=str(exact),error=error,first=first,final=v,repeat_zero=True,each_radius_once=True))
 single=[]
 for rho in (.01,.3):
  for c,d in ((.5,0),(0,.4),(.3,.2)):
   state=n.LimbLayerIntegralState(rho,c,d,lambda r,b:[math.pi*r*math.sqrt(r*r+4),0.])
   v=state.refine(math.pi*rho*rho*1e-7,2000)
   rr=mp.mpf(rho);cc=mp.mpf(c);dd=mp.mpf(d)
   def f(r):
    mu=mp.sqrt(max(mp.mpf(0),1-(r/rr)**2));brightness=1-cc-dd+cc*mu+dd*mp.sqrt(mu)
    return 2*mp.pi*(r*r+2)/mp.sqrt(r*r+4)*brightness
   exact=mp.quad(f,[0,rr*.5,rr*.99,rr])/(mp.pi*rr*rr*(1-cc/3-dd/5))
   error=float(abs(mp.mpf(v['magnification'])-exact))
   assert v['estimated_target_met'] and error<=1e-7/float(1-cc/3-dd/5),(rho,c,d,v,error)
   single.append(dict(rho=rho,c=c,d=d,error=error,reference=str(exact),final=v))
 # Explicit budget stop, then resume; disk geometry is owned by cached provider.
 provider=lambda r,b:[math.pi*r*r*math.exp(8*r/.03),0.]
 state=n.LimbLayerIntegralState(.03,.3,.2,provider);part=state.refine(1e-12,16);done=state.refine(1e-12,1000);fresh=n.LimbLayerIntegralState(.03,.3,.2,provider).refine(1e-12,1000)
 assert not part['estimated_target_met'] and done['estimated_target_met'] and done['flux']==fresh['flux'] and done['total_disk_calls']==fresh['total_disk_calls']
 # Tighten area-provider accuracy only when its retained error requires it.
 state=n.LimbLayerIntegralState(.03,.3,.2,lambda r,b:[math.pi*r*r,b*.25]);a=state.refine(1e-7,1000);b=state.refine(1e-10,1000);assert a['estimated_target_met'] and b['estimated_target_met']
 out=Path('tests/diagnostics/results/recal2026/limb-layer-integral-v2');out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,single_lens=single,budget_resume_exact=True,provider_accuracy_refinement=True,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Exact LD transformation and normalization, approximate adaptive radial quadrature; synthetic analytic disk areas; lens disk provider not yet connected'),indent=2)+'\n');print('LD analytic checks',len(rows),'single lens',len(single),'cache, resume, tighter provider passed')
if __name__=='__main__':main()
