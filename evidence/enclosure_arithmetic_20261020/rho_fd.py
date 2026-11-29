from pathlib import Path
R=Path.cwd();E=R/'evidence/enclosure_arithmetic_20261020'
exec(compile((R/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0],'setup','exec'))
import VBMicrolensing
from scipy.integrate import quad
vb=VBMicrolensing.VBMicrolensing();vb.Tol=vb.RelTol=1e-10;vb.a1=vb.a2=0.
a=np.load(E/'baseline-phase2-values.npz');b=np.load(E/'candidate-phase2-values.npz');rows=[];pinned=json.loads((R/'evidence/local_root_reuse_20261020/rho-fd.json').read_text())['rows']
for profile in ['uniform','paper_ld']:
 groups={}
 for d in info['datasets']:
  ld=0. if profile=='uniform' else coeff[d['band']];groups.setdefault(ld,[]).append(epochs[d['name']])
 for i,ld in enumerate(sorted(groups)):
  key='kepler__'+profile+'__'+str(i)+'__jacobian';worst=int(np.argmax(np.abs(a[key][:,4]-b[key][:,4])));pin=next(r['index'] for r in pinned if r['profile']==profile and r['limb']==ld)
  for idx in sorted({worst,pin}):
   t=float(np.concatenate(groups[ld])[idx]);c=model(ld);assert tuple(p)[4]=='rho';analytic=float(b[key][idx,4]);geo=c.finite_source_geometry([t],p);s=float(geo.separation[0]);q=float(np.asarray(geo.mass_ratio).reshape(-1)[0]);x=float(geo.source_x[0]);y=float(geo.source_y[0])
   def reference(rho):
    disk=lambda radius:vb.BinaryMag(s,q,x,y,float(radius),1e-10)
    full=disk(rho)
    if ld==0:return full
    value,error=quad(lambda mu:(1-mu*mu)*disk(rho*np.sqrt(max(0.,1-mu*mu))),0.,1.,epsabs=1e-10*max(1.,full),epsrel=1e-10,limit=500)
    return ((1-ld)*full+ld*value)/(1-ld/3)
   steps=[]
   for relative_step in [.01,.003,.001]:
    h=p['rho']*relative_step;fd=(reference(p['rho']+h)-reference(p['rho']-h))/(2*h);steps.append({'relative_step':relative_step,'independent_fd':fd,'scaled_error':abs(fd-analytic)/max(abs(fd),abs(analytic),1.)})
   row={'profile':profile,'limb':ld,'index':int(idx),'pinned':idx==pin,'time':t,'before_rho_derivative':float(a[key][idx,4]),'new_rho_derivative':analytic,'steps':steps};rows.append(row);print(row,flush=True)
   assert min(v['scaled_error'] for v in steps)<2e-3,row
(E/'rho-fd.json').write_text(json.dumps({'passed':True,'reference':'independent VBM uniform disks and adaptive linear-LD annuli; largest changed and pinned difficult rho derivatives','rows':rows},indent=2)+'\n')
