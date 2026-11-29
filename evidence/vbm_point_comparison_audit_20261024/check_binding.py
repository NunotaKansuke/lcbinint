import pathlib,sys,json,math,subprocess
P=pathlib.Path(__file__).resolve().parent
import VBMicrolensing as v
cases=json.loads((P.parent/'triple_point_benchmark_20261024/stress/manifest.json').read_text())['inputs']
report=[]
for case in ['regular','contact','symmetric']:
 for method in ['Singlepoly','Multipoly','Nopoly']:
  for limb in [0.,.5]:
   c=cases[case];b=v.VBMicrolensing();b.SetMethod(getattr(b.Method,method));b.Tol=0;b.RelTol=1e-4;b.a1=limb;b.a2=0;b.SetLensGeometry([a for xy,m in zip(c['lenses'],c['masses']) for a in (*xy,m)])
   mu=b.MultiMag(*c['source'],c['rho']) if limb==0 else b.MultiMagDark(*c['source'],c['rho'],0.)
   d=json.loads((P/'rows'/f'{case}-{method}-r0.0001-u{limb}-route{int(limb!=0)}.json').read_text());other=d['samples'][0]['mu'];same=(other is None and not math.isfinite(mu)) or (other is not None and abs(mu-other)<1e-10*max(1,abs(mu)))
   report.append(dict(case=case,method=method,limb=limb,python_mu=mu if math.isfinite(mu) else None,shim_mu=other,match=same));assert same,report[-1]
(P/'binding-parity.json').write_text(json.dumps(dict(status='PASS',rows=report),indent=2)+'\n');print('PASS',len(report),'direct binding / installed binary shim matches')
