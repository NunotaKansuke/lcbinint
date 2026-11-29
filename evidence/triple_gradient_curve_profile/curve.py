import sys,pathlib,json,time,statistics,os,math
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,os.environ.get('TRIPLE_PROFILE_BUILD',str(R/'build-triple-native')))
import lcbinint as native
import numpy as np
os.sched_setaffinity(0,{0});label=sys.argv[1] if len(sys.argv)>1 else 'before'
report={'package':native.__file__,'extension':native._native.__file__,'rows':[],'samples':[]}
for name in ['regular','contact','large','far']:
 for tol in [.001,.0001]:
  for limb in [0.,.5]:
   c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r{tol}-u{limb}-route{int(limb!=0)}.json'));case=c['case'];m=case['masses'];lenses=[complex(*z) for z in case['lenses']];x,y=case['source']
   assert lenses==[0j,1+0j,-.4+.6j]
   q=m[1]/m[0];q2=m[2]/m[0];offset=q/(1+q)
   params=dict(t0=0.,u0=-y,tE=1.,alpha=0.,s=1.,q=q,q2=q2,sep2=abs(lenses[2]),ang=math.atan2(.6,-.4),rho=case['rho'])
   curve=native.LightCurve(lens='triple',param_type='vbm',options=native.Options(finite_source_backend='algebraic_boundary',finite_source_tol=0.,finite_source_reltol=tol),ld_c=limb)
   for gradient in [False,True]:
    sources=[complex(x+case['rho']*.002*(j-3.5),y) for j in range(8 if not gradient else 4)]
    times=np.array([offset-z.real for z in sources]);samples={'direct':[],'curve':[]}
    for cycle in range(4):
     results={}
     for kind in (['direct','curve'] if cycle%2==0 else ['curve','direct']):
      start=time.perf_counter()
      if kind=='direct':
       rr=[native.triple_algebraic(lenses,m,z,case['rho'],limb=limb,with_gradient=gradient,atol=0.,rtol=tol) for z in sources];mus=[r['mu'] for r in rr];passed=all(r['value_converged'] and (not gradient or r['gradient_reliable']) for r in rr)
      else:
       rr=curve.info(times,params,with_gradient=gradient);mus=rr.magnifications.tolist();passed=bool(np.all(rr.status==0) and (not gradient or np.all(rr.gradient_valid)))
      seconds=time.perf_counter()-start
      samples[kind].append(seconds);results[kind]=mus
      report['samples'].append(dict(case=name,rtol=tol,limb=limb,gradient=gradient,cycle=cycle,kind=kind,seconds=seconds,passed=passed,mus=mus))
     assert np.allclose(results['direct'],results['curve'],rtol=2*tol,atol=0),(name,results)
    row=dict(case=name,rtol=tol,limb=limb,gradient=gradient,n=len(sources),direct_ms=1000*statistics.median(samples['direct'][1:]),curve_ms=1000*statistics.median(samples['curve'][1:]))
    report['rows'].append(row);P.joinpath('curve-'+label+'.json').write_text(json.dumps(report,indent=2));print(row,flush=True)
report['status']='COMPLETE';P.joinpath('curve-'+label+'.json').write_text(json.dumps(report,indent=2))
