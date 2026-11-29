import sys,os,json,time,math,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent
if '--worker'in sys.argv:
 os.sched_setaffinity(0,{0});sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable'not in str(f)];sys.path.insert(0,str(R/'build-triple-native'))
 import lcbinint as l
 p=dict(t0=0.,u0=-.15,tE=1.,alpha=0.,s=1.,q=.2/.72,q2=.08/.72,sep2=math.hypot(.4,.6),ang=math.atan2(.6,-.4),rho=.075)
 a=time.thread_time_ns();c=l.LightCurve(lens='triple',param_type='vbm',options=l.Options(finite_source_backend='algebraic_boundary',finite_source_tol=0.,finite_source_reltol=1e-3));constructor=(time.thread_time_ns()-a)/1e6
 samples=[]
 for i in range(7):
  a=time.thread_time_ns();o=c.caustics(params=p);samples.append((time.thread_time_ns()-a)/1e6)
 p['s']=1.0001;a=time.thread_time_ns();co=c.caustics(params=p);changed=(time.thread_time_ns()-a)/1e6
 print(json.dumps(dict(constructor_ms=constructor,default_caustic_bins=c.options.caustic_bins,cpu_ms=samples,changed_geometry_ms=changed,branch_count=len(o.x),points=sum(len(b)for b in o.x))))
else:
 rows=[]
 for i in range(3):
  cp=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker'],capture_output=True,text=True,check=True);rows.append(json.loads(cp.stdout))
 (P/'caustic-component.json').write_text(json.dumps(dict(protocol='Separate public caustics() component probe, NOT added to or included in the preceding algebraic API timings. Three fresh processes, CPU0 thread CPU milliseconds; constructor separate, seven caustics calls plus changed s=1.0001. Python conversion included. Imports excluded.',rows=rows),indent=2)+'\n')
 print(rows)
