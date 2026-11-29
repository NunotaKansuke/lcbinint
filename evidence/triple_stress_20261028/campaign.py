"""Reproducible public triple stress matrix; isolated timed engines, raw checkpoints."""
import os,sys,json,time,subprocess,hashlib,math,random,resource
from pathlib import Path
P=Path(__file__).resolve().parent; R=P.parent.parent
ENGINES=['value','gradient','SinglePoly','MultiPoly','NoPoly']
def save(path,obj):
 tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def worker(c,e):
 import numpy as np
 sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)]
 native_build=Path(os.environ.get('TRIPLE_STRESS_BUILD',str(P/'baseline-build')))
 sys.path.insert(0,str(native_build))
 p=c['params']; epochs=c['epochs'];tol=c['rtol']
 if e in ('value','gradient'):
  import lcbinint as lc
  assert Path(lc._native.__file__).resolve().is_relative_to(native_build)
  model=lc.LightCurve(lens='triple',param_type='vbm',ld_c=c['limb'],options=lc.Options(finite_source_tol=0.,finite_source_reltol=tol))
  assert model.options.finite_source_backend=='algebraic_boundary'
  call=lambda:model.magnification(epochs,p,with_gradient=e=='gradient')
 else:
  import VBMicrolensing as V
  model=V.VBMicrolensing(); model.SetMethod(getattr(model.Method,dict(SinglePoly='Singlepoly',MultiPoly='Multipoly',NoPoly='Nopoly')[e]));model.Tol=0.;model.RelTol=tol;model.a1=c['limb'];model.a2=0.;model.SetLDprofile(model.LDlinear)
  vp=[math.log(p[k]) if k in ('s','q','rho','tE','sep2','q2') else p[k] for k in ['s','q','u0','alpha','rho','tE','t0','sep2','q2','ang']]
  call=lambda:model.TripleLightCurve(vp,epochs)
 times=[]
 for _ in range(c.get("repeats",3)):
  start=time.thread_time();out=call();times.append(time.thread_time()-start)
 if e in ('value','gradient'):
  d=model.info(epochs,p,with_gradient=e=='gradient')
  z=dict(mu=out.magnifications.tolist(),status=out.status.tolist(),routes=d.diagnostics['finite_source_method'].tolist())
  if e=='gradient':z.update(gradients=out.gradients.tolist(),gradient_valid=out.gradient_valid.tolist(),parameters=list(out.gradient_parameters))
 else:z=dict(mu=list(out[0]),source_x=list(out[1]),source_y=list(out[2]))
 if e in ('value','gradient'):z['native_sha256']=hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest()
 z['cpu_seconds']=times
 return z
if '--worker' in sys.argv:
 resource.setrlimit(resource.RLIMIT_CORE,(0,0)); resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
 c=json.loads(Path(sys.argv[2]).read_text());print(json.dumps(worker(c,sys.argv[3]),allow_nan=False));sys.exit()
if '--init' in sys.argv:
 rng=random.Random(20261028); cases=[]
 base=json.loads((R/'evidence/triple_max_work_reduction/cases.json').read_text())
 for c in base:
  for limb in [0.,.5,.9]:
   for tol in [1e-3,1e-4]:
    p=dict(t0=0.,u0=-c['y'],tE=1.,alpha=0.,s=c['s'],q=c['masses'][1]/c['masses'][0],q2=c['masses'][2]/c['masses'][0],sep2=math.hypot(*c['b']),ang=math.atan2(c['b'][1],c['b'][0]),rho=c['rho'])
    ts=[p['q']/(1+p['q'])*p['s']-(c['xmin']+(c['xmax']-c['xmin'])*i/32) for i in range(33)]
    cases.append(dict(name=c['name'],params=p,epochs=ts,limb=limb,rtol=tol))
 for i in range(120):
  p=dict(t0=rng.uniform(-.3,.3),u0=rng.uniform(-.5,.5),tE=10**rng.uniform(-.4,.4),alpha=rng.uniform(-math.pi,math.pi),s=10**rng.uniform(-.65,.65),q=10**rng.uniform(-5,1),q2=10**rng.uniform(-5,1),sep2=10**rng.uniform(-.65,.65),ang=rng.uniform(-math.pi,math.pi),rho=10**rng.uniform(-4,-.4))
  ts=[p['t0']+p['tE']*(-1.5+3*j/16) for j in range(17)]
  cases.append(dict(name='random-%03d'%i,params=p,epochs=ts,limb=[0.,.5,.9][i%3],rtol=[1e-3,1e-4][i%2]))
 save(P/'cases.json',cases)
if not (P/'cases.json').exists():raise RuntimeError('initialize first')
rows=P/'rows';rows.mkdir(exist_ok=True);inputs=P/'inputs';inputs.mkdir(exist_ok=True)
cases=json.loads((P/'cases.json').read_text()); started=time.time(); completed=[]; failures=[]
for i,c in enumerate(cases):
 key=f'{i:04d}-{c["name"]}'; inp=inputs/(key+'.json')
 if not inp.exists():save(inp,c)
 for e in ENGINES:
  target=rows/(key+'-'+e+'.json')
  if target.exists():continue
  try:
   run=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(inp),e],text=True,capture_output=True,timeout=120,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
   if run.returncode:raise RuntimeError(f'exit {run.returncode}: '+run.stderr[-4000:])
   save(target,json.loads(run.stdout))
  except Exception as exc:
   save(target.with_suffix('.failed.json'),dict(error=str(exc),condition=c,engine=e));failures.append([key,e,str(exc)])
 completed.append(key)
 save(P/'status.json',dict(state='RUNNING',pid=os.getpid(),completed=completed,failures=failures,total=len(cases),updated=time.time(),elapsed=time.time()-started))
 print(key,flush=True)
save(P/'status.json',dict(state='COMPLETE',completed=completed,failures=failures,total=len(cases),updated=time.time(),elapsed=time.time()-started))
