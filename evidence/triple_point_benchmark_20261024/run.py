"""Bounded direct finite-source comparison; no trajectory or LightCurve API."""
import os,sys,json,time,pathlib,subprocess,resource,hashlib,platform,importlib.metadata,cmath
HERE=pathlib.Path(__file__).resolve().parent
CASES={
 'regular':([0j,1+0j,-.4+.6j],[.72,.2,.08],.5+.4j,.03),
 'contact':([0j,1+0j,-.4+.6j],[.72,.2,.08],.1+.15j,.15),
 'large':([0j,1+0j,-.4+.6j],[.72,.2,.08],.1+.15j,.3),
 'asymmetric':([.3-.2j,.8+.9j,-.7+.6j],[.65,.25,.1],.2+.4j,.12),
 'planet':([0j,1.2+0j,.7+.3j],[1/1.0011,.001/1.0011,.0001/1.0011],.1+.05j,.01),
 'far':([0j,1+0j,-.4+.6j],[.72,.2,.08],2+1.5j,.02),
}
turn=cmath.exp(.7j);shift=.3-.2j
z,m,src,r=CASES['contact']
CASES['contact_rotated']=([zi*turn+shift for zi in z],m,src*turn+shift,r)
CASES['collinear']=([0j,1+0j,-.4+0j],[.72,.2,.08],.1+.15j,.15)
CASES['symmetric']=([cmath.exp(2j*3.141592653589793*k/3) for k in range(3)],[1/3]*3,0j,.1)
BASE=list(CASES)[:6]
def limits():
 resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
if len(sys.argv)>1 and sys.argv[1]=='vbm':
 import VBMicrolensing as v
 case,limb,tol,reps=sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5])
 z,m,s,r=CASES[case];b=v.VBMicrolensing();b.SetMethod(b.Method.Singlepoly);b.Tol=tol;b.RelTol=0;b.a1=limb
 b.SetLensGeometry([a for zi,mi in zip(z,m) for a in (zi.real,zi.imag,mi)])
 for i in range(reps):
  t=time.perf_counter();mu=b.MultiMag(s.real,s.imag,r) if limb==0 else b.MultiMagDark(s.real,s.imag,r,tol)
  print(json.dumps(dict(repeat=i,mu=mu,seconds=time.perf_counter()-t)),flush=True)
 sys.exit()
# One pinned CPU, one process at a time; external numerical thread pools disabled.
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
phase=sys.argv[1] if len(sys.argv)>1 else 'pilot'
if phase not in {'pilot','sweep','refinement','matched','stress'}:raise SystemExit('unknown phase')
out=HERE/phase;out.mkdir(exist_ok=True)
root=HERE.parents[1]
paths=[HERE/'point',HERE/'point.cpp',HERE/'run.py',root/'build-triple-native/liblcbinint_magnification.a',root/'build-triple-native/liblcbinint_fused_gradient.a']
paths+=list((root/'src/lcbinint/magnification/algebraic_boundary/triple').glob('*.hpp'))
paths += [root/'src/lcbinint/magnification/finite_source_magnifier.cpp',root/'src/lcbinint/model/triple_lens_geometry.cpp']
vpath=pathlib.Path(importlib.metadata.distribution('VBMicrolensing').locate_file('VBMicrolensing/VBMicrolensing.so'));paths.append(vpath)
manifest=dict(phase=phase,python=sys.executable,platform=platform.platform(),affinity=list(os.sched_getaffinity(0)),vbm_version=importlib.metadata.version('VBMicrolensing'),baseline=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),cpu=next(l.strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in l),hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},inputs={k:dict(lenses=[[zi.real,zi.imag] for zi in z],masses=m,source=[s.real,s.imag],rho=r) for k,(z,m,s,r) in CASES.items()})
manifest_path=out/'manifest.json'
if manifest_path.exists():
 previous=json.loads(manifest_path.read_text())
 for name,digest in previous['hashes'].items():
  if name.endswith(('.a','.so','/point')) and manifest['hashes'].get(name)!=digest:
   raise SystemExit('binary changed; use a new evidence directory')
else:
 manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
 (out/'run-source.py').write_text(pathlib.Path(__file__).read_text())
if phase=='matched':
 jobs=[(c,limb,'flood',n,1e-7,3) for c in BASE for limb in (0.,.5) for n in (1024,2048)]
elif phase=='stress':
 jobs=[(c,limb,eng,n,1e-7,2) for c in list(CASES)[6:] for limb in (0.,.5) for eng,n in [('algebraic',0),('vbm',0),('flood',1024)]]
elif phase=='pilot':
 jobs=[(c,0.,eng,n,tol,2) for c in BASE for eng,n,tol in [('algebraic',0,1e-5),('vbm',0,1e-5),('flood',32,1e-5)]]
elif phase=='refinement':
 jobs=[(c,limb,eng,n,tol,2) for c in BASE for limb in (0.,.5) for eng,n,tol in [('algebraic',0,1e-9),('vbm',0,1e-6),('vbm',0,1e-8),('flood',256,1e-5),('flood',512,1e-5),('flood',1024,1e-5)]]
else:
 jobs=[(c,limb,eng,n,tol,3) for c in BASE for limb in (0.,.5) for eng,n,tol in [('algebraic',0,1e-7),('prepared',0,1e-7),('vbm',0,1e-7),('flood',64,1e-5),('flood',128,1e-5)]]
for j,(case,limb,eng,bins,tol,reps) in enumerate(jobs):
 row=dict(case=case,limb=limb,engine=eng,bins=bins,tolerance=tol,repeats=reps)
 key=f'{case}-u{limb}-{eng}-n{bins}-t{tol}'
 target=out/(key+'.json')
 if target.exists():continue
 z,m,s,r=CASES[case];stdin=' '.join(map(str,[s.real,s.imag,r]+[a for zi,mi in zip(z,m) for a in (zi.real,zi.imag,mi)]))
 cmd=[sys.executable,str(__file__),'vbm',case,str(limb),str(tol),str(reps)] if eng=='vbm' else [str(HERE/'point'),eng,str(bins),str(limb),str(tol),str(reps)]
 row['command']=cmd;started=time.monotonic()
 try:
  p=subprocess.run(cmd,input=stdin,text=True,capture_output=True,timeout=45,preexec_fn=limits)
  raw=p.stdout;row.update(status='ok' if p.returncode==0 else 'process_failure',returncode=p.returncode,stderr=p.stderr)
 except subprocess.TimeoutExpired as e:
  raw=e.stdout or b'';raw=raw.decode() if isinstance(raw,bytes) else raw;row.update(status='timeout',stderr=str(e))
 row['wall_seconds']=time.monotonic()-started
 (out/(key+'.stdout')).write_text(raw)
 row['samples']=[json.loads(line) for line in raw.splitlines() if line.startswith('{')]
 target.write_text(json.dumps(row,indent=2)+'\n')
 print(j+1,len(jobs),key,row['status'],[(v.get('mu'),round(v['seconds'],5),v.get('converged')) for v in row['samples']],flush=True)
