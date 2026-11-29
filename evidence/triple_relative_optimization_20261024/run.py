import pathlib,sys,os,json,subprocess,time,hashlib,resource,statistics,importlib.metadata
P=pathlib.Path(__file__).resolve().parent
INPUT=json.loads((P.parent/'triple_point_benchmark_20261024/stress/manifest.json').read_text())['inputs']
def limit():
 resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
if sys.argv[1]=='vbm':
 import VBMicrolensing as v
 c=INPUT[sys.argv[2]];u=float(sys.argv[3]);tol=float(sys.argv[4]);b=v.VBMicrolensing();b.SetMethod(b.Method.Singlepoly);b.Tol=0;b.RelTol=tol;b.a1=u
 b.SetLensGeometry([a for xy,m in zip(c['lenses'],c['masses']) for a in (*xy,m)])
 for i in range(3):
  t=time.perf_counter();mu=b.MultiMag(*c['source'],c['rho']) if u==0 else b.MultiMagDark(*c['source'],c['rho'],0.)
  print(json.dumps(dict(repeat=i,mu=mu,seconds=time.perf_counter()-t)),flush=True)
 sys.exit()
label=sys.argv[1];binary=sys.argv[2];out=P/label;out.mkdir(exist_ok=True)
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
manifest=dict(inputs=INPUT,absolute_tolerance=0,relative_tolerances=[1e-3,1e-4],cpu=list(os.sched_getaffinity(0)),vbm=importlib.metadata.version('VBMicrolensing'),binary=str(P/binary),binary_sha256=hashlib.sha256((P/binary).read_bytes()).hexdigest(),runner_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest())
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(out/'runner.py').write_text(pathlib.Path(__file__).read_text())
for c,v in INPUT.items():
 for tol in (1e-3,1e-4):
  for u in (0.,.5):
   for engine in ('algebraic','vbm'):
    key=f'{c}-r{tol}-u{u}-{engine}';path=out/(key+'.json')
    if path.exists():continue
    cmd=[sys.executable,str(__file__),'vbm',c,str(u),str(tol)] if engine=='vbm' else [str(P/binary),'algebraic','0',str(u),str(tol),'3']
    inp=' '.join(map(str,v['source']+[v['rho']]+[a for xy,m in zip(v['lenses'],v['masses']) for a in (*xy,m)]))
    r=dict(case=c,rtol=tol,limb=u,engine=engine,command=cmd)
    try:
     p=subprocess.run(cmd,input=inp,text=True,capture_output=True,timeout=30,preexec_fn=limit);raw=p.stdout;r.update(status='ok' if p.returncode==0 else 'failed',returncode=p.returncode,stderr=p.stderr)
    except subprocess.TimeoutExpired as e:
     raw=e.stdout or '';raw=raw.decode() if isinstance(raw,bytes) else raw;r['status']='timeout'
    (out/(key+'.stdout')).write_text(raw);r['samples']=[json.loads(l) for l in raw.splitlines() if l.startswith('{')];path.write_text(json.dumps(r,indent=2)+'\n');print(key,r['status'],[(s['mu'],round(s['seconds']*1e3,3),s.get('converged')) for s in r['samples']],flush=True)
