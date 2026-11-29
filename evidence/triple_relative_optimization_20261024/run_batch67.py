import pathlib,json,subprocess,sys,math,time,os,hashlib,importlib.metadata
P=pathlib.Path(__file__).resolve().parent
cases=json.loads((P/'final64-matrix/manifest.json').read_text())['inputs']
if len(sys.argv)>1 and sys.argv[1]=='vbm':
 import VBMicrolensing as v
 payload=json.load(sys.stdin);c=payload['case'];b=v.VBMicrolensing();b.SetMethod(b.Method.Singlepoly);b.Tol=0;b.RelTol=payload['rtol'];b.a1=payload['limb'];b.SetLensGeometry([a for xy,m in zip(c['lenses'],c['masses']) for a in (*xy,m)])
 for i,(x,y) in enumerate([c['source']]+payload['sources']):
  t=time.perf_counter();mu=b.MultiMag(x,y,c['rho']) if payload['limb']==0 else b.MultiMagDark(x,y,c['rho'],0.);elapsed=time.perf_counter()-t;print(json.dumps(dict(index=i-1,seconds=elapsed,mu=mu)),flush=True)
 sys.exit()
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
out=P/'batch67';out.mkdir(exist_ok=True)
manifest=dict(cpu=list(os.sched_getaffinity(0)),absolute_tolerance=0,relative_tolerances=[.001,.0001],vbm=importlib.metadata.version('VBMicrolensing'),binary_sha256=hashlib.sha256((P/'point_batch67').read_bytes()).hexdigest(),runner_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),conditions=[])
for name in ('regular','planet','far','symmetric'):
 c=cases[name]
 for tol in (.001,.0001):
  for limb in (0.,.5):
   sources=[[c['source'][0]+.3*c['rho']*math.cos(2*math.pi*(i+.371)/48),c['source'][1]+.3*c['rho']*math.sin(2*math.pi*(i+.371)/48)] for i in range(48)]
   payload=dict(case=c,rtol=tol,limb=limb,sources=sources);key=f'{name}-r{tol}-u{limb}';manifest['conditions'].append(dict(key=key,**payload));rows={}
   inp=' '.join(map(str,c['source']+[c['rho']]+[a for xy,m in zip(c['lenses'],c['masses']) for a in (*xy,m)]+[a for xy in sources for a in xy]))
   for engine in ('algebraic','vbm'):
    cmd=[str(P/'point_batch67'),str(tol),str(limb),'48'] if engine=='algebraic' else [sys.executable,str(__file__),'vbm']
    r=subprocess.run(cmd,input=inp if engine=='algebraic' else json.dumps(payload),text=True,capture_output=True,timeout=30);(out/f'{key}-{engine}.stdout').write_text(r.stdout);rows[engine]=dict(command=cmd,returncode=r.returncode,stderr=r.stderr,samples=[json.loads(x) for x in r.stdout.splitlines()])
   (out/f'{key}.json').write_text(json.dumps(rows,indent=2)+'\n');(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(key,[(e,len(r['samples']),sum(not x.get('converged',True) for x in r['samples'])) for e,r in rows.items()],flush=True)
