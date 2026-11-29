import ctypes as C,json,pathlib,sys,os,subprocess,math,time,random,hashlib,resource,statistics
P=pathlib.Path(__file__).resolve().parent
class Out(C.Structure):_fields_=[('mu',C.c_double),('error',C.c_double),('seconds',C.c_double),('samples',C.c_int),('annuli',C.c_int),('converged',C.c_int)]
methods={'Singlepoly':0,'Multipoly':1,'Nopoly':2,'default':-1}
if len(sys.argv)>1 and sys.argv[1]=='worker':
 import VBMicrolensing
 payload=json.load(sys.stdin);engine=payload['engine'];lib=C.CDLL(str(P/('kernel-before.so' if engine=='before' else 'kernel.so')));prefix='algebraic' if engine in ['algebraic','before'] else 'vbm'
 create=getattr(lib,prefix+'_create');create.restype=C.c_void_p
 create.argtypes=[C.POINTER(C.c_double)] if prefix=='algebraic' else [C.c_int,C.POINTER(C.c_double)]
 fn=getattr(lib,prefix+'_point');fn.argtypes=[C.c_void_p]+[C.c_double]*5+[C.c_int,C.POINTER(Out)]
 destroy=getattr(lib,prefix+'_destroy');destroy.argtypes=[C.c_void_p]
 c=payload['case'];g=(C.c_double*9)(*[a for xy,m in zip(c['lenses'],c['masses']) for a in (*xy,m)])
 b=create(g) if prefix=='algebraic' else create(methods[engine],g)
 for index,source in enumerate(payload['sources']):
  r=Out();fn(b,*source,c['rho'],payload['limb'],payload['rtol'],payload['route'],C.byref(r));row={k:getattr(r,k) for k,_ in Out._fields_};row={k:None if isinstance(v,float) and not math.isfinite(v) else v for k,v in row.items()};row.update(index=index,source=source);print(json.dumps(row),flush=True)
 destroy(b);sys.exit()
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
def limits():resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
cases=json.loads((P.parent/'triple_point_benchmark_20261024/stress/manifest.json').read_text())['inputs'];(P/'rows').mkdir(exist_ok=True)
manifest=dict(inputs=cases,rtol=[.001,.0001],atol=0,limb=[0.,.5],cpu=list(os.sched_getaffinity(0)),timing='C++ steady_clock surrounding numerical kernel; transformation and dispatch excluded',sources='one warmup then eight repeated original points and eight distinct offset points',rows=[])
conditions=[]
for name,c in cases.items():
 fresh=[[c['source'][0]+.3*c['rho']*math.cos(2*math.pi*(i+.371)/8),c['source'][1]+.3*c['rho']*math.sin(2*math.pi*(i+.371)/8)] for i in range(8)]
 for tol in [.001,.0001]:
  for limb in [0.,.5]:
   for engine in ['before','algebraic','Singlepoly','Multipoly','Nopoly']:
    conditions.append(dict(name=name,engine=engine,case=c,limb=limb,rtol=tol,route=0 if limb==0 else 1,sources=[c['source']]*9+fresh))
# Same uniform profile through the LD driver, and constructor default verification.
for name in ['regular','planet','far','contact']:
 for engine in ['Singlepoly','Nopoly','default']:
  for tol in [.001,.0001]:conditions.append(dict(name=name,engine=engine,case=cases[name],limb=0.,rtol=tol,route=1,sources=[cases[name]['source']]*9))
random.Random(20261024).shuffle(conditions)
for n,payload in enumerate(conditions):
 key=f"{payload['name']}-{payload['engine']}-r{payload['rtol']}-u{payload['limb']}-route{payload['route']}";f=P/'rows'/f'{key}.json'
 if f.exists():continue
 p=subprocess.run([sys.executable,str(__file__),'worker'],input=json.dumps(payload),text=True,capture_output=True,timeout=60,preexec_fn=limits)
 row=dict(**payload,returncode=p.returncode,stderr=p.stderr,samples=[json.loads(s) for s in p.stdout.splitlines() if s.startswith('{')]);f.write_text(json.dumps(row,indent=2)+'\n');manifest['rows'].append(key);(P/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(n,key,p.returncode,len(row['samples']),flush=True)
