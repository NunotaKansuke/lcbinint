import pathlib,subprocess,json,os,statistics,hashlib,resource,math
P=pathlib.Path(__file__).resolve().parent;R=P.parent/'triple_relative_optimization_20261024'
os.sched_setaffinity(0,{0})
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
base=P.parent/'triple_contact_uniform_optimization_20261025'/'point-final';new=P/'point-final';ref=R/'point_reference64'
cases=json.loads((P.parent/'triple_point_benchmark_20261024/stress/manifest.json').read_text())['inputs']
cases={k:v for k,v in cases.items() if k in ['contact','large','contact_rotated','collinear']}
for i,line in enumerate((P.parent/'triple_contact_optimization_20261024'/'grazing-inputs.txt').read_text().splitlines()):
 x,y,r=map(float,line.split());cases[f'grazing{i}']=dict(lenses=[[0.,0.],[1.,0.],[-.4,.6]],masses=[.72,.2,.08],source=[x,y],rho=r)
report=dict(cases=cases,absolute_tolerance=0,affinity=list(os.sched_getaffinity(0)),binaries={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [base,new,ref]},rows=[],references=[])
def save():(P/'paired.json').write_text(json.dumps(report,indent=2)+'\n')
def run(binary,c,u,tol,repeats,engine='algebraic'):
 inp=' '.join(map(str,c['source']+[c['rho']]+[a for xy,m in zip(c['lenses'],c['masses']) for a in (*xy,m)]))
 try:
  p=subprocess.run([str(binary),engine,'0',str(u),str(tol),str(repeats)],input=inp,text=True,capture_output=True,timeout=20)
  samples=[json.loads(l) for l in p.stdout.splitlines() if l.startswith('{')]
  return dict(returncode=p.returncode,samples=samples,stderr=p.stderr)
 except subprocess.TimeoutExpired:return dict(status='timeout')
for i,(name,c) in enumerate(cases.items()):
 for u in [0.,.5]:
  r=next(z['result'] for z in json.loads((P.parent/'triple_contact_optimization_20261024'/'paired.json').read_text())['references'] if z['case']==name and z['limb']==u);report['references'].append(dict(case=name,limb=u,result=r));save()
  for tol in [1e-3,1e-4]:
   row=dict(case=name,limb=u,rtol=tol);report['rows'].append(row)
   for label,binary in ([('before',base),('after',new)] if i%2==0 else [('after',new),('before',base)]):row[label]=run(binary,c,u,tol,5)
   for label in ['before','after']:
    z=row[label].get('samples',[]);row[label]['median_seconds']=statistics.median(v['seconds'] for v in z[1:]) if len(z)>1 else None
    if z and r.get('samples') and r['samples'][0]['converged']:
     row[label]['relative_difference']=abs(z[-1]['mu']/r['samples'][0]['mu']-1) if z[-1]['mu'] else None
   save();print(name,u,tol,row['before']['median_seconds'],row['after']['median_seconds'],flush=True)
