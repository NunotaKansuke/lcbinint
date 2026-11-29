import pathlib,json,subprocess,os,math,resource,sys
P=pathlib.Path(__file__).resolve().parent;R=P.parent/'triple_relative_optimization_20261024';cases=json.loads((P.parent/'triple_point_benchmark_20261024/stress/manifest.json').read_text())['inputs'];os.sched_setaffinity(0,{0});(P/'references').mkdir(exist_ok=True)
def limit():resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
for name,c in cases.items():
 sources=[c['source']]+[[c['source'][0]+.3*c['rho']*math.cos(2*math.pi*(i+.371)/8),c['source'][1]+.3*c['rho']*math.sin(2*math.pi*(i+.371)/8)] for i in range(8)]
 for limb in [0.,.5]:
  for j,s in enumerate(sources):
   f=P/'references'/f'{name}-u{limb}-i{j}.json'
   if f.exists():continue
   if j==0:r=json.loads((R/'strict-reference64'/f'{name}-u{limb}.jsonl').read_text());d=dict(source=s,limb=limb,rtol=1e-8,atol=0,maximum_refinements=1024,result=r,reused_reference=True)
   else:
    inp=' '.join(map(str,s+[c['rho']]+[a for xy,m in zip(c['lenses'],c['masses']) for a in (*xy,m)]));cmd=[str(R/'point_reference64'),'raw','0',str(limb),'1e-8','1']
    try:
     p=subprocess.run(cmd,input=inp,text=True,capture_output=True,timeout=30,preexec_fn=limit);d=dict(source=s,limb=limb,command=cmd,input=inp,returncode=p.returncode,stderr=p.stderr,stdout=p.stdout,result=json.loads(p.stdout) if p.stdout.startswith('{') else None)
    except subprocess.TimeoutExpired:d=dict(source=s,limb=limb,status='timeout',result=None)
   f.write_text(json.dumps(d,indent=2)+'\n');print(name,limb,j,d.get('result',{}).get('converged'),flush=True)
