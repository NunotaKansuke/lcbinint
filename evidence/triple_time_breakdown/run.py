import pathlib,json,subprocess,os,statistics,hashlib,sys
P=pathlib.Path(__file__).resolve().parent; B=P.parent/'triple_uniform_profile'; os.sched_setaffinity(0,{0})
conditions=[json.loads(f.read_text()) for f in sorted((B/'conditions').glob('*-algebraic-*.json'))]
old=json.load(open(B/'stages.json'))['rows']; rows=[]
for c in conditions:
 name=f"{c['name']}-u{c['limb']}-r{c['rtol']}"; case=c['case']
 inp=' '.join(map(str,[*case['source'],case['rho'],*[v for xy,m in zip(case['lenses'],case['masses']) for v in (*xy,m)]]))+'\n'; (P/(name+'.input')).write_text(inp)
 w=subprocess.Popen([sys.executable,str(B/'stages.py'),'after'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
 w.stdin.write(json.dumps(c)+'\n');w.stdin.flush()
 def call(s):
  w.stdin.write(json.dumps(s)+'\n');w.stdin.flush();return json.loads(w.stdout.readline())
 for _ in range(9):call(case['source'])
 samples=[call(s) for _ in range(4) for s in c['sources'][9:]]
 assert all(s['converged'] for s in samples)
 w.stdin.close();assert w.wait()==0,w.stderr.read()
 ms=statistics.median(s['seconds'] for s in samples)*1000
 row=dict(case=c['name'],limb=c['limb'],rtol=c['rtol'],milliseconds=ms,stage_ms=[1000*statistics.median(s['stages'][j] for s in samples) for j in range(3)],samples=samples)
 n=max(100,min(100000,round(1800/ms))); row['profile_calls']=n
 cmd=['perf','record','-N','-e','cycles:u','-F','997','--call-graph','dwarf,8192','-o',str(P/(name+'.data')),'--','taskset','-c','0',str(B/'profile-after'),str(c['limb']),str(c['rtol']),str(n)]
 proc=subprocess.run(cmd,input=inp,text=True,capture_output=True);row['profile_stdout']=proc.stdout;row['profile_stderr']=proc.stderr;assert proc.returncode==0,(name,proc.stdout,proc.stderr)
 rows.append(row);(P/'results.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\n');print(name,round(ms,4),row['stage_ms'],flush=True)
(P/'provenance.json').write_text(json.dumps(dict(command=sys.argv,source=str(B),kernel_sha256=hashlib.sha256((B/'kernel.so').read_bytes()).hexdigest(),profile_sha256=hashlib.sha256((B/'profile-after').read_bytes()).hexdigest(),cpu=0,frequency=997,callgraph='dwarf,8192',warmups=9,stage_sources='conditions sources[9:] repeated 4 times',profile_sources='0.02 rho sinusoidal offsets; see profile.cpp',precision='unchanged production double with existing fallbacks',rows=len(rows)),indent=2)+'\n')
