import pathlib,json,subprocess,os,hashlib
P=pathlib.Path(__file__).resolve().parent;B=P.parent/'triple_uniform_profile';os.sched_setaffinity(0,{0});D=json.load(open(P/'results.json'));conditions=[json.loads(f.read_text()) for f in (B/'conditions').glob('*-algebraic-*.json')]
for r in D['rows']:
 name=f"{r['case']}-u{r['limb']}-r{r['rtol']}";c=next(c for c in conditions if (c['name'],c['limb'],c['rtol'])==(r['case'],r['limb'],r['rtol']))
 path=P/(name+'.data')
 if (P/(name+'.exploratory.data')).exists():continue
 path.rename(P/(name+'.exploratory.data'))
 inp=(P/(name+'.input')).read_text()+' '.join(str(x) for xy in c['sources'][9:] for x in xy)+'\n';(P/(name+'.matched.input')).write_text(inp)
 n=max(200,min(100000,8*round(1800/r['milliseconds']/8)));r['profile_calls']=n
 cmd=['perf','record','-N','-e','cycles:u','-F','997','--call-graph','dwarf,8192','-o',str(path),'--','taskset','-c','0',str(P/'profile'),str(r['limb']),str(r['rtol']),str(n)]
 v=subprocess.run(cmd,input=inp,text=True,capture_output=True);assert v.returncode==0,(name,v.stdout,v.stderr)
 r['profile_stdout']=v.stdout;r['profile_stderr']=v.stderr;print(name,v.stdout.strip(),flush=True)
 (P/'results.json').write_text(json.dumps(D,indent=2)+'\n')
prov=json.load(open(P/'provenance.json'));prov.update(profile_sha256=hashlib.sha256((P/'profile').read_bytes()).hexdigest(),profile_sources='same 8 conditions sources[9:] in order, repeated; same 9 center warmups',exploratory='*.exploratory.data use earlier 0.02 rho offsets and are excluded from final breakdown');(P/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
