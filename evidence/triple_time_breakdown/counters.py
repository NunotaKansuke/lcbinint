import pathlib,json,subprocess,os
P=pathlib.Path(__file__).resolve().parent;B=P.parent/'triple_uniform_profile';os.sched_setaffinity(0,{0});out=[]
for f in sorted((B/'conditions').glob('*-algebraic-*.json')):
 c=json.loads(f.read_text());case=c['case']
 for i,s in enumerate(c['sources'][9:]):
  inp=' '.join(map(str,[*s,case['rho'],*[v for xy,m in zip(case['lenses'],case['masses']) for v in (*xy,m)]]))+'\n'
  v=subprocess.run([str(B/'point-final'),'algebraic','0',str(c['limb']),str(c['rtol']),'2'],input=inp,text=True,capture_output=True);assert v.returncode==0,v.stderr
  rows=[json.loads(x) for x in v.stdout.splitlines()];assert all(x['converged'] for x in rows)
  ref=json.load(open(B/'references'/f"{c['name']}-u{c['limb']}-i{i+1}.json"))['result'];r=rows[-1];err=abs(r['mu']-ref['mu']);assert err<=c['rtol']*abs(ref['mu']) and err<=r['error_estimate']+ref['error_estimate']
  out.append(dict(case=c['name'],limb=c['limb'],rtol=c['rtol'],index=i,source=s,cold=rows[0],repeat=rows[-1],diagnostic_stderr=v.stderr))
(P/'counters.json').write_text(json.dumps(dict(status='PASS',rows=out,note='Two repeated same-point calls per fresh process; second used for structural counters only, not stream timing'),indent=2)+'\n');print(len(out),'PASS')
