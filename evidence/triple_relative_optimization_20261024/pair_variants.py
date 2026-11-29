import pathlib,json,subprocess,os,random,statistics
p=pathlib.Path(__file__).resolve().parent
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
cs=json.loads((p.parent/'triple_point_benchmark_20261024/stress/manifest.json').read_text())['inputs']
rows=[];rng=random.Random(1004)
for name in ('regular','contact','large','asymmetric','planet','far','symmetric'):
 v=cs[name];inp=' '.join(map(str,v['source']+[v['rho']]+[a for xy,m in zip(v['lenses'],v['masses']) for a in (*xy,m)]))
 for block in range(3):
  variants=['no_seed40','midjac41','dyadic44','centre47'];rng.shuffle(variants)
  for variant in variants:
   r=subprocess.run([str(p/variant),'algebraic','0','0','.001','7'],input=inp,text=True,capture_output=True,timeout=30)
   rows.append(dict(case=name,block=block,variant=variant,raw=r.stdout,samples=[json.loads(l) for l in r.stdout.splitlines()]))
 for variant in ('no_seed40','midjac41','dyadic44','centre47'):
  ds=[x for r in rows if r['case']==name and r['variant']==variant for x in r['samples'][1:]]
  print(name,variant,round(statistics.median(x['seconds'] for x in ds)*1e3,3),all(x['converged'] for x in ds),flush=True)
(p/'paired-variants47.json').write_text(json.dumps(rows,indent=2)+'\n')
