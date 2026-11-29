import ctypes as C,json,os,time,statistics,hashlib,platform,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0})
l=C.CDLL(str(P/(sys.argv[1] if len(sys.argv)>1 else 'diagnostic.so')));l.create.argtypes=[C.POINTER(C.c_double)];l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p]+[C.c_double]*5+[C.POINTER(C.c_double)]
d=json.loads((R/'evidence/triple_natural_integral_benchmark/results.json').read_text());c=json.loads((R/'evidence/triple_resultant_degree_reduction/conditions/contact-algebraic-r0.001-u0.0-route0.json').read_text())['case'];g=(C.c_double*9)(*[v for z,m in zip(c['lenses'],c['masses'])for v in (*z,m)])
rows=[]
for case in [x for x in d['rows'] if x['limb']==0]:
 handles={u:l.create(g)for u in [0.,.5]};data={u:[]for u in handles};first={}
 for i in range(13):
  for u in ([0.,.5]if i%2 else [.5,0.]):
   out=(C.c_double*24)();t=time.thread_time_ns();l.evaluate(handles[u],*case['source'],case['rho'],u,case['rtol'],out);dt=(time.thread_time_ns()-t)/1e6;a=list(out)
   assert a[4],(case,u,a)
   rec=dict(cpu_ms=dt,out=a)
   if i==0:first[u]=rec
   if i>=4:data[u].append(rec)
 for u,h in handles.items():l.destroy(h)
 for u in handles:
  row={k:case[k]for k in ['source','rho','rtol']};row['limb']=u;row['samples']=data[u];row['first']=first[u];row['median']=[statistics.median(v['out'][j]for v in data[u])for j in range(23)];row['median_cpu_ms']=statistics.median(v['cpu_ms']for v in data[u]);rows.append(row)
 (P/(sys.argv[2] if len(sys.argv)>2 else 'results.json')).write_text(json.dumps(dict(rows=rows),indent=2))
for tol in [.001,.0001]:
 for rho in [.075,.15,.3]:
  selected=[x for x in rows if x['rtol']==tol and x['rho']==rho]
  for u in [0.,.5]:
   group=[x for x in selected if x['limb']==u];med=[statistics.median(x['median'][j]for x in group)for j in range(23)];print(tol,rho,u,'CPU',statistics.median(x['median_cpu_ms']for x in group),'plan/int',med[:2],'continued/global',med[5:7],'values/quad',med[7:9],'refine',med[9],'events/proj/solves/boxes',med[10:14],flush=True)
(P/('provenance-'+(sys.argv[2] if len(sys.argv)>2 else 'results.json'))).write_text(json.dumps(dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),host=platform.node(),protocol='CPU0, separate prepared state per U/LD and condition, alternating, 4 untimed and9timed same-point calls, source support and integral separately timed; first query retained; counters and value-only; no production changes',hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in [P/'diagnostic.cpp',P/(sys.argv[1] if len(sys.argv)>1 else 'diagnostic.so'),*list((R/'src/lcbinint/magnification/algebraic_boundary/triple').glob('*.hpp'))]}),indent=2))
