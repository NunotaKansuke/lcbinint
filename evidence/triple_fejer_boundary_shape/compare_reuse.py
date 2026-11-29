import ctypes as C,json,os,time,statistics as S,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent.parent;os.sched_setaffinity(0,{0})
dl=C.CDLL('libdl.so.2');dl.dlmopen.argtypes=[C.c_long,C.c_char_p,C.c_int];dl.dlmopen.restype=C.c_void_p
paths={'before':R/'evidence/triple_fejer_rework/first-order-fejer-native.so','lazy':D/'lazy.so','reuse':D/'reuse.so'};libs={}
for k,p in paths.items():
 h=dl.dlmopen(-1,os.fsencode(p),os.RTLD_NOW|os.RTLD_LOCAL);assert h;l=C.CDLL(str(p),handle=h);l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];l.reason.argtypes=[C.c_void_p];l.reason.restype=C.c_char_p;libs[k]=l
configs=[('scalar_before','before',0),('scalar_lazy','lazy',0),('scalar_reuse','reuse',0),('patterson_before','before',1),('patterson_lazy','lazy',1),('patterson_reuse','reuse',1),('fejer_before','before',2),('fejer_lazy','lazy',2),('fejer_reuse','reuse',2)];rows=[]
for ref in json.loads((R/'evidence/triple_post_cleanup_performance/results.json').read_text())['rows']:
 p=[*ref['source'],ref['rho'],.2,.08,1,-.4,.6];states={k:libs[l].create()for k,l,m in configs};samples={k:[]for k,l,m in configs};out={};reasons={}
 for i in range(20):
  order=configs[i%len(configs):]+configs[:i%len(configs)]
  if i%8>=4:order=order[::-1]
  for k,l,m in order:
   o=(C.c_double*24)();t=time.thread_time_ns();libs[l].evaluate(states[k],(C.c_double*8)(*p),ref['limb'],ref['rtol'],m,o);elapsed=(time.thread_time_ns()-t)/1e6
   if i>=4:samples[k].append(elapsed)
   out[k]=list(o);reasons[k]=libs[l].reason(states[k]).decode()
 for k,l,m in configs:libs[l].destroy(states[k])
 rows.append(dict(p=p,limb=ref['limb'],rtol=ref['rtol'],median_ms={k:S.median(a)for k,a in samples.items()},raw_ms=samples,out=out,reasons=reasons,references=ref['references']))
 (D/'reuse-comparison.json').write_text(json.dumps(dict(protocol='One CPU0; isolated namespaces; same geometry/value tolerances/precision; support+integral; 4 warmups +16 rotated/reversed CPU-time samples; setup excluded',hashes={k:hashlib.sha256(p.read_bytes()).hexdigest()for k,p in paths.items()},rows=rows),indent=2))
 print(len(rows),ref['source'],ref['rho'],ref['limb'],ref['rtol'],rows[-1]['median_ms'],flush=True)
