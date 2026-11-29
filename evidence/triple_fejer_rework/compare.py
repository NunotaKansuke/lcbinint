import ctypes as C,json,os,time,statistics as S,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent.parent;os.sched_setaffinity(0,{0})
dl=C.CDLL('libdl.so.2');dl.dlmopen.argtypes=[C.c_long,C.c_char_p,C.c_int];dl.dlmopen.restype=C.c_void_p
paths={'current':R/'evidence/strict_path_removal_20261028/triple-final.so','fejer':D/'fejer.so'};libs={}
for k,p in paths.items():
 h=dl.dlmopen(-1,os.fsencode(p),os.RTLD_NOW|os.RTLD_LOCAL);assert h;l=C.CDLL(str(p),handle=h);l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];l.reason.argtypes=[C.c_void_p];l.reason.restype=C.c_char_p;libs[k]=l
libs['fejer'].evaluate_controlled.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_double,C.c_int,C.c_double,C.c_int,C.POINTER(C.c_double)]
configs=[('scalar','current',0),('patterson','current',2),('fejer_half','fejer',3),('fejer_one','fejer',4)];rows=[]
for ref in json.loads((R/'evidence/triple_post_cleanup_performance/results.json').read_text())['rows']:
 p=[*ref['source'],ref['rho'],.2,.08,1,-.4,.6];states={k:libs[l].create()for k,l,m in configs};samples={k:[]for k,l,m in configs};out={};reasons={}
 for i in range(20):
  order=configs[i%len(configs):]+configs[:i%len(configs)]
  if i%8>=4:order=order[::-1]
  for k,l,m in order:
   o=(C.c_double*24)();os.environ['FEJER_MIN']=str(m if m>=3 else 0);t=time.thread_time_ns();(libs[l].evaluate_controlled(states[k],(C.c_double*8)(*p),ref['limb'],ref['rtol'],.5 if m==3 else 1.,m,1.,6,o) if m>=3 else libs[l].evaluate(states[k],(C.c_double*8)(*p),ref['limb'],ref['rtol'],m,o));elapsed=(time.thread_time_ns()-t)/1e6
   if i>=4:samples[k].append(elapsed)
   out[k]=list(o);reasons[k]=libs[l].reason(states[k]).decode()
 for k,l,m in configs:libs[l].destroy(states[k])
 rows.append(dict(p=p,limb=ref['limb'],rtol=ref['rtol'],median_ms={k:S.median(a)for k,a in samples.items()},raw_ms=samples,out=out,reasons=reasons,references=ref['references']))
 (D/'comparison.json').write_text(json.dumps(dict(protocol='One CPU0; isolated namespaces; same geometry/value tolerances/precision; support+integral; 4 warmups +16 rotated/reversed CPU-time samples; setup excluded',hashes={k:hashlib.sha256(p.read_bytes()).hexdigest()for k,p in paths.items()},rows=rows),indent=2))
 print(len(rows),ref['source'],ref['rho'],ref['limb'],ref['rtol'],rows[-1]['median_ms'],flush=True)
