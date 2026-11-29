import ctypes as C,json,os,time,statistics as S,sys
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/(sys.argv[1] if len(sys.argv)>1 else 'profile.so')));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];l.get_profile.argtypes=[C.POINTER(C.c_double)];l.get_chart_profile.argtypes=[C.POINTER(C.c_double)];l.panel_record.argtypes=[C.c_int,C.POINTER(C.c_double)];l.panel_cell.argtypes=[C.c_int,C.c_int,C.POINTER(C.c_double)];rows=[]
for name,p in [('contact',[.1,.15,.15,.2,.08,1.,-.4,.6]),('large',[.1258549239677236,.06379371886791989,.3,.2,.08,1.,-.4,.6])]:
 for u in [0.,.5]:
  for tol in [1e-3,1e-4]:
   h=l.create();samples=[]
   for k in range(12):
    n0=l.panel_count();l.reset_profile();o=(C.c_double*24)();q=(C.c_double*12)();t=time.thread_time_ns();l.evaluate(h,(C.c_double*8)(*p),u,tol,2,o);dt=(time.thread_time_ns()-t)/1e6;l.get_profile(q);c=(C.c_double*6)();l.get_chart_profile(c);kinds={}
    for index in range(n0,l.panel_count()):
     record=(C.c_double*25)();l.panel_record(index,record)
     for cell in range(int(record[5])):
      packet=(C.c_double*5)();l.panel_cell(index,cell,packet);kind=int(packet[0]);kinds[kind]=kinds.get(kind,0)+1
    if k>=4:samples.append(dict(cpu_ms=dt,phase_ms=[v/1e6 for v in q[:6]],calls=list(q[6:]),output=list(o),chart_ms=[v/1e6 for v in c[:3]],chart_calls=list(c[3:]),cell_kinds=kinds))
   l.destroy(h);med=[S.median(r['phase_ms'][j]for r in samples)for j in range(6)];cpu=S.median(r['cpu_ms']for r in samples);row=dict(case=name,limb=u,rtol=tol,cpu_ms=cpu,phases=dict(zip(['topology','endpoints','chart_inclusive','pair','angular_inclusive','boundary_witness'],med)),raw=samples);rows.append(row);print(name,u,tol,round(cpu,3),'chart',[round(S.median(v['chart_ms'][j]for v in samples),3)for j in range(3)],'cells',samples[-1]['cell_kinds'],{k:round(v,3)for k,v in row['phases'].items()},flush=True)
(P/(sys.argv[2] if len(sys.argv)>2 else 'profile.json')).write_text(json.dumps(dict(note='Phase scopes use thread CPU clocks and may be nested. Instrumented timing is diagnostic, not release speed.',rows=rows),indent=2))
