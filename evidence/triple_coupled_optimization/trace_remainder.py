import ctypes as C,json,os,math
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'patterson-trace.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate_tuned.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.c_double,C.c_int,C.POINTER(C.c_double)];l.panel_record.argtypes=[C.c_int,C.POINTER(C.c_double)];l.panel_cell.argtypes=[C.c_int,C.c_int,C.POINTER(C.c_double)]
fixture=next(r for r in json.loads((P/'patterson-broad.json').read_text())['rows'] if r['base']==0 and r['repeat']==0 and r['limb']==.5 and r['rtol']==1e-3);rows=[];den=math.pi*fixture['p'][2]**2*(1-.5/3)
for minimum in [3,5]:
 h=l.create();o=(C.c_double*24)();l.evaluate_tuned(h,(C.c_double*8)(*fixture['p']),.5,1e-3,minimum,1,8,o);l.destroy(h);panels=[]
 for i in range(l.panel_count()):
  q=(C.c_double*25)();l.panel_record(i,q);cells=[]
  for j in range(int(q[5])):
   c=(C.c_double*5)();l.panel_cell(i,j,c);cells.append(list(c))
  row=dict(output=list(q),cells=cells,dx=.5*(q[9]+q[17])/den,mu=.5*(q[7]+q[8])/den);panels.append(row)
 rows.append(dict(minimum=minimum,output=list(o),panels=panels))
for row in rows:
 print('MINIMUM',row['minimum'],'dx',row['output'][12])
 for panel in sorted(row['panels'],key=lambda r:r['output'][0]):print('band',panel['output'][:7],'mu',panel['mu'],'dx',panel['dx'],'cells',panel['cells'])
(P/'patterson-panel-trace.json').write_text(json.dumps(dict(fixture=fixture,rows=rows),indent=2))
