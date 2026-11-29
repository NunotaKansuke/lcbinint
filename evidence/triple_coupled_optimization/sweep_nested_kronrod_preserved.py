import ctypes as C,json,math,os
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'nested-kronrod-preserved.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate_charted.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
fixtures=[]
for i,r in enumerate(json.loads((P/'patterson-hermite-broad.json').read_text())['rows']):
 if r['limb']==0:fixtures.append(dict(group='broad',index=i,p=r['p'],rtol=r['rtol'],reference=r['reference']))
for name in ['holdout-release.json','holdout-extremes-release.json']:
 for r in json.loads((P.parent/'triple_gradient_shape_replay'/name).read_text())['rows']:
  if r['limb']!=0:continue
  c=r['case'];fixtures.append(dict(group=name,index=r['index'],p=[*c['source'],c['rho'],*c['masses'][1:],c['lenses'][1][0],*c['lenses'][2]],rtol=r['rtol'],reference=r['strict']['output']))
for r in json.loads((P/'shared-angular-paired.json').read_text())['rows']:
 if r['limb']!=0:continue
 reference=[0.]*24;reference[0]=r['output']['after_value'][0];reference[12:20]=r['canonical_fd'];fixtures.append(dict(group='independent-FD-'+r['case'],index=r['rtol'],p=r['canonical_geometry'],rtol=r['rtol'],reference=reference))
results=[]
for width in [2.,3.,4.,5.,6.,8.]:
 for minimum in [0,3]:
  rows=[]
  for f in fixtures:
   h=l.create();o=(C.c_double*24)();l.evaluate_charted(h,(C.c_double*8)(*f['p']),0.,f['rtol'],width,minimum,o);l.destroy(h);ref=f['reference'];ratio=max(abs(x-y)/(1e-4+2e-4*abs(y))for x,y in zip(o[12:20],ref[12:20]));valid=bool(o[2]and o[3]and o[4]and math.isfinite(ratio)and ratio<=1);rows.append(dict(**f,output=list(o),ratio=ratio,valid=valid))
  row=dict(width=width,minimum=minimum,rows=rows);results.append(row);(P/'nested-kronrod-preserved-sweep.json').write_text(json.dumps(results,indent=2)+'\n');print(width,minimum,sum(r['valid']for r in rows),'/',len(rows),flush=True)
  for r in rows:
   if not r['valid']:print('FAIL',r['group'],r['index'],r['ratio'],bool(r['output'][2]),flush=True)
