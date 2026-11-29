import pathlib,ctypes as C,json,statistics,os,random
P=pathlib.Path(__file__).resolve().parent
os.sched_setaffinity(0,{0});lib=C.CDLL(str(P/'aspect.so'));lib.event_search.argtypes=[C.POINTER(C.c_double),C.c_double,C.c_double,C.POINTER(C.c_double)]
cases=json.loads((P/'contact-conditions.json').read_text())['cases'];results=[];rng=random.Random(32183)
for name,c in cases.items():
 z=[complex(*z) for z in c['lenses']];rotation=(z[1]-z[0]).conjugate()/abs(z[1]-z[0]);s=(complex(*c['source'])-z[0])*rotation;third=(z[2]-z[0])*rotation
 g=(C.c_double*8)(s.real,s.imag,c['rho'],c['masses'][1],c['masses'][2],abs(z[1]-z[0]),third.real,third.imag)
 conditions=[(ratio,repeat) for ratio in [.25,.5,1,1.5,2,3,4,6,8,12,16] for repeat in range(5)];rng.shuffle(conditions)
 for ratio,repeat in conditions:
  out=(C.c_double*8)();lib.event_search(g,ratio,1e-5,out);row=dict(case=name,ratio=ratio,repeat=repeat,seconds=out[0],events=out[1],boxes=out[2],quad=out[3],complete=out[4],radius_sum=out[7]);results.append(row);assert row['complete'],row
 print(name,[(ratio,round(statistics.median(r['seconds'] for r in results if r['case']==name and r['ratio']==ratio)*1000,3),int(next(r['boxes'] for r in results if r['case']==name and r['ratio']==ratio))) for ratio in [.25,.5,1,1.5,2,3,4,6,8,12,16]],flush=True)
 (P/'aspect-grid-repro.json').write_text(json.dumps(results,indent=2)+'\n')
