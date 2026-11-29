import ctypes as C,json,pathlib,os,statistics
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent
os.sched_setaffinity(0,{0})
libs=[C.CDLL(str(P/n)) for n in ['before.so','stages.so']]
for l in libs:
 l.create.argtypes=[C.POINTER(C.c_double)];l.create.restype=C.c_void_p
 l.destroy.argtypes=[C.c_void_p];l.stages.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*5+[C.POINTER(C.c_double)]
rows=[];raw=[]
for name in ['regular','contact','large','far']:
 for tol in [.001,.0001]:
  for limb in [0.,.5]:
   c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r{tol}-u{limb}-route{int(limb!=0)}.json'));case=c['case']
   g=(C.c_double*9)(*[a for z,m in zip(case['lenses'],case['masses']) for a in (*z,m)])
   states=[l.create(g) for l in libs];times=[[],[]]
   for cycle in range(9):
    s=c['sources'][9+cycle%8];outputs=[None,None]
    for engine in ([0,1] if cycle%2 else [1,0]):
     out=(C.c_double*30)();libs[engine].stages(states[engine],1,*s,case['rho'],limb,tol,out)
     assert out[4] and out[5] and out[29],(name,tol,limb,list(out))
     outputs[engine]=list(out)
     if cycle:times[engine].append(out[0]+out[1])
    a,b=outputs
    assert abs(a[2]-b[2])<=a[3]+b[3]+1e-10
    for j in range(8):assert abs(a[12+j]-b[12+j])<=a[21+j]+b[21+j]+1e-8
    raw.append(dict(case=name,tol=tol,limb=limb,cycle=cycle,outputs=outputs))
   row=dict(case=name,rtol=tol,limb=limb,before_ms=1000*statistics.median(times[0]),after_ms=1000*statistics.median(times[1]),paired_speedup=statistics.median(a/b for a,b in zip(*times)))
   rows.append(row);print(row,flush=True)
   for l,s in zip(libs,states):l.destroy(s)
   P.joinpath('comparison.json').write_text(json.dumps(dict(rows=rows,raw=raw),indent=2))
