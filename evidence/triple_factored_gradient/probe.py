import ctypes as C,json,pathlib,os,time,statistics,sys
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0})
libs=[C.CDLL(str(P/n)) for n in sys.argv[1:]]
for l in libs:
 l.create.argtypes=[C.POINTER(C.c_double)];l.create.restype=C.c_void_p
 l.destroy.argtypes=[C.c_void_p];l.stages.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*5+[C.POINTER(C.c_double)]
rows=[]
for name in ['regular','contact','large','far']:
 for tol in [.001,.0001]:
  for limb in [0.,.5]:
   c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r{tol}-u{limb}-route{int(limb!=0)}.json'));case=c['case'];g=(C.c_double*9)(*[a for z,m in zip(case['lenses'],case['masses']) for a in (*z,m)])
   states=[l.create(g) for l in libs];outrows=[]
   for cycle in range(3):
    outputs=[None]*len(libs)
    for i in (range(len(libs)) if cycle%2 else reversed(range(len(libs)))):
     a=(C.c_double*30)();libs[i].stages(states[i],1,*c['sources'][9+cycle],case['rho'],limb,tol,a);outputs[i]=list(a)
     if hasattr(libs[i],"factored_work"):
      work=(C.c_double*2)();libs[i].factored_work(work);outputs[i]+=list(work)
    outrows.append(outputs)
   row=dict(case=name,tol=tol,limb=limb,outputs=outrows);rows.append(row)
   print(name,tol,limb,[(round(statistics.median(o[i][1]*1000 for o in outrows),3),outrows[-1][i][4:10],outrows[-1][i][30:]) for i in range(len(libs))],flush=True)
   for l,s in zip(libs,states):l.destroy(s)
   (P/'probe.json').write_text(json.dumps(dict(libraries=sys.argv[1:],rows=rows),indent=2))
