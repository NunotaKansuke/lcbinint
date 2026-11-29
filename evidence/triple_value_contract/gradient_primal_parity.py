import ctypes as C,json,pathlib,os
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0})
libs=[C.CDLL(str(P/f)) for f in ['before.so','stages.so']]
for l in libs:
 l.create.argtypes=[C.POINTER(C.c_double)];l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.stages.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*5+[C.POINTER(C.c_double)]
rows=[]
for name in ['regular','contact','large','far']:
 for tol in [.001,.0001]:
  for limb in [0.,.5]:
   c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r{tol}-u{limb}-route{int(limb!=0)}.json'));case=c['case'];g=(C.c_double*9)(*[a for z,m in zip(case['lenses'],case['masses']) for a in (*z,m)])
   states=[l.create(g) for l in libs]
   for source in c['sources'][9:]:
    outputs=[]
    for l,s in zip(libs,states):
     out=(C.c_double*30)();l.stages(s,3,*source,case['rho'],limb,tol,out);outputs.append(list(out))
    a,b=outputs;assert a[4] and b[4];assert a[2:5]==b[2:5] and a[6:12]==b[6:12],(name,tol,limb,source,outputs)
    rows.append(dict(case=name,rtol=tol,limb=limb,source=source,outputs=outputs))
   for l,s in zip(libs,states):l.destroy(s)
(P/'gradient-primal-parity.json').write_text(json.dumps(dict(status='PASS',rows=rows),indent=2));print('PASS',len(rows),'value-mesh bitwise primal and work-count comparisons')
