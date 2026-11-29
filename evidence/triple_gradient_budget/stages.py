import ctypes as C,pathlib,json,statistics,os
P=pathlib.Path(__file__).resolve().parent; R=P.parent.parent
os.sched_setaffinity(0,{0})
l=C.CDLL(str(P/'stages.so'));l.create.argtypes=[C.POINTER(C.c_double)];l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.stages.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*5+[C.POINTER(C.c_double)]
report={'rows':[],'samples':[]}
for name in ['regular','contact','large','far']:
 for tol in [.001,.0001]:
  for limb in [0.,.5]:
   c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r{tol}-u{limb}-route{int(limb!=0)}.json'));case=c['case']
   g=(C.c_double*9)(*[a for z,m in zip(case['lenses'],case['masses']) for a in (*z,m)]);states=[l.create(g),l.create(g)];samples={0:[],1:[]}
   for cycle in range(4):
    s=c['sources'][9+cycle]
    for grad in ([0,1] if cycle%2==0 else [1,0]):
     out=(C.c_double*30)();l.stages(states[grad],2 if grad and os.environ.get("PROFILE_FIXED")=="1" else grad,*s,case['rho'],limb,tol,out)
     row=dict(case=name,rtol=tol,limb=limb,cycle=cycle,gradient=bool(grad),source=s,**dict(zip(['support_s','integral_s','mu','error','converged','gradient_reliable','values','derivatives','quad','refinements','boxes','events'],out)))
     row.update(canonical_gradient=list(out[12:20]),gradient_error=list(out[21:29]),moving_panels=out[20])
     report['samples'].append(row)
     if cycle:samples[grad].append(row)
   summary=dict(case=name,rtol=tol,limb=limb)
   for grad in [0,1]:
    for key in ['support_s','integral_s','values','quad','refinements']:
     summary[f'{grad}_{key}']=statistics.median(r[key] for r in samples[grad])
    summary[f'{grad}_passed']=all(r['converged'] and (not grad or r['gradient_reliable']) for r in samples[grad])
   report['rows'].append(summary);P.joinpath('stages.json').write_text(json.dumps(report,indent=2));print(summary,flush=True)
   for s in states:l.destroy(s)
