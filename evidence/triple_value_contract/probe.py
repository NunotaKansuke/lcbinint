import ctypes as C,pathlib,json,os,time,sys
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0})
l=C.CDLL(str(P/sys.argv[1]));l.create.argtypes=[C.POINTER(C.c_double)];l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.stages.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*5+[C.POINTER(C.c_double)]
refs=json.load(open(R/'evidence/triple_gradient_structure/finite-difference.json'))['rows'];keys=['source_x','source_y','rho','m1','m2','a','bx','by'];rows=[]
for name,limb in dict.fromkeys((r['case'],r['limb']) for r in refs):
 case=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{"large" if name=="large_nearby" else name}-algebraic-r0.001-u{limb}-route{int(limb!=0)}.json'))['case'];src=case['source'] if name!='large_nearby' else [.1258549239677236,.06379371886791989];g=(C.c_double*9)(*[a for z,m in zip(case['lenses'],case['masses']) for a in (*z,m)]);state=l.create(g)
 for tol in [.001,.0001]:
  o=(C.c_double*30)();t=time.thread_time();l.stages(state,int(sys.argv[2]) if len(sys.argv)>2 else 3,*src,case['rho'],limb,tol,o);dt=(time.thread_time()-t)*1000
  checks=[]
  for ref in refs:
   if(ref['case'],ref['limb'])!=(name,limb):continue
   value=o[12+keys.index(ref['parameter'])];d=abs(value-ref['fd']);checks.append(dict(parameter=ref['parameter'],h=ref['h'],analytic=value,fd=ref['fd'],difference=d,relative=d/max(abs(ref['fd']),1e-12),pass_tight=d<=1e-4+2e-4*abs(ref['fd'])))
  row=dict(case=name,limb=limb,rtol=tol,cpu_ms=dt,out=list(o),checks=checks);rows.append(row)
  print(name,limb,tol,round(dt,3),'valid',o[4],o[5],'bad',sum(not c['pass_tight'] for c in checks),'rel',max(c['relative'] for c in checks),flush=True)
 l.destroy(state)
P.joinpath(sys.argv[1]+'.json').write_text(json.dumps(dict(rows=rows),indent=2))
