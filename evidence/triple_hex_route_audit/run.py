import pathlib,json,ctypes as C,os,time,statistics
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0});normal=C.CDLL(str(P/'router.so'));normal.create.argtypes=[C.POINTER(C.c_double),C.c_double,C.c_double];normal.create.restype=C.c_void_p;normal.destroy.argtypes=[C.c_void_p];normal.evaluate.argtypes=[C.c_void_p]+[C.c_double]*3+[C.POINTER(C.c_double)];normal.reason.restype=C.c_char_p
integral=C.CDLL(str(R/'evidence/triple_disk_value_audit/stages.so'));integral.create.argtypes=[C.POINTER(C.c_double)];integral.create.restype=C.c_void_p;integral.destroy.argtypes=[C.c_void_p];integral.stages.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*5+[C.POINTER(C.c_double)]
refs=json.load(open(R/'evidence/triple_timing_route_audit/audit.json'))['rows'];rows=[]
for name in ['regular','far']:
 for tol in [0.,.001,.0001]:
  for limb in [0.,.5]:
   c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r{tol or .001}-u{limb}-route{int(limb!=0)}.json'))['case'];g=(C.c_double*9)(*[a for z,m in zip(c['lenses'],c['masses']) for a in (*z,m)]);reference=next(r['reference'] for r in refs if (r['case'],r['rtol'],r['limb'])==(name,tol or .001,limb))
   states={'router':normal.create(g,limb,tol),'algebraic':integral.create(g),'disk':integral.create(g)};data={k:[] for k in states};reason=''
   modes=list(states)
   for i in range(20):
    for key in (modes if i%2 else modes[::-1]):
     out=(C.c_double*32)();t=time.thread_time_ns()
     if key=='router':normal.evaluate(states[key],*c['source'],c['rho'],out)
     else:integral.stages(states[key],0 if key=='algebraic' else 4,*c['source'],c['rho'],limb,tol or .001,out)
     dt=(time.thread_time_ns()-t)/1e6;a=list(out)
     if key=='router':
      reason=normal.reason().decode();assert a[0] in [0,1] and a[3],(name,tol,limb,a,reason)
     else:assert a[4] and a[29],(name,tol,limb,key,a)
     if i>=4:data[key].append(dict(cpu_ms=dt,out=a))
   normal.destroy(states['router']);integral.destroy(states['algebraic']);integral.destroy(states['disk'])
   a=data['router'][-1]['out'];rel=abs(a[1]-reference['mu'])/reference['mu'];assert rel<=(tol or .001),(name,tol,limb,rel)
   row=dict(case=name,rtol=tol,limb=limb,input=c,method=int(a[0]),reason=reason,reference=reference,relative_difference=rel,samples=data,median_cpu_ms={k:statistics.median(x['cpu_ms'] for x in v) for k,v in data.items()});rows.append(row)
   P.joinpath('results.json').write_text(json.dumps(dict(rows=rows,methods={'0':'point_source','1':'hexadecapole'},protocol='Native default FiniteSourceMagnifier::triple_mag, Cartesian default finite_mode1 with standard point/hex gating; explicit rtol versus no-explicit-tolerance; compare forced integrators with rtol=(requested or1e-3). Separate states per route, 4 warmups+16 timed identical-source queries, alternating order, CPU0 thread CPU; normal router timing includes center point magnification, forced integral timing excludes public dispatch/frame/result overhead'),indent=2));print(name,tol,limb,'method',a[0],reason,'relative diff',rel,'ms',row['median_cpu_ms'],flush=True)
