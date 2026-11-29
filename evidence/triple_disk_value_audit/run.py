import pathlib,ctypes as C,json,os,time,statistics
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'stages.so'));l.create.argtypes=[C.POINTER(C.c_double)];l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.stages.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*5+[C.POINTER(C.c_double)]
refs=json.load(open(R/'evidence/triple_timing_route_audit/audit.json'))['rows'];rows=[]
for name in ['regular','far','contact','large']:
 for tol in [.001,.0001]:
  for limb in [0.,.5]:
   c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r{tol}-u{limb}-route{int(limb!=0)}.json'))['case'];g=(C.c_double*9)(*[a for z,m in zip(c['lenses'],c['masses']) for a in (*z,m)]);args=(*c['source'],c['rho'],limb,tol)
   if name in ['contact','large']:
    state=l.create(g);out=(C.c_double*32)();l.stages(state,4,*args,out);l.destroy(state);assert not out[4] and not out[30],(name,list(out));rows.append(dict(case=name,rtol=tol,limb=limb,eligible=False,rejection_out=list(out)));continue
   modes=[0,4,3];states={m:l.create(g) for m in modes};data={str(m):[] for m in modes};first={}
   reference=next(r['reference'] for r in refs if (r['case'],r['rtol'],r['limb'])==(name,tol,limb))
   for i in range(30):
    for m in (modes if i%2 else modes[::-1]):
     out=(C.c_double*32)();cpu=time.thread_time_ns();wall=time.perf_counter_ns();l.stages(states[m],m,*args,out);wall=(time.perf_counter_ns()-wall)/1e6;cpu=(time.thread_time_ns()-cpu)/1e6;a=list(out)
     assert a[4] and a[29] and (m==0 or a[30]),(name,tol,limb,m,a)
     if m==4:assert not a[5] and a[7]==0 and a[12:20]==[0]*8
     if m==3:assert a[5] and a[7]>0
     assert abs(a[2]-reference['mu'])<=a[3]+reference['error_estimate']+1e-10,(name,m,a,reference)
     rec=dict(cpu_ms=cpu,wall_ms=wall,out=a)
     if i==0:first[str(m)]=rec
     if i>=6:data[str(m)].append(rec)
   for s in states.values():l.destroy(s)
   a,b=data['4'][-1]['out'],data['3'][-1]['out'];assert a[2:5]==b[2:5] and a[6]==b[6] and a[9:12]==b[9:12] and a[31]==b[31],(name,a,b)
   cold={str(m):[] for m in modes}
   for i in range(8):
    for m in (modes if i%2 else modes[::-1]):
     out=(C.c_double*32)();cpu=time.thread_time_ns();state=l.create(g);l.stages(state,m,*args,out);l.destroy(state);dt=(time.thread_time_ns()-cpu)/1e6;assert out[4] and out[29];cold[str(m)].append(dict(cpu_ms=dt,out=list(out)))
   med={m:{key:statistics.median(x[key] for x in v) for key in ['cpu_ms','wall_ms']} for m,v in data.items()}
   row=dict(case=name,rtol=tol,limb=limb,eligible=True,input=c,reference=reference,samples=data,first_call=first,median=med,fresh_samples=cold,fresh_median={m:statistics.median(x['cpu_ms'] for x in v) for m,v in cold.items()});rows.append(row)
   P.joinpath('results.json').write_text(json.dumps(dict(rows=rows,modes={'0':'existing algebraic value','4':'diagnostic source-disk value only, primal bounds retained, point tangents skipped, no fallback','3':'existing source-disk value plus gradients, value_mesh policy'},protocol='Separate lens-prepared state per policy, alternating order; 6 warmups plus24 timed identical-source calls; eight fresh states per policy; CPU0 thread CPU and wall ms, same-source support plus integration, no public point/hex shortcuts; source-only point mode still has surrounding zero-gradient bookkeeping'),indent=2));print(name,tol,limb,med,'fresh',row['fresh_median'],flush=True)
P.joinpath('results.json').write_text(json.dumps(dict(rows=rows,modes={'0':'existing algebraic value','4':'diagnostic source-disk value only','3':'source-disk value plus gradients'},protocol='Separate state per policy, 6 warmups +24 timed repeats, alternating order, 8 fresh states; CPU0 thread CPU and wall ms; direct per-source support plus integration; source-only skips point derivatives but retains surrounding zero-gradient bookkeeping; contact/large rejected before timing'),indent=2))
