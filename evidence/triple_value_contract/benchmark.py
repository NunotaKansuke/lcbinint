import ctypes as C,json,pathlib,os,time,statistics
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent
os.sched_setaffinity(0,{0})
libs={key:C.CDLL(str(P/path)) for key,path in [('before','before.so'),('after','stages.so')]}
for lib in libs.values():
 lib.create.argtypes=[C.POINTER(C.c_double)];lib.create.restype=C.c_void_p;lib.destroy.argtypes=[C.c_void_p];lib.stages.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*5+[C.POINTER(C.c_double)]
rows=[]
for name in ['regular','contact','large','far']:
 for tol in [.001,.0001]:
  for limb in [0.,.5]:
   c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r{tol}-u{limb}-route{int(limb!=0)}.json'));case=c['case'];g=(C.c_double*9)(*[a for z,m in zip(case['lenses'],case['masses']) for a in (*z,m)])
   modes=[('value','after',0),('strict','after',1),('value_mesh','after',3),('before_value_mesh','before',3)]
   states={key:libs[key].create(g) for key in libs};record={key:[] for key,_,_ in modes}
   sources=[case['source']]+c['sources'][9:]
   for i,source in enumerate(sources):
    for key,engine,mode in (modes if i%2 else modes[::-1]):
     out=(C.c_double*30)();cpu=time.thread_time();wall=time.perf_counter();libs[engine].stages(states[engine],mode,*source,case['rho'],limb,tol,out);wall=time.perf_counter()-wall;cpu=time.thread_time()-cpu
     assert out[4] and out[29] and (not mode or out[5]),(name,tol,limb,key,list(out))
     if i:record[key].append(dict(source=source,cpu_ms=cpu*1000,wall_ms=wall*1000,out=list(out)))
   row=dict(case=name,rtol=tol,limb=limb,measurements=record)
   row['median']={key:{field:statistics.median(x[field] for x in data) for field in ['cpu_ms','wall_ms']} for key,data in record.items()}
   rows.append(row);P.joinpath('benchmark.json').write_text(json.dumps(dict(rows=rows,boundary='Reused lens preparation; per-source complete support plus direct integral; no LightCurve/point shortcut; all 8 nearby sources retained',cpu='time.thread_time',affinity=0),indent=2))
   print(name,tol,limb,row['median'],flush=True)
   for key,s in states.items():libs[key].destroy(s)
