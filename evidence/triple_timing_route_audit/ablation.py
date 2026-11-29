import ctypes as C,json,pathlib,os,time,statistics
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0})
libs={k:C.CDLL(str(P/f)) for k,f in [('normal','stages.so'),('disabled','no-source-disk.so')]}
for l in libs.values():
 l.create.argtypes=[C.POINTER(C.c_double)];l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.stages.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*5+[C.POINTER(C.c_double)]
rows=[]
for name in ['regular','far']:
 for tol in [.001,.0001]:
  for limb in [0.,.5]:
   c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r{tol}-u{limb}-route{int(limb!=0)}.json'))['case'];g=(C.c_double*9)(*[a for z,m in zip(c['lenses'],c['masses']) for a in (*z,m)])
   modes=[('value','normal',0),('gradient','normal',3),('gradient_no_disk','disabled',3)];states={key:libs[lib].create(g) for key,lib,mode in modes};data={key:[] for key,lib,mode in modes}
   for i in range(30):
    for key,lib,mode in (modes if i%2 else modes[::-1]):
     out=(C.c_double*30)();cpu=time.thread_time_ns();libs[lib].stages(states[key],mode,*c['source'],c['rho'],limb,tol,out);cpu=(time.thread_time_ns()-cpu)/1e6
     assert out[4] and out[29] and (not mode or out[5]),(name,tol,limb,key,list(out))
     if i>=6:data[key].append(dict(cpu_ms=cpu,out=list(out)))
   med={key:statistics.median(x['cpu_ms'] for x in value) for key,value in data.items()};rows.append(dict(case=name,rtol=tol,limb=limb,samples=data,median_cpu_ms=med))
   for key,lib,mode in modes:libs[lib].destroy(states[key])
   P.joinpath('ablation.json').write_text(json.dumps(dict(rows=rows,change='Only smooth-source dispatch disabled in overlay; production unchanged; component partition retained',protocol='Separate prepared states per policy, 6 warmups +24 measurements, alternating order; CPU0 thread CPU ms'),indent=2));print(name,tol,limb,med,flush=True)
