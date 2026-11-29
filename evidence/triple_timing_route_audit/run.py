import ctypes as C,json,pathlib,os,time,statistics,sys,hashlib
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent
os.sched_setaffinity(0,{0});sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(R/'build-triple-native'));import lcbinint as n
assert pathlib.Path(n._native.__file__).resolve().is_relative_to(R/'build-triple-native')
l=C.CDLL(str(P/'stages.so'));l.create.argtypes=[C.POINTER(C.c_double)];l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p]
for f in [l.stages,l.radial_only]:f.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*5+[C.POINTER(C.c_double)]
rows=[]
for name in ['regular','far']:
 for tol in [1e-3,1e-4]:
  for limb in [0.,.5]:
   c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r{tol}-u{limb}-route{int(limb!=0)}.json'))['case'];g=(C.c_double*9)(*[a for z,m in zip(c['lenses'],c['masses']) for a in (*z,m)]);source=c['source'];args=(*source,c['rho'],limb,tol)
   metadata={}
   for mode in [0,3]:
    metadata[str(mode)]=n.triple_algebraic([complex(*z) for z in c['lenses']],c['masses'],complex(*source),c['rho'],limb=limb,atol=0,rtol=tol,with_gradient=bool(mode),gradient_policy='value_mesh')
   reference=n.triple_algebraic([complex(*z) for z in c['lenses']],c['masses'],complex(*source),c['rho'],limb=limb,atol=1e-10,rtol=1e-8)
   assert reference['value_converged'],reference
   experiments={}
   for route,fn in [('normal',l.stages),('radial_only',l.radial_only)]:
    data={str(mode):[] for mode in [0,3]};states={mode:l.create(g) for mode in [0,3]}
    for i in range(30):
     for mode in ([0,3] if i%2 else [3,0]):
      out=(C.c_double*30)();cpu=time.thread_time_ns();wall=time.perf_counter_ns();fn(states[mode],mode,*args,out);wall=(time.perf_counter_ns()-wall)/1e6;cpu=(time.thread_time_ns()-cpu)/1e6
      assert out[4] and out[29] and (not mode or out[5]),(route,name,tol,limb,mode,list(out))
      assert abs(out[2]-reference['mu'])<=out[3]+reference['error_estimate']+1e-10,(name,mode,out[2],reference)
      if i>=6:data[str(mode)].append(dict(cpu_ms=cpu,wall_ms=wall,support_ms=out[0]*1000,integral_ms=out[1]*1000,out=list(out)))
    for state in states.values():l.destroy(state)
    experiments[route]=dict(samples=data,median={mode:{key:statistics.median(x[key] for x in samples) for key in ['cpu_ms','wall_ms','support_ms','integral_ms']} for mode,samples in data.items()})
   # Fresh independent states on every call; initialization included in timer.
   data={str(mode):[] for mode in [0,3]}
   for i in range(8):
    for mode in ([0,3] if i%2 else [3,0]):
     out=(C.c_double*30)();cpu=time.thread_time_ns();state=l.create(g);l.stages(state,mode,*args,out);l.destroy(state);cpu=(time.thread_time_ns()-cpu)/1e6;assert out[4] and out[29];data[str(mode)].append(dict(cpu_ms=cpu,out=list(out)))
   experiments['fresh']=dict(samples=data,median={mode:statistics.median(x['cpu_ms'] for x in samples) for mode,samples in data.items()})
   row=dict(case=name,rtol=tol,limb=limb,metadata=metadata,reference=reference,experiments=experiments);rows.append(row)
   P.joinpath('audit.json').write_text(json.dumps(dict(rows=rows,affinity=0,extension=str(n._native.__file__),extension_sha256=hashlib.sha256(pathlib.Path(n._native.__file__).read_bytes()).hexdigest(),protocol='Separate PreparedRegularSupport per policy; ABBA alternation; 6 warmups +24 timed repeats of identical source; 8 fresh states per policy; all observations retained; radial_only disables component split and gradient source-disk route'),indent=2))
   print(name,tol,limb,{k:v['median'] for k,v in experiments.items()},'disk',metadata['3']['smooth_source_used'],flush=True)
