import pathlib,ctypes as C,json,os
P=pathlib.Path(__file__).resolve().parent;os.sched_setaffinity(0,{0})
l=C.CDLL(str(P/'check.so'));l.check.argtypes=[C.c_double]*4+[C.c_int]*2+[C.POINTER(C.c_double)]
rows=[]
for name,x,y,rho in [('regular',.5,.4,.03),('far',2.,1.5,.02),('contact',.1,.15,.15),('large',.1,.15,.3)]:
 for limb in [0.,.5]:
  for lev,angles in ([(2,8),(3,8),(5,64)] if name in ['regular','far'] else [(2,8)]):
   o=(C.c_double*20)();l.check(x,y,rho,limb,lev,angles,o);a=list(o)
   row=dict(case=name,limb=limb,radial_level=lev,angles=angles,out=a);rows.append(row)
   if name in ['regular','far']:
    assert a[0] and a[1]==a[2]==4 and a[7]==a[8]==0,(name,a)
    assert a[6]<1e-8 and abs(a[4]-a[5])<1e-9,(name,a)
   print(name,limb,lev,angles,'count',a[1:4],'max_point_rel',a[6],'wrong',a[7:9],'tracked/general_warm/general_cold_ms',[v*1000 for v in [a[9],a[10],a[12]]],flush=True)
   P.joinpath('points.json').write_text(json.dumps(dict(rows=rows,protocol='Fixed identical nodes and product weights; tracked includes physical point proof and 7 derivatives; general warm/cold solve all degree-ten candidates and return magnification only; node generation and source/support preparation excluded from kernel timings; CPU0 CLOCK_THREAD_CPUTIME_ID; 32 kernel repetitions for 24/56 nodes, 8 cold repetitions; high-order 1984-node check one repetition'),indent=2))
