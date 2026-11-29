import sys,pathlib,json,time,statistics,os
P=pathlib.Path(__file__).resolve().parent
ROOT=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)]
sys.path.insert(0,os.environ.get('TRIPLE_PROFILE_BUILD',str(ROOT/'build-triple-native')))
import lcbinint as native
assert pathlib.Path(native._native.__file__).resolve().is_relative_to(ROOT/"build-triple-native")
os.sched_setaffinity(0,{0})
output='direct-'+sys.argv[1]+'.json' if len(sys.argv)>1 else 'direct.json'
report={'package':native.__file__,'extension':native._native.__file__,'rows':[],'samples':[]}
for name in ['regular','contact','large','far']:
 for tol in [.001,.0001]:
  for limb in [0.,.5]:
   c=json.load(open(ROOT/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r{tol}-u{limb}-route{int(limb!=0)}.json'))
   case=c['case']; lenses=[complex(*v) for v in case['lenses']]
   values={False:[],True:[]}
   for warmup in range(9):
    for gradient in [False,True]:
     native.triple_algebraic(lenses,case['masses'],complex(*case['source']),case['rho'],limb=limb,with_gradient=gradient,atol=0.,rtol=tol)
   for cycle in range(16):
    s=c['sources'][9+cycle%8]
    for gradient in ([False,True] if cycle%2==0 else [True,False]):
     start=time.perf_counter()
     r=native.triple_algebraic(lenses,case['masses'],complex(*s),case['rho'],limb=limb,with_gradient=gradient,atol=0.,rtol=tol)
     elapsed=time.perf_counter()-start
     assert r["value_converged"] and (not gradient or r["gradient_reliable"]),r
     v=dict(case=name,rtol=tol,limb=limb,cycle=cycle,gradient=gradient,seconds=elapsed,source=s,result=r)
     report['samples'].append(v)
     values[gradient].append(elapsed)
     P.joinpath(output).write_text(json.dumps(report,indent=2))
   row=dict(case=name,rtol=tol,limb=limb,value_ms=1000*statistics.median(values[False]),gradient_ms=1000*statistics.median(values[True]),increase_percent=100*(statistics.median(values[True])/statistics.median(values[False])-1))
   report['rows'].append(row);print(row,flush=True)
   P.joinpath(output).write_text(json.dumps(report,indent=2))
report['status']='COMPLETE';P.joinpath(output).write_text(json.dumps(report,indent=2))
