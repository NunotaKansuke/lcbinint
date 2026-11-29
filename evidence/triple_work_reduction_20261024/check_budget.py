import pathlib,sys,json,math
P=pathlib.Path(__file__).resolve().parent;build=P.parents[1]/'build-triple-native'
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(build));import lcbinint
r=lcbinint.triple_algebraic([0j,1+0j,-.4+.6j],[.72,.2,.08],.5+.4j,.03,atol=0,rtol=1e-3,event_box_budget=1)
assert not r['value_converged'] and not r['support_complete'] and r['stop']=='event_box_budget',r
assert r['parameter_derivative_evaluations']==0,r
r={k:None if isinstance(v,float) and not math.isfinite(v) else v for k,v in r.items()}
(P/'public-budget73.json').write_text(json.dumps(dict(status='PASS',result=r),indent=2)+'\n')
print('PASS: prepared route preserves the requested event-box budget')
