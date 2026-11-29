import json,sys,pathlib
P=pathlib.Path('/rogue1_8/nunota/lcbinint/experiments/algebraic_boundary/evidence/triple_gradient_shape_replay');R=P.parent.parent;build=R/'build-triple-native'
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable'not in str(f)];sys.path.insert(0,str(build))
import lcbinint
assert pathlib.Path(lcbinint._native.__file__).resolve().is_relative_to(build)
fd=json.loads((P.parent/'triple_ld_local_precision/gradient-recheck/finite-difference.json').read_text())['rows'];cache={};rows=[]
for r in fd:
 for tol in[1e-3,1e-4]:
  key=(r['case'],r['limb'],tol)
  if key not in cache:
   z,rho=(.1+.15j,.15)if r['case']=='contact'else(complex(.1258549239677236,.06379371886791989),.3)
   cache[key]=lcbinint.triple_algebraic([0j,1+0j,-.4+.6j],[.72,.2,.08],z,rho,limb=r['limb'],with_gradient=True,atol=0,rtol=tol)
  out=cache[key];assert out['value_converged']and out['gradient_valid']and out['support_complete'];assert out['gradient_policy']=='value_mesh'and not out['smooth_source_used']
  value=dict(zip(out['gradient_parameters'],out['gradient']))[r['parameter']];ref=r['finite_difference_step_sweep'][-1]['fd'];budget=1e-4+2e-4*abs(ref);row=dict(case=r['case'],limb=r['limb'],rtol=tol,parameter=r['parameter'],analytic=value,reference=ref,budget=budget,error=abs(value-ref));rows.append(row);assert row['error']<=budget,row
pathlib.Path('/rogue1_8/nunota/lcbinint/experiments/algebraic_boundary/evidence/triple_fused_transport/public-default-physical.json').write_text(json.dumps(dict(rows=rows,native=str(lcbinint._native.__file__),status='PASS'),indent=2)+'\n');print('PASS',len(rows),'physical components; max budget ratio',max(r['error']/r['budget']for r in rows))
