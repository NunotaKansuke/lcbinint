import json,pathlib,sys,os
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(R/'build-triple-native'));import lcbinint as n
assert pathlib.Path(n._native.__file__).resolve().is_relative_to(R/'build-triple-native')
os.sched_setaffinity(0,{0})
refs=json.load(open(P/'finite-difference.json'))['rows'];rows=[];calls=[]
keys=['source_x','source_y','rho','m1','m2','a','bx','by']
for name,limb in dict.fromkeys((r['case'],r['limb']) for r in refs):
 case=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{"large" if name=="large_nearby" else name}-algebraic-r0.001-u{limb}-route{int(limb!=0)}.json'))['case']
 source=case['source'] if name!='large_nearby' else [.1258549239677236,.06379371886791989]
 for tol in [1e-3,1e-4]:
  g=n.triple_algebraic([complex(*z) for z in case['lenses']],case['masses'],complex(*source),case['rho'],limb=limb,with_gradient=True,atol=0,rtol=tol)
  assert g['value_converged'] and g['gradient_reliable'] and g['support_complete'],g
  calls.append(dict(case=name,limb=limb,rtol=tol,result=g))
  for ref in refs:
   if (ref['case'],ref['limb'])!=(name,limb):continue
   j=keys.index(ref['parameter']);value=g['canonical_gradient'][j];error=g['canonical_gradient_error_estimate'][j]
   difference=abs(value-ref['fd']);fd_uncertainty=1e-4+2e-4*abs(ref['fd'])
   row=dict(case=name,limb=limb,rtol=tol,parameter=ref['parameter'],h=ref['h'],analytic=value,estimated_error=error,fd=ref['fd'],difference=difference,fd_check_allowance=fd_uncertainty)
   rows.append(row);assert difference<=error+fd_uncertainty,row
  print(name,limb,tol,'PASS',flush=True)
(P/'loose-fd.json').write_text(json.dumps(dict(status='PASS',comparisons=rows,calls=calls),indent=2))
