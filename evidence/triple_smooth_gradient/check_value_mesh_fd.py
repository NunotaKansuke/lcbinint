import json,pathlib,sys,os,math
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(R/'build-triple-native'));import lcbinint as n
assert pathlib.Path(n._native.__file__).resolve().is_relative_to(R/'build-triple-native');os.sched_setaffinity(0,{0})
refs=json.load(open(P/'finite-difference.json'))['rows'];rows=[];calls=[]
keys=['source_x','source_y','rho','m1','m2','a','bx','by']
for name,limb in dict.fromkeys((r['case'],r['limb']) for r in refs):
 case=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{"large" if name=="large_nearby" else name}-algebraic-r0.001-u{limb}-route{int(limb!=0)}.json'))['case']
 source=case['source'] if name!='large_nearby' else [.1258549239677236,.06379371886791989]
 for tol in [1e-3,1e-4]:
  g=n.triple_algebraic([complex(*z) for z in case['lenses']],case['masses'],complex(*source),case['rho'],limb=limb,with_gradient=True,atol=0,rtol=tol,gradient_policy='value_mesh')
  assert g['value_converged'] and g['gradient_valid'] and not g['gradient_precision_checked'] and not g['gradient_reliable'],g
  calls.append(dict(case=name,limb=limb,rtol=tol,result=g))
  for ref in refs:
   if (ref['case'],ref['limb'])!=(name,limb):continue
   j=keys.index(ref['parameter']);value=g['canonical_gradient'][j];diff=abs(value-ref['fd']);allowance=1e-4+2e-4*abs(ref['fd'])
   rows.append(dict(case=name,limb=limb,rtol=tol,parameter=ref['parameter'],h=ref['h'],analytic=value,fd=ref['fd'],difference=diff,scaled_difference=diff/max(abs(ref['fd']),1e-12),within_strict_diagnostic=diff<=allowance))
P.joinpath('value-mesh-fd.json').write_text(json.dumps(dict(status='finite and converged; derivative accuracy unchecked by contract',rows=rows,calls=calls),indent=2))
print('value_mesh FD diagnostics',len(rows),'outside tight diagnostic',sum(not r['within_strict_diagnostic'] for r in rows),'max relative',max(r['scaled_difference'] for r in rows))
