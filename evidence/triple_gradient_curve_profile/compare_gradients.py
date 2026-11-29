import pathlib,sys,json,os,math
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(R/'build-triple-native'));import lcbinint as native
os.sched_setaffinity(0,{0});rows=[]
for old in json.load(open(P/'direct.json'))['samples']:
 c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f"{old['case']}-algebraic-r{old['rtol']}-u{old['limb']}-route{int(old['limb']!=0)}.json"));case=c['case']
 r=native.triple_algebraic([complex(*z) for z in case['lenses']],case['masses'],complex(*old['source']),case['rho'],limb=old['limb'],with_gradient=old['gradient'],atol=0.,rtol=old['rtol'])
 b=old['result'];assert r['value_converged'] and r['support_complete'] and (not old['gradient'] or r['gradient_reliable']),(old,r)
 assert abs(r['mu']-b['mu'])<=r['error_estimate']+b['error_estimate']+1e-10,(old,r)
 if old['gradient']:
  for g,h,e,f in zip(r['canonical_gradient'],b['canonical_gradient'],r['canonical_gradient_error_estimate'],b['canonical_gradient_error_estimate']):
   assert abs(g-h)<=e+f+1e-8,(old,r)
 rows.append(dict(case=old['case'],rtol=old['rtol'],limb=old['limb'],source=old['source'],gradient=old['gradient'],before=b,after=r))
P.joinpath('gradient-parity.json').write_text(json.dumps(dict(status='PASS',rows=rows),indent=2));print('PASS',len(rows),'same-input value/gradient comparisons with old reported error estimates')
