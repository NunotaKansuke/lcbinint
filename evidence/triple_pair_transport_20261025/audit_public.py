import pathlib,sys,json,hashlib,subprocess
P=pathlib.Path(__file__).resolve().parent
R=P.parent/'triple_relative_optimization_20261024'
root=P.parents[1];build=root/'build-triple-native'
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)]
sys.path.insert(0,str(build));import lcbinint
assert pathlib.Path(lcbinint._native.__file__).resolve().is_relative_to(build)
cases=json.loads((R/'seed81/manifest.json').read_text())['inputs']
report=dict(extension=lcbinint._native.__file__,extension_sha256=hashlib.sha256(pathlib.Path(lcbinint._native.__file__).read_bytes()).hexdigest(),rows=[])
def save():(P/'public-values.json').write_text(json.dumps(report,indent=2)+'\n')
for name,c in cases.items():
 args=([complex(*z) for z in c['lenses']],c['masses'],complex(*c['source']),c['rho'])
 for limb in (0.,.5):
  ref_raw=json.loads((R/'strict-reference64'/f'{name}-u{limb}.jsonl').read_text())
  assert ref_raw['converged'],(name,limb,ref_raw)
  ref=dict(mu=ref_raw['mu'],error_estimate=ref_raw['error_estimate'],rtol=1e-8,atol=0,maximum_refinements=1024,backend='full_support_cpp')
  for tol in (1e-3,1e-4):
   value=lcbinint.triple_algebraic(*args,limb=limb,atol=0,rtol=tol)
   inp=' '.join(map(str,c['source']+[c['rho']]+[a for xy,m in zip(c['lenses'],c['masses']) for a in (*xy,m)]))
   cmd=[str(P/'point-final'),'algebraic','0',str(limb),str(tol),'1']
   native=subprocess.run(cmd,input=inp,text=True,capture_output=True,check=True,timeout=30)
   raw=json.loads(native.stdout)
   row=dict(case=name,limb=limb,rtol=tol,reference=ref,value=value,relative_difference=abs(value['mu']-ref['mu'])/ref['mu'],cpp_difference=abs(value['mu']-raw['mu']))
   report['rows'].append(row);save();print(name,limb,tol,row['relative_difference'],value['support_route'],flush=True)
   assert value['parameter_derivative_evaluations']==0,row
   assert value['value_converged'] and value['support_complete'],row
   assert row['relative_difference']<=tol,row
   assert abs(value['mu']-ref['mu'])<=value['error_estimate']+ref['error_estimate'],row
   assert row['cpp_difference']<=1e-10,row
report['status']='PASS';save()
