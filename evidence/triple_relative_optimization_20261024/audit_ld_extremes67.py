import sys,pathlib,json,subprocess
P=pathlib.Path(__file__).resolve().parent;build=P.parents[1]/'build-triple-native'
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(build));import lcbinint
cases=json.loads((P/'final67-matrix/manifest.json').read_text())['inputs'];rows=[]
for name in ('regular','planet','far'):
 c=cases[name];args=([complex(*z) for z in c['lenses']],c['masses'],complex(*c['source']),c['rho']);inp=' '.join(map(str,c['source']+[c['rho']]+[a for xy,m in zip(c['lenses'],c['masses']) for a in (*xy,m)]))
 for limb in (.2,1.):
  r=subprocess.run([str(P/'point_reference64'),'raw','0',str(limb),'1e-8','1'],input=inp,text=True,capture_output=True,timeout=30);ref=json.loads(r.stdout);assert ref['converged'],ref
  for tol in (.001,.0001):
   value=lcbinint.triple_algebraic(*args,limb=limb,atol=0,rtol=tol);error=abs(value['mu']-ref['mu']);row=dict(case=name,limb=limb,rtol=tol,reference=ref,value=value,relative_difference=error/ref['mu']);rows.append(row);(P/'ld-extremes67.json').write_text(json.dumps(rows,indent=2)+'\n');print(name,limb,tol,row['relative_difference'],flush=True)
   assert value['value_converged'] and value['support_complete'] and value['parameter_derivative_evaluations']==0,row
   assert error<=tol*ref['mu'] and error<=value['error_estimate']+ref['error_estimate'],row
