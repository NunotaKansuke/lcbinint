import pathlib,sys,json,subprocess,math
P=pathlib.Path(__file__).resolve().parent;B=P.parents[1]/'build-triple-native';sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(B));import lcbinint
cases=json.loads((P/'manifest.json').read_text())['inputs'];rows=[];refs=[]
for name in ['regular','contact','large','planet']:
 c=cases[name];inp=' '.join(map(str,c['source']+[c['rho']]+[a for xy,m in zip(c['lenses'],c['masses']) for a in (*xy,m)]))
 for limb in [.2,1.]:
  cmd=[str(P.parent/'triple_relative_optimization_20261024/point_reference64'),'raw','0',str(limb),'1e-8','1'];p=subprocess.run(cmd,input=inp,text=True,capture_output=True,timeout=30);r=json.loads(p.stdout);refs.append(dict(case=name,limb=limb,command=cmd,input=inp,result=r));assert p.returncode==0 and r['converged']
  for tol in [.001,.0001]:
   a=lcbinint.triple_algebraic([complex(*z) for z in c['lenses']],c['masses'],complex(*c['source']),c['rho'],limb=limb,atol=0,rtol=tol);err=abs(a['mu']-r['mu']);row=dict(case=name,limb=limb,rtol=tol,value=a,relative_error=err/r['mu']);rows.append(row);(P/'ld-extremes73.json').write_text(json.dumps(dict(references=refs,rows=rows),indent=2)+'\n');assert a['value_converged'] and a['support_complete'] and a['parameter_derivative_evaluations']==0 and err<=tol*r['mu'] and err<=a['error_estimate']+r['error_estimate'],row;print(name,limb,tol,row['relative_error'],flush=True)
(P/'ld-extremes73.json').write_text(json.dumps(dict(status='PASS',references=refs,rows=rows),indent=2)+'\n')
