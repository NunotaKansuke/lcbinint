import pathlib,sys,json,math,random,subprocess
P=pathlib.Path(__file__).resolve().parent;B=P.parents[1]/'build-triple-native';sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(B));import lcbinint
rng=random.Random(802426);rows=[];refs=[]
for i in range(12):
 c=dict(source=[.5+rng.uniform(-.04,.04),.4+rng.uniform(-.04,.04)],rho=rng.uniform(.015,.045),lenses=[[0.,0.],[1.,0.],[-.4,.6]],masses=[.72,.2,.08]);inp=' '.join(map(str,c['source']+[c['rho']]+[v for z,m in zip(c['lenses'],c['masses']) for v in (*z,m)]))
 for u in [0.,.5,1.]:
  cmd=[str(P.parent/'triple_relative_optimization_20261024/point_reference64'),'raw','0',str(u),'1e-8','1'];p=subprocess.run(cmd,input=inp,text=True,capture_output=True,timeout=30);r=json.loads(p.stdout);assert p.returncode==0 and r['converged'];refs.append(dict(index=i,case=c,limb=u,command=cmd,input=inp,result=r))
  for tol in [.001,.0001]:
   v=lcbinint.triple_algebraic([complex(*z) for z in c['lenses']],c['masses'],complex(*c['source']),c['rho'],limb=u,atol=0,rtol=tol);err=abs(v['mu']-r['mu']);rows.append(dict(index=i,limb=u,rtol=tol,value=v,relative_error=err/r['mu']));(P/'heldout.json').write_text(json.dumps(dict(rows=rows,references=refs),indent=2)+'\n');assert v['value_converged'] and v['support_complete'] and v['parameter_derivative_evaluations']==0 and err<=tol*r['mu'] and err<=v['error_estimate']+r['error_estimate'],rows[-1]
 print(i,'PASS',flush=True)
(P/'heldout.json').write_text(json.dumps(dict(status='PASS',rows=rows,references=refs),indent=2)+'\n')
