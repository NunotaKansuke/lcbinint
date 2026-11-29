import pathlib,sys,json,random,subprocess,hashlib
P=pathlib.Path(__file__).resolve().parent
B=P.parents[1]/'build-triple-native'
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)]
sys.path.insert(0,str(B))
import lcbinint
assert pathlib.Path(lcbinint._native.__file__).resolve().is_relative_to(B)
rng=random.Random(812603)
original=[list(map(float,line.split())) for line in (P.parent/'triple_contact_optimization_20261024/grazing-inputs.txt').read_text().splitlines()]
report=dict(status='RUNNING',seed=812603,rows=[],references=[],inputs=[],extension=lcbinint._native.__file__)
def save():(P/'contact-heldout.json').write_text(json.dumps(report,indent=2)+'\n')
for pair in range(6):
 a,b=original[2*pair:2*pair+2];cx=(a[0]+b[0])/2;cy=(a[1]+b[1])/2;dx=(b[0]-a[0])/2;dy=(b[1]-a[1])/2
 for sign in [-1,1]:
  offset=sign*rng.uniform(1.4,2.6);tangent=rng.uniform(-.4,.4)
  x=cx+offset*dx-tangent*dy;y=cy+offset*dy+tangent*dx;rho=.03
  name=f'contact-{pair}-{sign}';case=dict(name=name,source=[x,y],rho=rho,lenses=[[0.,0.],[1.,0.],[-.4,.6]],masses=[.72,.2,.08]);report['inputs'].append(case)
  inp=' '.join(map(str,[x,y,rho,0.,0.,.72,1.,0.,.2,-.4,.6,.08]))
  for u in [0.,.5]:
   command=[str(P.parent/'triple_relative_optimization_20261024/point_reference64'),'raw','0',str(u),'1e-8','1']
   proc=subprocess.run(command,input=inp,text=True,capture_output=True,timeout=30)
   ref=json.loads(proc.stdout);report['references'].append(dict(name=name,limb=u,command=command,input=inp,result=ref,returncode=proc.returncode));save();assert proc.returncode==0 and ref['converged'],report['references'][-1]
   for tol in [.001,.0001]:
    v=lcbinint.triple_algebraic([0j,1+0j,-.4+.6j],[.72,.2,.08],complex(x,y),rho,limb=u,atol=0,rtol=tol)
    error=abs(v['mu']-ref['mu']);row=dict(name=name,limb=u,rtol=tol,value=v,relative_error=error/abs(ref['mu']));report['rows'].append(row);save()
    assert v['value_converged'] and v['support_complete'] and v['parameter_derivative_evaluations']==0 and error<=tol*abs(ref['mu']) and error<=v['error_estimate']+ref['error_estimate'],row
  print(name,'PASS',flush=True)
report['status']='PASS';save()
