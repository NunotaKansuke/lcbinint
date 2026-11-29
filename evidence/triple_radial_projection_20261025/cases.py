import pathlib,json,subprocess,os
P=pathlib.Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});cases=json.loads((P.parent/'triple_event_search_20261025/contact-conditions.json').read_text())['cases'];rows=[]
for name,c in cases.items():
 z=[complex(*v) for v in c['lenses']];rot=(z[1]-z[0]).conjugate()/abs(z[1]-z[0]);w=(complex(*c['source'])-z[0])*rot;b=(z[2]-z[0])*rot;geometry=[w.real,w.imag,c['rho'],c['masses'][1],c['masses'][2],abs(z[1]-z[0]),b.real,b.imag]
 proc=subprocess.run([str(P/'projected_plan')],input=' '.join(map(str,geometry)),capture_output=True,text=True,timeout=30);row=dict(case=name,geometry=geometry,returncode=proc.returncode,stderr=proc.stderr,result=json.loads(proc.stdout));rows.append(row);assert proc.returncode==0,row;print(name,row['result'],flush=True);(P/'cases.json').write_text(json.dumps(rows,indent=2)+'\n')
