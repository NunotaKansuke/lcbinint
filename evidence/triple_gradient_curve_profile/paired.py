import pathlib,sys,json,os,time,statistics,subprocess,math
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent
os.sched_setaffinity(0,{0})
if len(sys.argv)>1:
 sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)]
 sys.path.insert(0,str(P/'before-native' if sys.argv[1]=='before' else R/'build-triple-native'))
 import lcbinint as n
 assert pathlib.Path(n.__file__).resolve().is_relative_to(P/'before-native' if sys.argv[1]=='before' else R/'build-triple-native')
 assert pathlib.Path(n._native.__file__).resolve().is_relative_to(P/'before-native' if sys.argv[1]=='before' else R/'build-triple-native')
 import numpy as np
 print('READY',flush=True)
 for line in sys.stdin:
  c=json.loads(line);case=c['case'];m=case['masses'];ls=[complex(*z) for z in case['lenses']];x,y=case['source'];tol=c['rtol'];limb=c['limb'];gradient=c['gradient']
  q=m[1]/m[0];offset=q/(1+q);size=4 if gradient else 8
  sources=[complex(x+case['rho']*.002*(j-(size-1)/2),y) for j in range(size)]
  times=np.array([offset-z.real for z in sources]);params=dict(t0=0.,u0=-y,tE=1.,alpha=0.,s=1.,q=q,q2=m[2]/m[0],sep2=abs(ls[2]),ang=math.atan2(.6,-.4),rho=case['rho'])
  curve=n.LightCurve(lens='triple',param_type='vbm',options=n.Options(finite_source_backend='algebraic_boundary',finite_source_tol=0.,finite_source_reltol=tol),ld_c=limb)
  # Warm both routes outside timed boundaries; each call still proves its source.
  for kind in ['direct','curve']:
   if kind=='direct':
    for z in sources:n.triple_algebraic(ls,m,z,case['rho'],limb=limb,with_gradient=gradient,atol=0.,rtol=tol)
   else:curve.info(times,params,with_gradient=gradient)
  print('WARM',flush=True)
  for cycle in range(c['cycles']):
   assert sys.stdin.readline().strip()=='GO'
   results={}
   for kind in (['direct','curve'] if cycle%2==0 else ['curve','direct']):
    start=time.perf_counter()
    if kind=='direct':
     v=[n.triple_algebraic(ls,m,z,case['rho'],limb=limb,with_gradient=gradient,atol=0.,rtol=tol) for z in sources];mu=[r['mu'] for r in v];passed=all(r['value_converged'] and (not gradient or r['gradient_reliable']) for r in v)
    else:
     v=curve.info(times,params,with_gradient=gradient);mu=v.magnifications.tolist();passed=bool(np.all(v.status==0) and (not gradient or np.all(v.gradient_valid)))
    results[kind]=dict(seconds=time.perf_counter()-start,mu=mu,passed=passed)
   print(json.dumps(results),flush=True)
 sys.exit()
workers={k:subprocess.Popen([sys.executable,str(__file__),k],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1) for k in ['before','after']}
for w in workers.values():assert w.stdout.readline().strip()=='READY'
values_only=os.environ.get('PAIRED_VALUES')=='1'
output='paired-values.json' if values_only else 'paired.json'
report={'rows':[],'pairs':[],'protocol':'CPU0, READY after import, WARM after each condition, only one worker executing a timed request; balanced engine and API order. Batch counts are recorded by the samples; 4 epochs with gradients, 8 without.'}
for name in ['regular','contact','large','far']:
 for tol in [.001,.0001]:
  for limb in [0.,.5]:
   c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r{tol}-u{limb}-route{int(limb!=0)}.json'))
   for gradient in ([False] if values_only else [False,True]):
    cycles=32 if values_only else 6
    c.update(gradient=gradient,cycles=cycles)
    for w in workers.values():
     w.stdin.write(json.dumps(c)+'\n');w.stdin.flush();assert w.stdout.readline().strip()=='WARM'
    pairs=[]
    for cycle in range(cycles):
     row=dict(case=name,rtol=tol,limb=limb,gradient=gradient,cycle=cycle)
     for k in (['before','after'] if cycle%2==0 else ['after','before']):
      w=workers[k];w.stdin.write('GO\n');w.stdin.flush();line=w.stdout.readline();assert line,w.stderr.read();v=json.loads(line);assert all(r['passed'] for r in v.values()),(row,k,v);row[k]=v
     for kind in ['direct','curve']:
      assert all(abs(a-b)<=2*tol*abs(b) for a,b in zip(row['before'][kind]['mu'],row['after'][kind]['mu'])),row
     pairs.append(row);report['pairs'].append(row)
    row=dict(case=name,rtol=tol,limb=limb,gradient=gradient,n=4 if gradient else 8)
    for kind in ['direct','curve']:
     row[kind+'_speedup']=statistics.median(r['before'][kind]['seconds']/r['after'][kind]['seconds'] for r in pairs)
     for k in ['before','after']:row[k+'_'+kind+'_ms']=1000*statistics.median(r[k][kind]['seconds'] for r in pairs)
    report['rows'].append(row);P.joinpath(output).write_text(json.dumps(report,indent=2));print(row,flush=True)
for w in workers.values():w.stdin.close();assert w.wait()==0,w.stderr.read()
report['status']='PASS';P.joinpath(output).write_text(json.dumps(report,indent=2))
