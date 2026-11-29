import pathlib,json,statistics,csv,math
P=pathlib.Path(__file__).resolve().parent
rows=[];failures=[];one_annulus=[]
for f in sorted((P/'rows').glob('*.json')):
 d=json.loads(f.read_text());name=d['name'];u=d['limb'];tol=d['rtol'];engine=d['engine'];ss=d['samples'];expected=17 if (engine=='algebraic' or ((u==0 and d['route']==0) or u==.5)) else 9
 if d['returncode'] or len(ss)!=expected:failures.append(dict(file=f.name,kind='execution',returncode=d['returncode'],samples=len(ss)));continue
 for mode,part in [('repeat',ss[1:9]),('fresh',ss[9:])]:
  if not part:continue
  nbad=0;maxerror=0;nonfinite=0;above_reported=0;missing_ref=0;ratios=[]
  for j,s in enumerate(part):
   idx=0 if mode=='repeat' else j+1;refpath=P/'references'/f'{name}-u{u}-i{idx}.json';ref=json.loads(refpath.read_text()).get('result')
   if ref is None or not ref['converged']:missing_ref+=1;continue
   if s['mu'] is None or not math.isfinite(s['mu']) or s['mu']<=0:nonfinite+=1;nbad+=1;failures.append(dict(file=f.name,mode=mode,index=j,kind='nonfinite_or_nonpositive'));continue
   error=abs(s['mu']-ref['mu']);relative=error/abs(ref['mu']);maxerror=max(maxerror,relative)
   if relative>tol:nbad+=1;failures.append(dict(file=f.name,mode=mode,index=j,kind='accuracy',relative_error=relative,requested_rtol=tol))
   if error>(s['error'] or 0)+ref['error_estimate']:above_reported+=1
   ratios.append(relative/tol)
   if engine=='algebraic' and s['converged']!=1:nbad+=1;failures.append(dict(file=f.name,mode=mode,index=j,kind='not_converged'))
  r=dict(case=name,engine=engine,limb=u,rtol=tol,route=d['route'],mode=mode,count=len(part),median_ms=statistics.median(x['seconds'] for x in part)*1000,p10_ms=sorted(x['seconds'] for x in part)[0]*1000,p90_ms=sorted(x['seconds'] for x in part)[-1]*1000,max_relative_error=maxerror,failed=nbad,nonfinite=nonfinite,missing_reference=missing_ref,above_reported_error=above_reported,median_samples=statistics.median(x['samples'] for x in part),annuli=sorted(set(x['annuli'] for x in part)))
  rows.append(r)
  if engine!='algebraic' and u==.5 and r['annuli']==[1]:one_annulus.append(r)
with (P/'summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
summary=dict(rows=rows,failures=failures,one_annulus=one_annulus,total_calls=sum(x['count'] for x in rows),checked_conditions=len(rows),reference_count=len(list((P/'references').glob('*.json'))))
(P/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('calls',summary['total_calls'],'references',summary['reference_count'],'failures',len(failures))
for e in ['before','algebraic','Singlepoly','Multipoly','Nopoly','default']:
 rr=[x for x in rows if x['engine']==e];print(e,'calls',sum(x['count'] for x in rr),'failed',sum(x['failed'] for x in rr),'maxrel',max(x['max_relative_error'] for x in rr),'above_reported',sum(x['above_reported_error'] for x in rr))
for case in ['regular','contact','large','planet','far','symmetric']:
 for u in [0.,.5]:
  print(case,u,[(r['engine'],r['mode'],round(r['median_ms'],3),r['failed'],r['annuli']) for r in rows if r['case']==case and r['limb']==u and r['rtol']==.0001 and r['route']==int(u!=0)])
