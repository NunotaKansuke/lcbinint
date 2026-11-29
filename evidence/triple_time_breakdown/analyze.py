import pathlib,json,subprocess,re,collections,csv
P=pathlib.Path(__file__).resolve().parent
D=json.load(open(P/'results.json'))
def classify(s):
 if 'PreparedRegularSupport::plan' in s: stage='support'
 elif 'triple::integrate<false>' in s: stage='flux'
 elif any(x in s for x in ['resultant_detail::','projected_event_detail::','projected_radial_event_plan(', 'regular_support_detail::', 'triple::radial_event_plan(']):stage='support'
 else:return 'outside','outside'
 if stage=='support':
  if 'resultant_detail::support_raw(' in s:return stage,'resultant coefficients'
  if 'projected_event_detail::' in s:return stage,'resultant root isolation/proof'
  if 'regular_support_detail::event_plan(' in s:
   if 'regular_support_detail::branch_at(' in s or 'regular_support_detail::solve_image(' in s:return stage,'boundary image continuation'
   if 'regular_support_detail::arc_motion(' in s:return stage,'boundary arc enclosure'
   if 'regular_support_detail::event_from_arc(' in s:return stage,'boundary event proof'
   if 'regular_support_detail::image_ball(' in s:return stage,'image containment proof'
   return stage,'boundary controller/other'
  if 'regular_support_detail::image_ball(' in s or 'regular_support_detail::dominant_image_ball(' in s:return stage,'image containment proof'
  if 'regular_support_detail::Tree::' in s:return stage,'caustic tree/count'
  if 'regular_support_detail::solve_image(' in s or 'triple_images(' in s:return stage,'seed solve/continuation'
  if 'projected_radial_event_plan(' in s or 'triple::radial_event_plan(' in s:return stage,'resultant isolation/complement'
  return stage,'support other'
 if 'point_polynomial_detail::' in s or 'AngularCoefficientCache::' in s:return stage,'angular coefficient cache/filter'
 if 'local_precision::' in s or '::prepare_precise_arc(' in s or '::precise_sample(' in s:return stage,'angular high precision fallback'
 if 'RadiusWorkspace<false>::repair(' in s:return stage,'angular quadrature repair'
 if 'triple::continued_topology(' in s or 'triple::angular_topology(' in s:return stage,'angular roots and certification'
 if any(x in s for x in ['RadiusWorkspace<false>::evaluate','RadiusWorkspace<false>::fixed_value','RadiusWorkspace<false>::refine','RadiusWorkspace<false>::ensure','RadiusWorkspace<false>::sample']):return stage,'angular quadrature/refinement'
 if 'RadiusWorkspace<false>::initialize' in s:return stage,'radius initialization other'
 if 'radial_event_plan(' in s:return stage,'integration event fallback'
 return stage,'radial quadrature/controller/other'
for r in D['rows']:
 name=f"{r['case']}-u{r['limb']}-r{r['rtol']}"; proc=subprocess.Popen(['perf','script','-i',str(P/(name+'.data')),'-F','comm,period,ip,sym,dso'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 counts=collections.Counter();weights=collections.Counter();stages=collections.Counter(); total=0;app=0; stack=[];period=0;comm=''; leaf=collections.Counter();inclusive=collections.Counter()
 def consume():
  global total,app
  if not stack:return
  s='\n'.join(stack);stage,cat=classify(s)
  if comm!='profile':return
  total+=period
  if stage=='outside':return
  app+=period;counts[cat]+=1;weights[cat]+=period;stages[stage]+=period
  funcs=[]
  for f in stack:
   m=re.search(r'(lcbinint::algebraic_boundary::triple::[^ (]+)',f)
   if m:funcs.append(m.group(1).removeprefix('lcbinint::algebraic_boundary::triple::'))
  if funcs:leaf[funcs[0]]+=period
  for f in set(funcs):inclusive[f]+=period
 for line in proc.stdout:
  if line.strip() and not line[0].isspace():
   consume();stack=[];parts=line.split();comm=parts[0];period=int(parts[1])
  elif line.strip():stack.append(line.strip())
 consume();err=proc.stderr.read();assert proc.wait()==0,err
 weights['unassigned/startup']=total-app;stages['unassigned/startup']=total-app;app_denominator=total
 r['profile']=dict(samples=sum(counts.values()),period=app,outside_period=total-app,stage_percent={k:100*v/app_denominator for k,v in stages.items()},categories_percent={k:100*v/app_denominator for k,v in weights.items()},category_samples=dict(counts),leaf_percent={k:100*v/app_denominator for k,v in leaf.most_common(12)},inclusive_percent={k:100*v/app_denominator for k,v in inclusive.most_common(25)})
 print(name,r['profile']['samples'],r['profile']['stage_percent'],sorted(r['profile']['categories_percent'].items(),key=lambda kv:-kv[1])[:3],flush=True)
(P/'breakdown.json').write_text(json.dumps(D,indent=2)+'\n')
with (P/'breakdown.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['case','limb','rtol','total_ms','support_ms','fallback_ms','flux_ms','profile_samples','category','profile_percent'])
 for r in D['rows']:
  for k,v in r['profile']['categories_percent'].items():w.writerow([r['case'],r['limb'],r['rtol'],r['milliseconds'],*r['stage_ms'],r['profile']['samples'],k,v])
