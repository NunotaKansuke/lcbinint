import json,pathlib,statistics
P=pathlib.Path(__file__).resolve().parent
old=json.loads((P.parent/'triple_radial_projection_20261025/audit.json').read_text());new=json.loads((P/'audit.json').read_text());assert len(old)==len(new)==324
rows=[]
for a,b in zip(old,new):
 assert (a['case'],a['limb'],a['rtol'],a['index'])==(b['case'],b['limb'],b['rtol'],b['index'])
 rows.append(dict(case=b['case'],limb=b['limb'],rtol=b['rtol'],index=b['index'],before_nodes=a['value']['nodes'],after_nodes=b['value']['nodes'],before_quad=a['value']['quad'],after_quad=b['value']['quad'],before_radii=a['value']['continued_radii']+a['value']['global_radii'],after_radii=b['value']['continued_radii']+b['value']['global_radii']))
summary=[]
for name in sorted(set(r['case'] for r in rows)):
 for u in [0.,.5]:
  for tol in [.001,.0001]:
   v=[r for r in rows if (r['case'],r['limb'],r['rtol'])==(name,u,tol)];summary.append(dict(case=name,limb=u,rtol=tol,before_nodes=sum(x['before_nodes'] for x in v),after_nodes=sum(x['after_nodes'] for x in v),before_quad=sum(x['before_quad'] for x in v),after_quad=sum(x['after_quad'] for x in v),before_radii=sum(x['before_radii'] for x in v),after_radii=sum(x['after_radii'] for x in v)))
(P/'work-counts.json').write_text(json.dumps(dict(rows=rows,summary=summary),indent=2)+'\n')
print(json.dumps([r for r in summary if r['case'] in ['regular','contact']],indent=2))
