import pathlib,json,subprocess
P=pathlib.Path(__file__).resolve().parent;folder=P/'batch67';manifest=json.loads((folder/'manifest.json').read_text());references={};rows=[]
for condition in manifest['conditions']:
 key=condition['key'];name=key.split('-r')[0];c=condition['case'];limb=condition['limb'];tol=condition['rtol'];samples=json.loads((folder/f'{key}.json').read_text())['algebraic']['samples'][1:]
 for index in (0,23,47):
  source=condition['sources'][index];refkey=f'{name}-u{limb}-i{index}'
  if refkey not in references:
   inp=' '.join(map(str,source+[c['rho']]+[a for xy,m in zip(c['lenses'],c['masses']) for a in (*xy,m)]))
   command=[str(P/'point_reference64'),'raw','0',str(limb),'1e-8','1'];r=subprocess.run(command,input=inp,text=True,capture_output=True,timeout=30);reference=json.loads(r.stdout);references[refkey]=dict(input=inp,command=command,sample=reference);assert reference['converged'],references[refkey]
  reference=references[refkey]['sample'];actual=samples[index];difference=abs(actual['mu']-reference['mu']);row=dict(key=key,index=index,relative_difference=difference/reference['mu'],within_reported_error=difference<=actual['error_estimate']+reference['error_estimate']);rows.append(row)
  (P/'batch-reference67.json').write_text(json.dumps(dict(references=references,rows=rows),indent=2)+'\n');assert actual['converged'] and row['relative_difference']<=tol and row['within_reported_error'],row
print('PASS',len(rows),'fresh-source comparisons;',len(references),'strict full-support references')
