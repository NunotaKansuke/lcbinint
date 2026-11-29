from common import *
import importlib.util
src=Path('/rogue1_8/nunota/event/OB171630_KB230598/overleaf/KB230598_OB171630/tool/event_data.py');spec=importlib.util.spec_from_file_location('event_data',src);m=importlib.util.module_from_spec(spec);sys.modules['event_data']=m;spec.loader.exec_module(m)
root=Path(m.DEFAULT_DATA_ROOT);event=m.resolve_event('kb230598');epochs=np.load(info['epochs_path']);arrays={};meta=[]
for d in event.datasets:
 vals,path=m._raw_values(d,root/event.relative_root/d.relative_path,root);np.testing.assert_array_equal(vals[:,0],epochs[d.name]);arrays[d.name+'__flux']=vals[:,1];arrays[d.name+'__error']=vals[:,2];meta.append({'name':d.name,'path':str(path),'sha256':b.digest(path),'n':len(vals)})
np.savez_compressed(HERE/'photometry.npz',**arrays)
rows=[]
for lib in ['vbm','autodiff_vbm','microjax','microlux']:
 for d in info['datasets']:
  for pr in ['uniform','paper_ld']:
   ref=np.load(BASE/'shards/lcbinint'/(d['name']+'__'+pr+'.npz'));a=np.load(BASE/'shards'/lib/(d['name']+'__'+pr+'.npz'));delta=(a['values'][-1]-ref['values'][-1])/ref['values'][-1];i=int(np.argmax(abs(delta)));rows.append({'library':lib,'dataset':d['name'],'profile':pr,'index':i,'time':float(a['times'][i]),'ld':0. if pr=='uniform' else coeff[d['band']],'relative_difference':float(delta[i]),'library_value':float(a['values'][-1,i]),'lc_value':float(ref['values'][-1,i])})
rows.sort(key=lambda x:abs(x['relative_difference']),reverse=True);(HERE/'discrepancy_locations.json').write_text(json.dumps(rows,indent=2)+'\n');(HERE/'photometry_metadata.json').write_text(json.dumps({'loader':str(src),'loader_sha256':b.digest(src),'datasets':meta,'photometry_sha256':b.digest(HERE/'photometry.npz')},indent=2)+'\n')
for r in rows[:10]:print(r,flush=True)
