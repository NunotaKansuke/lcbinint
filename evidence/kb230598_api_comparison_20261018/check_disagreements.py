exec(compile(open(__file__.replace('check_disagreements.py','gate.py')).read().split('epochs=np.load')[0],__file__,'exec'))
summary=json.loads((HERE/'summary.json').read_text());chosen=[]
for lib in ['autodiff_vbm','microlux','microjax']:
 record=max((r for r in summary['quality'] if r['library']==lib and r['profile']=='paper_ld'),key=lambda r:r['max_relative_difference_to_lc']);name=record['dataset'];g=np.load(HERE/'geometry'/(name+'.npz'));ref=np.load(HERE/'shards/lcbinint'/(name+'__paper_ld.npz'))['values'][-1];other=np.load(HERE/'shards'/lib/(name+'__paper_ld.npz'))['values'][-1];i=int(np.argmax(abs(other-ref)/abs(ref)));d=next(d for d in info['datasets'] if d['name']==name);ld={'I':.5281,'V':.70025,'MOA-Red':.614175,'MOA-V':.70025}[d['band']]
 chosen.append({'selected_for':lib,'dataset':name,'index':i,'time':float(g['times'][i]),'x':float(g['x'][i]),'y':float(g['y'][i]),'separation':float(g['separation'][i]),'ld':ld,'saved_lc_value':float(ref[i]),'saved_other_value':float(other[i])})
rows=[]
for point in chosen:
 x=jnp.array([point['x']]);y=jnp.array([point['y']]);ss=point['separation'];ld=point['ld']
 for tol in [1e-3,1e-5,1e-7]:
  c=b.VBM();c.Tol=c.RelTol=tol;c.a1=ld;c.a2=0.;vbm=c.BinaryMag2(ss,q,point['x'],point['y'],rho)
  r=lc_mag(x,y,ss,q,rho,limb_c=ld,absolute_tolerance=tol,relative_tolerance=tol,return_info=True);b.block_tree(r)
  av=ad_ld(x,y,rho,q,jnp.array([ss]),a1=ld,tol=tol,retol=tol);b.block_tree(av)
  row={'point':point,'tol':tol,'vbm':float(vbm),'lcbinint':float(r.magnification[0]),'lc_value_converged':bool(r.value_converged[0]),'lc_support_certified':bool(r.support_certified[0]),'autodiff_vbm':float(av[0])};rows.append(row);print(row,flush=True)
(HERE/'disagreement_checks.json').write_text(json.dumps(rows,indent=2)+'\n')
