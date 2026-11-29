from pathlib import Path
R=Path.cwd();E=R/'evidence/epoch_reuse_20261020'
s=(E/'tight_prepared_curve_probe.py').read_text().rsplit('\nrows=[]',1)[0];exec(compile(s,'prepared_definitions','exec'))
rows=[]
for profile in ['uniform','paper_ld']:
 groups={}
 for idx,d in enumerate(info['datasets']):
  ld=0. if profile=='uniform' else coeff[d['band']];groups.setdefault(ld,[]).append((epochs[d['name']],photo[d['name']+'__flux'],photo[d['name']+'__error'],np.full(len(epochs[d['name']]),idx,np.int32)))
 dense=[];approx=[];stats=[];data=[]
 for ld,items in sorted(groups.items()):
  d=tuple(np.concatenate([a[k] for a in items]) for k in range(4));c=model(ld,tol=1e-9);adaptive=AdaptiveCurve(c,d[0]);adaptive.evaluate(p);prepared=PreparedCurve(adaptive)
  start=time.perf_counter();out=c(d[0],p,with_gradient=True);dense_seconds=time.perf_counter()-start;assert np.all(out.gradient_valid);full=np.column_stack((out.magnifications,out.gradients));dense.append(full);print('DENSE',profile,ld,len(full),dense_seconds,flush=True)
  result,check=prepared.evaluate(p);approx.append(result);stats.append(check);data.append(d)
 y=np.concatenate([d[1] for d in data]);err=np.concatenate([d[2] for d in data]);ids=np.concatenate([d[3] for d in data]);a=np.concatenate(dense);b=np.concatenate(approx);loss,g=objective(a[:,0],a[:,1:],y,err,ids);loss2,g2=objective(b[:,0],b[:,1:],y,err,ids)
 ref=json.loads((E/'baseline-likelihood.json').read_text())['kepler__'+profile]
 row={'profile':profile,'node_and_dense_tolerance':1e-9,'loss_dense_tight':float(loss),'loss_compressed_tight':float(loss2),'compression_loss_delta':float(loss2-loss),'compression_gradient_scaled_difference':float(np.max(abs(g-g2)/np.maximum(abs(g),1))),'default_vs_dense_tight_loss_delta':float(ref['value']-loss),'default_vs_dense_tight_gradient_scaled_difference':float(np.max(abs(np.asarray(ref['gradient'])-g)/np.maximum(abs(g),1))),'max_value_scaled_difference':float(np.max(abs(a[:,0]-b[:,0])/np.maximum(abs(a[:,0]),1))),'max_jacobian_scaled_difference':float(np.max(abs(a[:,1:]-b[:,1:])/np.maximum(abs(a[:,1:]),1))),'sample_checks':stats,'dense_tight_gradient':g.tolist(),'compressed_tight_gradient':g2.tolist(),'nominal_control_passed':bool(abs(loss2-loss)<.1 and np.max(abs(g-g2)/np.maximum(abs(g),1))<2e-3)};rows.append(row);print(row,flush=True)
 (E/'tight-reference-control-progress.json').write_text(json.dumps(rows,indent=2)+'\n')
(E/'tight-reference-control.json').write_text(json.dumps({'production_adoption':False,'independent_engine':False,'scope':'nominal full-curve values and 14 physical gradients at core tolerance1e-9 to distinguish interpolation error from changing the node solver tolerance; compilation included in dense timings, no dense speed claim','rows':rows},indent=2)+'\n')
