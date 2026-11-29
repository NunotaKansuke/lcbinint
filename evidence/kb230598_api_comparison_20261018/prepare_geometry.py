exec(compile(open(__file__.replace('prepare_geometry.py','gate.py')).read().split('epochs=np.load')[0],__file__,'exec'))
# Use the native public Kepler API once to fix all orbital/parallax geometries.
epochs=np.load(HERE/'epochs.npz');c=b.VBM();c.SetObjectCoordinates(info['sky']['coordinates']);c.Tol=c.RelTol=1e-3;c.a1=0.;c.a2=0.;rows=[]
folder=HERE/'geometry';folder.mkdir(exist_ok=True)
for d in info['datasets']:
 name=d['name'];ts=epochs[name];start=time.monotonic();r=c.BinaryLightCurveKepler(v.tolist(),ts);elapsed=time.monotonic()-start
 arrays={k:np.asarray(a) for k,a in zip(['reference_uniform','x','y','separation'],r)}
 assert all(np.isfinite(a).all() for a in arrays.values());np.savez_compressed(folder/(name+'.npz'),times=ts,**arrays)
 rows.append({'name':name,'seconds':elapsed,'n':len(ts),'separation_min':float(arrays['separation'].min()),'separation_max':float(arrays['separation'].max())});print(rows[-1],flush=True)
(HERE/'geometry_manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
