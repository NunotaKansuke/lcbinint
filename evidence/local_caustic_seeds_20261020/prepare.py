from pathlib import Path
root=Path.cwd();e=root/'evidence/local_caustic_seeds_20261020'
exec(compile((root/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0],'setup','exec'))
groups={}
for d in info['datasets']:groups.setdefault(coeff[d['band']],[]).append(epochs[d['name']])
for ld in [0.]+sorted(groups):
 ts=np.concatenate([epochs[d['name']] for d in info['datasets']]) if ld==0 else np.concatenate(groups[ld])
 geo=model(ld,orbit='static').finite_source_geometry(ts,p);a=np.column_stack((geo.separation,np.broadcast_to(geo.mass_ratio,len(ts)),geo.source_x,geo.source_y))
 np.savetxt(e/('static-'+str(ld)+'.txt'),a,fmt='%.17g')
