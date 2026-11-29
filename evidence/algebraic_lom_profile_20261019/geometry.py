from pathlib import Path
root=Path.cwd();e=root/'evidence/algebraic_lom_profile_20261019'
exec(compile((root/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0],'setup','exec'))
t=np.sort(np.concatenate([epochs[d['name']] for d in info['datasets']]))
g=model(0).finite_source_geometry(t,p)
np.savetxt(e/'geometry.txt',np.column_stack((g.separation,g.mass_ratio,g.source_x,g.source_y)),fmt='%.17g')
