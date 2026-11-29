from pathlib import Path
root=Path.cwd(); old=root/'evidence/algebraic_lom_20261019'; dest=root/'evidence/algebraic_lom_profile_20261019'
code=(old/'benchmark.py').read_text().split('rows=[];profiles=[]')[0]
exec(compile(code,'setup','exec'))
t=np.sort(np.concatenate([epochs[d['name']] for d in info['datasets']]))
np.savetxt(dest/'times.txt',t,fmt='%.17g')
fields={'t0':p['t0'],'tE':p['tE'],'umin':p['u0'],'q':p['q'],'sep':p['s'],'theta':p['alpha'],'rho':p['rho'],'piEN':p['piEN'],'piEE':p['piEE'],'g1':p['g1'],'g2':p['g2'],'g3':p['g3'],'lom_szs':p['lom_szs'],'lom_ar':p['lom_ar'],'tfix':p['t0'],'ra':info['sky']['ra_deg'],'dec':info['sky']['dec_deg']}
(dest/'params.inc').write_text('\n'.join(f'p.{k}={v:.17g};' for k,v in fields.items()))
np.save(dest/'sorted-public-values.npy',model(0)(t,p).magnifications)
