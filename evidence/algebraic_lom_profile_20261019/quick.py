from pathlib import Path
root=Path.cwd();e=root/'evidence/algebraic_lom_profile_20261019'
exec(compile((root/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0],'setup','exec'))
c=model(0);t=np.concatenate([epochs[d['name']] for d in info['datasets']]);v=c(t,p,with_diagnostics=True);a=np.load(e/'baseline-values.npz')['uniform__0__mu'];b=v.magnifications
print('value',timing(lambda:c(t,p)),flush=True);print('parity',np.max(abs(a-b)/a),np.sum(abs(a-b)/a>1e-8),flush=True)
