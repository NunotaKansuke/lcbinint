"""Independent exact-integral check of the global fractional endpoint term."""
import math,json
from pathlib import Path
import mpmath as mp
mp.mp.dps=55

def main():
    rows=[]
    for eta0 in (.01,.05,.15,.3,.5,.75,.99):
        eta=mp.mpf(eta0)
        for n in (16,64):
            h=mp.mpf(1)/n
            # f(x)=sqrt(x)*exp(-x), exact integral Gamma(3/2).
            q=h*sum(mp.sqrt((j+eta)*h)*mp.exp(-(j+eta)*h) for j in range(160*n))
            exact=mp.gamma(mp.mpf('1.5'));actual=exact-q
            model=-mp.zeta(-mp.mpf('.5'),eta)*h**mp.mpf('1.5')+mp.zeta(-mp.mpf('1.5'),eta)*h**mp.mpf('2.5')
            ratio=abs((actual-model)/actual)
            assert ratio<mp.mpf('.01')
            rows.append(dict(eta=eta0,nbin=n,actual_residual=float(actual),predicted=float(model),remaining_ratio=float(ratio)))
    out=Path('tests/diagnostics/results/recal2026/global-endpoint-analytic-20261013-v1');out.mkdir(exist_ok=False)
    result=dict(cases=len(rows),passed=len(rows),worst_remaining_ratio=max(r['remaining_ratio'] for r in rows),rows=rows,scope='Independent Gamma integral and direct 55-digit infinite-tail-truncated sum; validates asymptotic sign/order, not a lens remainder bound')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k!='rows'})
if __name__=='__main__':main()
