"""Analytic, invalid-input, pole and reflection checks for cap bounds."""
import hashlib,json
from pathlib import Path
import mpmath as mp
from .probe_build import activate


def main():
    n=activate()._lcbinint;mp.mp.dps=60;checks=[]
    radius=(mp.sqrt(mp.mpf(.2)**2+4)+mp.mpf(.2))/2;x=mp.mpf(.1)
    area=x*mp.sqrt(radius*radius-x*x)+radius*radius*mp.asin(x/radius)-2*x
    for budget in (1,8,32,128):
        p=dict(n._binary_boundary_cap(0,1,0,0,.2,-.1,.1,1,1.2,budget))
        assert mp.mpf(p['area_lower'])<=area<=mp.mpf(p['area_upper'])
        checks.append(dict(case='single_lens_annulus_cap',budget=budget,proof=p,reference=float(area)))
    for args in [(1,1,0,0,.2,0,0,1,2,8),(1,0,0,0,.2,0,1,1,2,8),(1,1,0,0,-.2,0,1,1,2,8),(float('nan'),1,0,0,.2,0,1,1,2,8)]:
        p=dict(n._binary_boundary_cap(*args));assert not p['bounded'];checks.append(dict(case='invalid_input',proof=p))
    p=dict(n._binary_boundary_cap(0,1,0,0,.2,3,4,3,4,8))
    assert p['bounded'] and p['area_upper']==0;checks.append(dict(case='empty_rectangle',proof=p))
    # The entire rectangle is outside the single-lens annulus. Pole-containing
    # columns may retain a conservative uncertainty; they must contain zero.
    p=dict(n._binary_boundary_cap(0,1,0,0,.2,-.1,.1,-.1,.1,8))
    assert p['bounded'] and p['area_lower']==0 and p['area_upper']>0;checks.append(dict(case='pole_conservative',proof=p))
    p=dict(n._binary_boundary_cap(0,1,0,0,.2,-.01,.01,.99,1.01,8))
    full=2*mp.mpf(.01)*(mp.mpf(1.01)-mp.mpf(.99))
    assert p['bounded'] and mp.mpf(p['area_lower'])<=full<=mp.mpf(p['area_upper']);checks.append(dict(case='fully_inside',proof=p))
    inputs=json.loads(Path('tests/diagnostics/results/recal2026/boundary-strip-20261012-v6/summary.json').read_text())
    for row in inputs['rows']:
        if row['outer_weight']==1:continue
        b=row['bounds'];a=dict(n._binary_boundary_cap(row['s'],row['q'],.1,.04,.12,b[0],b[3],b[4],b[5],32));c=dict(n._binary_boundary_cap(row['s'],row['q'],.1,-.04,.12,b[0],b[3],-b[5],-b[4],32))
        assert a['area_lower']==c['area_lower'] and a['area_upper']==c['area_upper']
        checks.append(dict(case='vertical_reflection',s=row['s'],nbin=row['nbin']))
    out=Path('tests/diagnostics/results/recal2026/boundary-cap-20261013-v3/edge-checks.json')
    out.write_text(json.dumps(dict(checks=checks,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    print(len(checks),'edge checks passed')

if __name__=='__main__':main()
