"""Pair the actual Bennett endpoint samples, reusing saved cap bounds/reference."""
import hashlib,json,os,time
from pathlib import Path
import mpmath as mp
from .probe_build import activate


def main():
    os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1'
    os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
    os.environ.pop('LCBININT_REPRESENTATIVE_PROBES',None)
    n=activate()._lcbinint;mp.mp.dps=60
    input_path=Path('tests/diagnostics/results/recal2026/boundary-cap-20261013-v3/summary.json')
    source=json.loads(input_path.read_text());out=Path('tests/diagnostics/results/recal2026/boundary-pair-20261013-v2');out.mkdir(exist_ok=False)
    cases=[];traces=[];violations=0
    geometries=sorted(set((r['s'],r['q'],r['nbin']) for r in source['rows']))
    for s,q,nbin in geometries:
        t=n.binary_cartesian_trace(.1,.04,s=s,q=q,rho=.12,source_bins=nbin);assert t['complete']
        events=t['boundary_diagnostics'];lookup={(e['iy'],e['lo'],e['hi']):e for e in events}
        grouped={};h=.12/nbin
        for r in source['rows']:
            if (r['s'],r['q'],r['nbin'])!=(s,q,nbin):continue
            b=r['bounds'];key=(round((b[2]+b[3])/2/h),round(b[0]/h)+1,round(b[1]/h)-1)
            e=lookup[key];assert e['outer_pair']>=0
            assert e['outer_corrected_area']==r['row_corrected_area']
            grouped.setdefault(e['outer_pair'],[]).append((e,r))
        for pair,records in sorted(grouped.items()):
            assert len(records)==2
            first,second=sorted(records,key=lambda v:v[0]['iy'])
            assert abs(first[0]['iy']-second[0]['iy'])==1
            reference=mp.mpf(first[1]['reference_area'])+mp.mpf(second[1]['reference_area'])
            # Stored references are binary64 summaries of 60-digit integrals.
            uncertainty=sum(mp.mpf(max(v[1]['reference_changes']))+abs(mp.mpf(v[1]['reference_area']))*mp.mpf('3e-16') for v in records)
            residual=mp.mpf(first[1]['row_corrected_area'])+mp.mpf(second[1]['row_corrected_area'])-reference
            variants=[]
            for j,budget in enumerate((8,32,128)):
                a,b=first[1]['variants'][j]['proof'],second[1]['variants'][j]['proof']
                start=time.perf_counter();p=dict(n._boundary_pair_error(first[1]['row_corrected_area'],second[1]['row_corrected_area'],a['area_lower'],a['area_upper'],b['area_lower'],b['area_upper']));elapsed=time.perf_counter()-start
                valid=p['bounded'] and mp.mpf(p['signed_lower'])<=residual-uncertainty and residual+uncertainty<=mp.mpf(p['signed_upper'])
                violations+=not valid
                assert p['absolute_upper']<=p['separate_absolute_upper']*(1+1e-14)
                variants.append(dict(budget=budget,proof=p,seconds=elapsed,reference_check=bool(valid),ratio=p['absolute_upper']/p['separate_absolute_upper']))
            cases.append(dict(s=s,q=q,nbin=nbin,pair=pair,rows=[first[0],second[0]],variants=variants,reference_signed_error=float(residual),reference_uncertainty=float(uncertainty)))
        traces.append(dict(s=s,q=q,nbin=nbin,applied_pairs=len(set(e['outer_pair'] for e in events if e['outer_pair']>=0)),audited_pairs=len(grouped)))
    # Algebraic limits test exact cancellation, reinforcing sign preservation.
    checks=[]
    for args in [(2.,0.,1.,1.,1.,1.),(2.,2.,1.,1.,1.,1.),(1.,1.,.9,1.1,.9,1.1)]:
        p=dict(n._boundary_pair_error(*args));exact=mp.mpf(args[0])+mp.mpf(args[1])-mp.mpf(args[2])-mp.mpf(args[4]);assert p['bounded']
        checks.append(dict(inputs=args,proof=p))
    assert n._boundary_pair_error(2.,0.,1.,1.,1.,1.)['absolute_upper']<1e-14
    assert not n._boundary_pair_error(1.,1.,2.,1.,0.,1.)['bounded']
    # Constant-width full endpoint: true first slice includes eta*h of
    # exterior cap and h/2 above the first sample; second slice has height h.
    import numpy as np
    import random
    rng=random.Random(20261013)
    for eta in [0.,.15,.5,1.]+[rng.random() for _ in range(40)]:
        width=mp.mpf(.3);h=mp.mpf(.0075);e=mp.mpf(eta)
        exact_first=(e+mp.mpf('.5'))*width*h;exact_second=width*h
        a=float((.375+eta+.5*eta*eta)*float(width*h))
        b=float((1.125-.5*eta*eta)*float(width*h))
        alo=float(np.nextafter(float(exact_first),-np.inf));ahi=float(np.nextafter(float(exact_first),np.inf))
        blo=float(np.nextafter(float(exact_second),-np.inf));bhi=float(np.nextafter(float(exact_second),np.inf))
        p=dict(n._boundary_pair_error(a,b,alo,ahi,blo,bhi))
        exact=mp.mpf(a)+mp.mpf(b)-exact_first-exact_second
        assert mp.mpf(p['signed_lower'])<=exact<=mp.mpf(p['signed_upper'])
        checks.append(dict(case='constant_width_full_endpoint',eta=eta,proof=p))
    for _ in range(300):
        values=[rng.uniform(-2,2) for _ in range(6)];a,b=values[:2];alo,ahi=sorted(values[2:4]);blo,bhi=sorted(values[4:])
        p=dict(n._boundary_pair_error(a,b,alo,ahi,blo,bhi))
        lo=mp.mpf(a)+mp.mpf(b)-mp.mpf(ahi)-mp.mpf(bhi)
        hi=mp.mpf(a)+mp.mpf(b)-mp.mpf(alo)-mp.mpf(blo)
        assert mp.mpf(p['signed_lower'])<=lo and hi<=mp.mpf(p['signed_upper'])
    stats=[]
    for j,budget in enumerate((8,32,128)):
        ratios=[r['variants'][j]['ratio'] for r in cases]
        stats.append(dict(budget=budget,mean_ratio=sum(ratios)/len(ratios),minimum_ratio=min(ratios),maximum_ratio=max(ratios),seconds=sum(r['variants'][j]['seconds'] for r in cases)))
    result=dict(cases=len(cases),violations=violations,rows=cases,traces=traces,stats=stats,checks=checks,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),scope='sum of two supplied rectangle integrals; outer cap and complete physical endpoint panel not certified')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k in ('cases','violations','stats','traces')})
    if violations:raise RuntimeError('pair residual violation')

if __name__=='__main__':main()
