"""Two-row Bennett endpoint panels with the exterior half-row cap included."""
import hashlib,json,time
from pathlib import Path
import mpmath as mp
import numpy as np
from .probe_build import activate
from .boundary_area_reference import rectangle_area_reference


def main():
    n=activate()._lcbinint;mp.mp.dps=60
    source_path=Path('tests/diagnostics/results/recal2026/boundary-pair-20261013-v2/summary.json')
    source=json.loads(source_path.read_text())
    out=Path('tests/diagnostics/results/recal2026/boundary-endpoint-panel-20261013-v3');out.mkdir(exist_ok=False)
    cases=[];violations=0
    for k,r in enumerate(source['rows']):
        es=r['rows'];h=es[0]['cell_spacing'];assert es[1]['cell_spacing']==h
        # Include the additional exterior half-row. This is a supplied local
        # footprint, NOT a proof that the physical endpoint is enclosed.
        xlo=(min(e['lo'] for e in es)-1)*h;xhi=(max(e['hi'] for e in es)+1)*h
        ylo=(min(e['iy'] for e in es)-1)*h;yhi=(max(e['iy'] for e in es)+.5)*h
        refs,uncertainty=rectangle_area_reference(r['s'],r['q'],xlo,xhi,ylo,yhi)
        q=mp.mpf(es[0]['outer_corrected_area'])+mp.mpf(es[1]['outer_corrected_area'])
        variants=[]
        for j,budget in enumerate((32,128)):
            start=time.perf_counter();p=dict(n._binary_boundary_cap(r['s'],r['q'],.1,.04,.12,xlo,xhi,ylo,yhi,budget,True));elapsed=time.perf_counter()-start
            valid=p['bounded'] and mp.mpf(p['area_lower'])<=refs[2]-uncertainty and refs[2]+uncertainty<=mp.mpf(p['area_upper'])
            violations+=not valid
            # Preserve both rounded recorded contributions exactly via the
            # pair helper. Assign the panel's full area to its first input.
            err=dict(n._boundary_pair_error(es[0]['outer_corrected_area'],es[1]['outer_corrected_area'],p['area_lower'],p['area_upper'],0.,0.))
            error_valid=abs(q-refs[2])+uncertainty<=mp.mpf(err['absolute_upper']);violations+=not error_valid
            separate=r['variants'][j+1]['proof']['separate_absolute_upper']
            variants.append(dict(budget=budget,proof=p,error_upper=err['absolute_upper'],seconds=elapsed,reference_check=bool(valid),error_check=bool(error_valid),ratio_to_original_separate_rows=err['absolute_upper']/separate))
        mq=mp.mpf(r['q']);qr=min(mq,1/mq);m1=1/(1+qr);m2=qr*m1
        a=mp.mpf(r['s']) if mq>=1 else -mp.mpf(r['s'])
        def g(x,y):
            z=mp.mpc(x,y);f=z-m1/(mp.conj(z)-a)-m2/mp.conj(z)-a*m1-mp.mpc(mp.mpf(.1),mp.mpf(.04))
            return abs(f)**2-mp.mpf(.12)**2
        witnesses=[]
        for tag,points in [('lower',[(x,ylo) for x in np.linspace(xlo,xhi,129)]),('left',[(xlo,y) for y in np.linspace(ylo,yhi,65)]),('right',[(xhi,y) for y in np.linspace(ylo,yhi,65)])]:
            point=min(points,key=lambda v:g(*v));value=g(*point)
            if value<0:witnesses.append(dict(face=tag,x=float(point[0]),y=float(point[1]),g=float(value),precision_digits=60))
        cases.append(dict(s=r['s'],q=r['q'],nbin=r['nbin'],pair=r['pair'],bounds=[xlo,xhi,ylo,yhi],face_inside_witnesses=witnesses,reference_area=float(refs[2]),reference_changes=[float(abs(refs[1]-refs[0])),float(abs(refs[2]-refs[1]))],reference_signed_error=float(q-refs[2]),variants=variants))
        print('panel',k+1,'/',len(source['rows']),flush=True)
    stats=[]
    for j,budget in enumerate((32,128)):
        ratios=[r['variants'][j]['ratio_to_original_separate_rows'] for r in cases]
        stats.append(dict(budget=budget,mean_ratio=float(np.mean(ratios)),maximum_ratio=max(ratios),seconds=sum(r['variants'][j]['seconds'] for r in cases),mean_relative_width=float(np.mean([(r['variants'][j]['proof']['area_upper']-r['variants'][j]['proof']['area_lower'])/r['reference_area'] for r in cases]))))
    result=dict(cases=len(cases),violations=violations,rows=cases,stats=stats,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),input_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),scope='supplied local rectangle includes exterior half-row; physical panel extent and total flux uncertified')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(dict(cases=len(cases),violations=violations,stats=stats))
    if violations:raise RuntimeError('endpoint panel enclosure violation')

if __name__=='__main__':main()
