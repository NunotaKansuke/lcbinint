"""Actual row-height strip certificates, independent high-precision areas."""
import json,hashlib,os,time
from pathlib import Path
import numpy as np
import mpmath as mp
from .probe_build import activate

def main():
    os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1'
    os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
    os.environ.pop('LCBININT_REPRESENTATIVE_PROBES',None)
    lc=activate();native=lc._lcbinint;mp.mp.dps=60
    out=Path('tests/diagnostics/results/recal2026/boundary-strip-20261012-v6');out.mkdir(exist_ok=False)
    reconstruction=[];rows=[];violations=0;total_time=0.;nodes={n:mp.gauss_quadrature(n,'legendre') for n in (8,16)}
    for s,q in [(1.3,1e4),(1.1,1e5),(.6,1/.3),(1.,1.),(2.,10.)]:
      for n in (16,64):
        trace=native.binary_cartesian_trace(.1,.04,s=s,q=q,rho=.12,source_bins=n)
        assert trace['complete']
        import math
        reconstructed=math.fsum(e['outer_corrected_area'] for e in trace['boundary_diagnostics'])/(math.pi*.12**2)
        relative=abs(reconstructed-trace['magnification'])/abs(trace['magnification'])
        assert relative<1e-12
        reconstruction.append(dict(s=s,q=q,nbin=n,relative_difference=relative))
        events=trace['boundary_diagnostics']
        selected=[e for e in events if e['outer_weight']!=1][:4]
        for e in events[::max(1,len(events)//12)]:
            if e not in selected:selected.append(e)
            if len(selected)>=12:break
        for event in selected:
            h=event['cell_spacing'];yc=event['iy']*h;bounds=((event['lo']-1)*h,event['lo']*h,event['hi']*h,(event['hi']+1)*h,yc-h/2,yc+h/2)
            results=[]
            for tag,depth,pad in [('base0',0,0.),('base3',3,0.),('base6',6,0.),('wide1',3,1.),('wide2',3,2.)]:
                gap=max(0.,bounds[2]-bounds[1]);padding=min(pad*h,.4*gap)
                used=(bounds[0]-padding,bounds[1]+padding,bounds[2]-padding,bounds[3]+padding,bounds[4],bounds[5])
                start=time.perf_counter();p=dict(native._binary_boundary_strip(s,q,.1,.04,.12,*used,depth));elapsed=time.perf_counter()-start;total_time+=elapsed
                results.append(dict(tag=tag,depth=depth,bounds=used,proof=p,seconds=elapsed))
            row_area=event['outer_corrected_area']
            for result in results:
                proof=result['proof']
                if proof['resolved']:
                    bound=max(abs(row_area-proof['area_lower']),abs(row_area-proof['area_upper']))
                    result['row_corrected_error_upper']=float(np.nextafter(bound,np.inf))
            item=dict(s=s,q=q,nbin=n,bounds=bounds,results=results,row_corrected_area=row_area,outer_weight=event['outer_weight'],midpoint_area=event['midpoint_area'])
            accepted_row=next((r for r in results if r['proof']['resolved']),None)
            accepted=accepted_row['proof'] if accepted_row else None
            if accepted:
                ms,mq,sx,sy,rho=map(mp.mpf,(s,q,.1,.04,.12));qr=min(mq,1/mq);m1=1/(1+qr);m2=qr*m1;a=-abs(ms) if mq<1 else abs(ms)
                llo,lhi,rlo,rhi,yl,yh=map(mp.mpf,accepted_row['bounds']);mid=(yl+yh)/2;half=(yh-yl)/2
                def g(x,y):
                    z=mp.mpc(x,y);f=z-m1/(mp.conj(z)-a)-m2/mp.conj(z)-a*m1-mp.mpc(sx,sy)
                    return abs(f)**2-rho**2
                def width(y):
                    l=mp.findroot(lambda x:g(x,y),(llo,lhi),tol=mp.mpf('1e-50'),maxsteps=40)
                    r=mp.findroot(lambda x:g(x,y),(rlo,rhi),tol=mp.mpf('1e-50'),maxsteps=40)
                    assert llo<l<lhi and rlo<r<rhi
                    return r-l
                integrals=[]
                for k in (8,16):
                    xs,ws=nodes[k];integrals.append(half*sum(ws[j]*width(mid+half*xs[j]) for j in range(k)))
                change=abs(integrals[1]-integrals[0]);area=integrals[1]
                all_valid=True
                for result in results:
                    if not result['proof']['resolved']:continue
                    proof=result['proof']
                    valid=mp.mpf(proof['area_lower'])<=area-change and area+change<=mp.mpf(proof['area_upper'])
                    result['reference_area_check']=bool(valid)
                    row_valid=abs(area-mp.mpf(row_area))+change<=mp.mpf(result['row_corrected_error_upper'])
                    result['row_corrected_error_check']=bool(row_valid)
                    violations+=not valid;violations+=not row_valid;all_valid=all_valid and valid and row_valid
                item.update(reference_area=float(area),reference_change=float(change),area_check=bool(all_valid))
            rows.append(item)
      print('geometry completed',s,q,flush=True)
    result=dict(reconstruction=reconstruction,corrected_rows=sum(r['outer_weight']!=1 for r in rows),corrected_resolved_rows=sum(r['outer_weight']!=1 and any(t['proof']['resolved'] for t in r['results']) for r in rows),cases=len(rows),violations=violations,seconds_all_native_calls=total_time,depths={d:dict(resolved=sum(r['results'][j]['proof']['resolved'] for r in rows),certified_substrips=sum(r['results'][j]['proof']['certified_substrips'] for r in rows),unresolved_substrips=sum(r['results'][j]['proof']['unresolved_substrips'] for r in rows)) for j,d in enumerate(('base0','base3','base6','wide1','wide2'))},rows=rows,native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),scope='uniform local two-graph strip only; extra boundaries and Bennett/brightness total remainder uncertified')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k!='rows'})
    if violations:raise RuntimeError('strip interval violation')

if __name__=='__main__':main()
