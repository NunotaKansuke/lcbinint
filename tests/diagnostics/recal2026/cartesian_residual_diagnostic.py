"""Single-grid Cartesian residual candidates; diagnostics, never acceptance."""
import argparse,hashlib,json,math,os,time
from pathlib import Path
from collections import defaultdict
from .probe_build import activate


def indicators(events,flux):
    rows=defaultdict(float);counts=defaultdict(int);endpoint_rows=set();model_signed=0.;model_absolute=0.;root_lower=0.;root_upper=0.;rounded=0
    for e in events:
        iy=e['iy'];rows[iy]+=e['midpoint_area'];counts[iy]+=1
        if e['outer_pair']>=0:endpoint_rows.add(iy)
        model_signed+=e['signed_model_flux_residual']*e['outer_weight']
        model_absolute+=e['absolute_model_flux_residual']*abs(e['outer_weight'])
        scale=e['cell_spacing']**2*e['outer_weight']
        root_lower+=scale*(e['left_fraction']-e['left_bracket_upper']+e['right_fraction']-e['right_bracket_upper'])
        root_upper+=scale*(e['left_fraction']-e['left_bracket_lower']+e['right_fraction']-e['right_bracket_lower'])
        rounded+=e['rounded_zero_edges']
    keys=set(rows)
    keys.update(iy+d for iy in list(rows) for d in (-1,1))
    old=0.;all_signed=0.;unsafe_abs=0.;grouped=0.;current=0.;last=None;groups=0;unsafe_rows=0
    for iy in sorted(keys):
        second=rows.get(iy-1,0.)-2*rows.get(iy,0.)+rows.get(iy+1,0.)
        old+=abs(second);all_signed+=second
        count=counts.get(iy,0)
        safe=count>0 and all(counts.get(iy+d,0)==count for d in (-2,-1,1,2)) and all(iy+d not in endpoint_rows for d in (-2,-1,0,1,2))
        if safe:
            if last is None or iy!=last+1:
                if last is not None:grouped+=abs(current);groups+=1
                current=0.
            current+=second;last=iy
        else:
            if last is not None:grouped+=abs(current);groups+=1;current=0.;last=None
            unsafe_abs+=abs(second);unsafe_rows+=1
    if last is not None:grouped+=abs(current);groups+=1
    return dict(outer_absolute_second_difference=old/(24*flux),outer_smooth_signed=grouped/(24*flux),outer_unsafe_absolute=unsafe_abs/(24*flux),outer_grouped_candidate=(grouped+unsafe_abs)/(24*flux),naive_whole_signed=abs(all_signed)/(24*flux),model_signed=model_signed/flux,model_absolute=model_absolute/flux,numerical_uniform_root_lower=root_lower/flux,numerical_uniform_root_upper=root_upper/flux,numerical_uniform_root_magnitude=max(abs(root_lower),abs(root_upper))/flux,rounded_zero_edges=rounded,smooth_groups=groups,unsafe_rows=unsafe_rows,row_count=len(rows))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,default=Path('tests/diagnostics/results/recal2026/global-error-triage-20261013-v2/no_component_refinement.json'));parser.add_argument('--output',type=Path,default=Path('tests/diagnostics/results/recal2026/cartesian-residual-diagnostic-20261013-v2'));args=parser.parse_args()
    for key in list(os.environ):
        if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
    os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
    lc=activate();n=lc._lcbinint
    source_path=args.input
    source=json.loads(source_path.read_text())
    out=args.output;out.mkdir(exist_ok=False)
    rows=[];saved=[];comparisons=[]
    for r in source['rows']:
        if r['grid']!='cartesian':continue
        args=dict(s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=r['nbin'],limb_darkening_c=r['c'])
        start=time.perf_counter();trace=n.binary_cartesian_trace(r['x'],r['y'],**args);elapsed=time.perf_counter()-start
        assert trace['complete'];events=trace['boundary_diagnostics'];assert all(e['fill_level']==0 for e in events)
        flux=math.pi*r['rho']**2*(1-r['c']/3)
        reconstructed=math.fsum(e['outer_corrected_area'] for e in events)/flux
        assert abs(reconstructed-trace['magnification'])<1e-12*max(abs(trace['magnification']),1)
        ind=indicators(events,flux);value=trace['magnification'];error=abs(value-r['reference'])
        match=abs(value-r['magnification'])<1e-12*max(abs(value),1)
        item=dict(input=r,value=value,absolute_error=error,master_no_refinement_match=match,indicators=ind,trace_seconds=elapsed,scope='component refinement disabled; floating sign brackets and sample differences uncertified')
        if r['c']==0:
            item['candidate_with_position']=ind['outer_grouped_candidate']+ind['numerical_uniform_root_magnitude']
        # Final Bennett-weighted sequence: diagnostic only; the midpoint
        # remainder coefficient is not justified for this transformed sequence.
        corrected_events=[dict(e,midpoint_area=e['outer_corrected_area']) for e in events]
        item['corrected_row_indicators']=indicators(corrected_events,flux)
        rows.append(item);saved.append(dict(input=r,events=events))
        # Same native integration with diagnostics disabled: changed recording
        # must not change the numerical result (no new map/root queries).
        os.environ.pop('LCBININT_BOUNDARY_DIAGNOSTICS');other=n.binary_cartesian_trace(r['x'],r['y'],**args);os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1'
        assert other['magnification']==value
        comparisons.append(dict(key=r['key'],exact_value_equal=True))
    stats=[]
    for c in (0.,.5):
        for bins in (16,64):
            group=[r for r in rows if r['input']['c']==c and r['input']['nbin']==bins]
            ratios=sorted(r['indicators']['numerical_uniform_root_magnitude']/max(r['absolute_error'],r['input']['reference_stability'],1e-300) for r in group)
            stats.append(dict(c=c,nbin=bins,cases=len(group),outer_absolute_covered=sum(r['absolute_error']<=r['indicators']['outer_absolute_second_difference'] for r in group),outer_grouped_covered=sum(r['absolute_error']<=r['indicators']['outer_grouped_candidate'] for r in group),mean_grouped_over_absolute=sum(r['indicators']['outer_grouped_candidate']/r['indicators']['outer_absolute_second_difference'] for r in group)/len(group),uniform_position_diagnostic_median_over_actual_error=(ratios[4]+ratios[5])/2 if c==0 else None,position_diagnostic_applicable=c==0,rounded_zero_edges=sum(r['indicators']['rounded_zero_edges'] for r in group)))
    result=dict(rows=rows,stats=stats,on_off_checks=comparisons,master_matches=sum(r['master_no_refinement_match'] for r in rows),native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),input_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),extra_image_roots=0,scope='single-grid diagnostic candidates only; no global error guarantee or nbin reduction')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');(out/'traces.json').write_text(json.dumps(saved)+'\n');print(dict(master_matches=result['master_matches'],cases=len(rows),stats=stats))

if __name__=='__main__':main()
