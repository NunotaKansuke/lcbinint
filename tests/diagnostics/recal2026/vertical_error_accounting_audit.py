"""Offline local quadrature experiment on real retained image rows.

This measures node demand, not runtime. Source/image coverage is unchanged;
all tip and junction rows retain the original quadrature. The embedded Simpson
pair is local to one panel, never a whole-magnification convergence check.
"""
import argparse, hashlib, heapq, json, math, os
from pathlib import Path
from .probe_build import activate


from .local_vertical_panel_replay import integrate_panels

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='vertical-error-accounting-v1');args=p.parse_args()
    root=Path('tests/diagnostics/results/recal2026');out=root/args.output;out.mkdir(exist_ok=True)
    for key in ['ADAPTIVE_COST_TRACE','AUDIT_BOUNDARY_STRIPS','AUDIT_INTERPOLATED_ROWS','INTERIOR_BLOCKS','LOCAL_HORIZONTAL_ROWS','ADAPTIVE_JUMP4']:
        os.environ.pop('LCBININT_DIAGNOSTIC_'+key,None)
    for key in ['DIRECTIONAL_ADAPTIVE','LOCAL_BOUNDARY_STRIPS','LOCAL_ROW_INTERPOLATION','ROW_PANEL_TRACE']:
        os.environ['LCBININT_DIAGNOSTIC_'+key]='1'
    lc=activate();n=lc._lcbinint
    saved=json.loads((root/'local-row-interpolation-v10/accuracy.json').read_text())
    results=[]
    for r in saved:
        i=r['input'];g=n.binary_adaptive_flux(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(r['c'],0),initial_bins=16,max_bins=512,absolute_tolerance=r['tolerance'],max_lattice_maps=1000000)
        for key in ['magnification','error_indicator','new_lattice_maps','history','components']:
            assert g[key]==r[key],(key,i)
        final=max(row[0] for row in g['row_panel_rows'])
        groups={}
        for row in g['row_panel_rows']:
            if row[0]==final:groups.setdefault(int(row[1]),[]).append(row)
        norm=math.pi*i['rho']**2*(1-r['c']/3)
        parts={int(a[1]):a for a in g['row_panel_errors'] if a[0]==final}
        inputs=[]
        for cid,rows in groups.items():
            rows.sort(key=lambda a:(a[4],a[5]));hy=i['rho']/rows[0][3]
            if len(rows)<25 or any(a[4]+1!=b[4] or a[5]>b[6] or b[5]>a[6] for a,b in zip(rows,rows[1:])) or any(a[10] for a in rows):continue
            core=rows[8:-8];vals=[a[7]+a[8]/hy for a in core]
            dense=hy*(.5*vals[0]+sum(vals[1:-1])+.5*vals[-1])
            inputs.append((cid,vals,hy,dense))
        variants={}
        for mode in ['slack','shift','absolute']:
            scale=1.;attempts=0
            while True:
                eligible=[];signed=[a[2] for a in g['components']];rem=[a[3] for a in g['components']]
                for cid,vals,hy,dense in inputs:
                    budget=(max(0.,r['tolerance']-g['error_indicator'])/(8*len(groups)) if mode=='slack' else r['tolerance']/(8*len(groups)))*norm*scale
                    if mode=='absolute' and attempts==0:budget=math.inf
                    value,error,nodes,panels=integrate_panels(vals,hy,budget)
                    delta=(value-dense)/norm
                    eligible.append(dict(component=cid,rows=len(vals),nodes=nodes,panels=panels,delta=delta,local_indicator=error/norm))
                    if mode=='shift':signed[cid]-=delta
                indicator=(sum(abs(s)+rr for s,rr in zip(signed,rem)) if mode=='shift' else g['error_indicator']+sum(abs(e['delta']) if mode=='absolute' else e['local_indicator'] for e in eligible))
                if indicator<=r['tolerance'] or mode=='slack':break
                # Refine only local panels. All samples are retained by the
                # replay oracle; this control flow is not native runtime.
                attempts+=1;scale*=.25
                if attempts>24:raise RuntimeError(('admission did not settle',i))
            mag=g['magnification']+sum(e['delta'] for e in eligible)
            variants[mode]=dict(actual_error=abs(mag-r['reference']),estimated_error=indicator,eligible=eligible,attempts=attempts)
        results.append(dict(input=i,c=r['c'],tolerance=r['tolerance'],source=r['source'],reference=r['reference'],baseline_error=r['actual_error'],baseline_indicator=g['error_indicator'],baseline_parts=[[v/norm if 2<=j<=9 else v for j,v in enumerate(a)] for a in parts.values()],variants=variants))
    (out/'replay.json').write_text(json.dumps(results,indent=2))
    summary_groups=[]
    for tol in [1e-3,1e-4]:
        for c in [0,.5,1]:
            rs=[r for r in results if r['c']==c and r['tolerance']==tol]
            for mode in ['slack','shift','absolute']:
                vs=[r['variants'][mode] for r in rs];es=[e for v in vs for e in v['eligible']]
                group=dict(mode=mode,c=c,tolerance=tol,calls=len(rs),actual_pass=sum(v['actual_error']<=tol for v in vs),false_accept=sum(v['estimated_error']<=tol<v['actual_error'] for v in vs),estimated_met=sum(v['estimated_error']<=tol for v in vs),max_error=max(v['actual_error'] for v in vs),core_rows=sum(e['rows'] for e in es),requested_nodes=sum(e['nodes'] for e in es),retry_calls=sum(v['attempts']>0 for v in vs),parts=[sum(a[k] for r in rs for a in r['baseline_parts']) for k in [3,5,6,8]])
                summary_groups.append(group);print(json.dumps(group),flush=True)
    sources=['tests/diagnostics/recal2026/vertical_error_accounting_audit.py','tests/diagnostics/recal2026/local_vertical_panel_replay.py','experiments/boundary-support-overlay/src/lcbinint/magnification/cartesian_run_fill.hpp','experiments/boundary-support-overlay/src/lcbinint/magnification/probe_diagnostics.hpp','experiments/boundary-support-overlay/src/lcbinint/magnification/finite_source_magnifier.cpp','experiments/boundary-support-overlay/python/bind_lc.cpp']
    (out/'summary.json').write_text(json.dumps(dict(groups=summary_groups,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),sources={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in sources},scope='Offline replay of final retained rows, full native regression against 166 saved calls. Node savings only, no speed claim, no certified bound, no coverage improvement; tip and junction integration retained.'),indent=2))

if __name__=='__main__':main()
