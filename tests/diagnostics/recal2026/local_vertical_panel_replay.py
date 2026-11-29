"""Offline local quadrature experiment on real retained image rows.

This measures node demand, not runtime. Source/image coverage is unchanged;
all tip and junction rows retain the original quadrature. The embedded Simpson
pair is local to one panel, never a whole-magnification convergence check.
"""
import argparse, hashlib, heapq, json, math, os
from pathlib import Path
from .probe_build import activate


def integrate_panels(values, spacing, budget, initial_span=16):
    """Reuse dyadic nodes; split only the largest local quadrature defect.

    At the finest saved lattice we retain the original trapezoid, whose error
    is already covered by the native estimator. The extra indicator estimates
    only the replacement of that lattice by local panels; it is not certified.
    """
    used = set()
    leaves = {}
    queue = []
    def node(i):
        used.add(i)
        return values[i]
    def leaf(a, b):
        h = (b-a)*spacing
        if b-a < 4:
            v = spacing*(.5*node(a)+sum(node(i) for i in range(a+1,b))+.5*node(b))
            return v, 0.
        m=(a+b)//2; q1=(a+m)//2; q3=(m+b)//2
        coarse=h*(node(a)+4*node(m)+node(b))/6
        fine=h*(node(a)+4*node(q1)+2*node(m)+4*node(q3)+node(b))/12
        # Replacement of the saved trapezoidal lattice also has its own
        # second-order defect. Compare endpoint slopes at the panel scale.
        # This term tends to zero at the retained finest lattice.
        dleft=(node(q1)-node(a))/(h/4)
        dright=(node(b)-node(q3))/(h/4)
        lattice_defect=spacing*spacing*abs(dright-dleft)/12
        return fine, abs(fine-coarse)/15+lattice_defect
    def put(a,b):
        v,e=leaf(a,b);leaves[a]=(b,v,e);heapq.heappush(queue,(-e,a,b))
    a=0
    while a<len(values)-1:
        remaining=len(values)-1-a
        span=min(initial_span,2**int(math.log2(remaining)))
        put(a,a+span);a+=span
    error=sum(x[2] for x in leaves.values())
    while error>budget and queue:
        neg,a,b=heapq.heappop(queue)
        if a not in leaves or leaves[a][0]!=b:continue
        if b-a<4:continue
        error-=leaves.pop(a)[2];m=(a+b)//2
        put(a,m);put(m,b);error+=leaves[a][2]+leaves[m][2]
    return sum(x[1] for x in leaves.values()), sum(x[2] for x in leaves.values()),len(used),len(leaves)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='local-vertical-panels-v1');args=p.parse_args()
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
        eligible=[]
        for rows in groups.values():
            rows.sort(key=lambda a:(a[4],a[5]));hy=i['rho']/rows[0][3]
            # Preserve eight real tip rows at either end. Gaps, junctions and
            # unresolved horizontal boundaries keep the original integration.
            if len(rows)<25 or any(a[4]+1!=b[4] or a[5]>b[6] or b[5]>a[6] for a,b in zip(rows,rows[1:])) or any(a[10] for a in rows):continue
            core=rows[8:-8]
            # Remove the horizontal Bennett grid-phase defect before fitting.
            vals=[a[7]+a[8]/hy for a in core]
            dense=hy*(.5*vals[0]+sum(vals[1:-1])+.5*vals[-1])
            value,error,nodes,panels=integrate_panels(vals,hy,max(0.,r['tolerance']-g['error_indicator'])*norm/(8*len(groups)))
            eligible.append(dict(rows=len(core),nodes=nodes,panels=panels,delta=(value-dense)/norm,indicator=error/norm))
        mag=g['magnification']+sum(e['delta'] for e in eligible)
        indicator=g['error_indicator']+sum(e['indicator'] for e in eligible)
        results.append(dict(input=i,c=r['c'],tolerance=r['tolerance'],source=r['source'],reference=r['reference'],baseline_error=r['actual_error'],actual_error=abs(mag-r['reference']),estimated_error=indicator,eligible=eligible))
    (out/'replay.json').write_text(json.dumps(results,indent=2))
    groups=[]
    for tol in [1e-3,1e-4]:
        for c in [0,.5,1]:
            rs=[r for r in results if r['c']==c and r['tolerance']==tol];es=[e for r in rs for e in r['eligible']]
            group=dict(c=c,tolerance=tol,calls=len(rs),eligible_calls=sum(bool(r['eligible']) for r in rs),actual_pass=sum(r['actual_error']<=tol for r in rs),false_accept=sum(r['estimated_error']<=tol<r['actual_error'] for r in rs),estimated_met=sum(r['estimated_error']<=tol for r in rs),max_error=max(r['actual_error'] for r in rs),core_rows=sum(e['rows'] for e in es),requested_nodes=sum(e['nodes'] for e in es),max_delta=max([abs(sum(e['delta'] for e in r['eligible'])) for r in rs] or [0]))
            groups.append(group);print(json.dumps(group),flush=True)
    sources=['tests/diagnostics/recal2026/local_vertical_panel_replay.py','experiments/boundary-support-overlay/src/lcbinint/magnification/probe_diagnostics.hpp','experiments/boundary-support-overlay/src/lcbinint/magnification/finite_source_magnifier.cpp','experiments/boundary-support-overlay/python/bind_lc.cpp']
    (out/'summary.json').write_text(json.dumps(dict(groups=groups,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),sources={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in sources},scope='Offline replay of final retained rows, full native regression against 166 saved calls. Node savings only, no speed claim, no certified bound, no coverage improvement; tip and junction integration retained.'),indent=2))

if __name__=='__main__':main()
