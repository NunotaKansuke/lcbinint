"""High precision direct-map checks for difficult local endpoint panels."""
import json,hashlib
from pathlib import Path
from .lens_endpoint_model_audit import chains,evaluate,INPUT

def main():
    result_path=Path('tests/diagnostics/results/recal2026/lens-endpoint-model-20261013-v2/summary.json')
    rows=json.loads(result_path.read_text())['rows']
    selected=sorted(rows,key=lambda r:abs((r['actual_panel_residual']-r['fast_model']['residual'])/r['actual_panel_residual']),reverse=True)[:12]
    traces=json.loads(INPUT.read_text());results=[]
    for r in selected:
        t=next(t for t in traces if t['input']['key']==r['input']['key'])
        direction,events=next((d,e) for d,e in chains(t['events']) if d==r['direction'] and e[0]['iy']==r['endpoint_row'])
        precise=evaluate(r['input'],direction,events,high_precision=True)
        difference=abs(precise['actual_panel_residual']-r['actual_panel_residual'])
        allowance=max(r['reference_uncertainty'],precise['reference_uncertainty'],r['input']['rho']**2*1e-10)
        assert difference<=allowance,(difference,allowance)
        results.append(dict(key=r['input']['key'],direction=direction,row=r['endpoint_row'],reference_difference=difference,allowance=allowance,precise=precise))
    out=Path('tests/diagnostics/results/recal2026/endpoint-reference-precision-20261013-v1');out.mkdir(exist_ok=False)
    summary=dict(cases=len(results),checks_passed=len(results),results=results,scope='60 decimal digit direct lens-map polishing of endpoint and sextic slice roots; quadrature remains binary64; no certified reference',source_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('precision checks',len(results),'maximum difference',max(r['reference_difference'] for r in results))

if __name__=='__main__':main()
