"""Scope cleanup, repeatability and retained partial-result regression."""
import json,hashlib,argparse
from pathlib import Path
from .probe_build import activate

def main():
 cli=argparse.ArgumentParser();cli.add_argument('--output',default='adaptive-shared-flux-regression-v1');args=cli.parse_args();lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');saved=json.load(open(b/'adaptive-shared-flux-audit-v3/summary.json'))['rows']
 target=next(r for r in saved if abs(r['input']['s']-1.1319607626541681)<1e-12 and r['c']==.5 and r['tolerance']==1e-4);i=target['input'];kw=dict(s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(.5,0));repeated=[]
 for tol in [1e-4,1e-3,1e-4,1e-4]:
  g=n.binary_adaptive_flux(i['x'],i['y'],**kw,absolute_tolerance=tol);assert g['estimated_target_met'] and abs(g['magnification']-target['reference'])<=tol;repeated.append(dict(tolerance=tol,**g))
 same=[r for r in repeated if r['tolerance']==1e-4];assert all(r['magnification']==same[0]['magnification'] and r['error_indicator']==same[0]['error_indicator'] for r in same)
 base=next(r for r in saved if r['input']['s']==1.3 and r['c']==0);i=base['input'];kw=dict(s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(0,0))
 initial=n.binary_adaptive_flux(i['x'],i['y'],**kw,max_bins=16,absolute_tolerance=1e6)
 partial=n.binary_adaptive_flux(i['x'],i['y'],**kw,max_lattice_maps=initial['new_lattice_maps']+1,absolute_tolerance=1e-8)
 assert not partial['estimated_target_met'] and partial['stop_reason']=='evaluation_budget';assert partial['magnification']==initial['magnification']
 full=n.binary_adaptive_flux(i['x'],i['y'],**kw,absolute_tolerance=1e-4);assert full['estimated_target_met'] and abs(full['magnification']-base['reference'])<=1e-4
 for invalid_args in [dict(max_bins=48),dict(max_lattice_maps=0),dict(absolute_tolerance=0)]:
  try:n.binary_adaptive_flux(i['x'],i['y'],**kw,**invalid_args)
  except ValueError:pass
  else:raise AssertionError('invalid request accepted')
 out=b/args.output;out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(repeated=repeated,initial=initial,partial=partial,full=full,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),note='Repeated geometry is a correctness/cache-order regression only; not a timing claim. Budget result retains prior flux within call; no cross-call resume API.'),indent=2)+'\n');print('regressions passed')
if __name__=='__main__':main()
