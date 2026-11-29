"""Check default cache integration through the Python adaptive entry."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'tests/diagnostics/results/recal2026/deferred-cache-production-20261013'
os.environ.setdefault('LCBININT_PROBE_BUILD', str(ROOT / 'build-boundary-support'))
from probe_build import activate
lcbinint = activate()

def main():
    native = lcbinint._native
    if not hasattr(native, 'binary_adaptive_flux'):
        raise RuntimeError('Adaptive entry is missing from the selected build')
    for flag in ['LCBININT_DIAGNOSTIC_DIRECTIONAL_ADAPTIVE',
                 'LCBININT_DIAGNOSTIC_LOCAL_ROW_INTERPOLATION',
                 'LCBININT_DIAGNOSTIC_LOCAL_BOUNDARY_STRIPS',
                 'LCBININT_DIAGNOSTIC_LOCAL_VERTICAL_CAPS',
                 'LCBININT_DIAGNOSTIC_DEFECT_CORRECTION',
                 'LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE']:
        if os.environ.get('LCBININT_BENCH_NO_ALGORITHM_ENV'):
            os.environ.pop(flag, None)
        else:
            os.environ[flag] = '1'
    os.environ['LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE'] = '1'
    inputs = json.loads((OUT.parent / 'correction-accuracy-cost-20261013/inputs.json').read_text())
    fields = ['magnification', 'error_indicator', 'signed_flux_residual',
              'model_remainder_indicator', 'estimated_target_met', 'stop_reason',
              'largest_bins', 'component_refinements', 'certified', 'complete_error_model']
    results = []
    for item in inputs[:16:2]:
        for c in [0.0, 0.5, 1.0]:
            for tolerance in [1e-3, 1e-4]:
                values = {}
                for mode in ['before', 'after']:
                    if mode == 'before':
                        os.environ['LCBININT_DIAGNOSTIC_DISABLE_DEFER_LATTICE_CACHE'] = '1'
                    else:
                        os.environ.pop('LCBININT_DIAGNOSTIC_DISABLE_DEFER_LATTICE_CACHE', None)
                    try:
                        got = native.binary_adaptive_flux(item['x'], item['y'], s=item['s'],
                            q=1 / item['q'], rho=item['rho'], limb_darkening=native.LimbDarkening(c, 0),
                            initial_bins=16, max_bins=512, absolute_tolerance=tolerance,
                            max_lattice_maps=1000000)
                        values[mode] = {field: got[field] for field in fields}
                        values[mode]['pending'] = got['cache_pending_records']
                        values[mode]['materialized'] = got['cache_materialized']
                    except Exception as error:
                        values[mode] = {'exception': type(error).__name__, 'message': str(error)}
                changes = [field for field in fields if values['before'].get(field) != values['after'].get(field)]
                if values['before'].get('exception') != values['after'].get('exception'):
                    changes.append('exception')
                results.append(dict(sample_id=item['sample_id'], c=c, tolerance=tolerance,
                                    values=values, changes=changes))
    successful = sum('exception' not in r['values']['after'] for r in results)
    result = dict(native_path=native.__file__, successful=successful, rows=results,
                  mismatches=sum(bool(r['changes']) for r in results),
                  scope='Python absolute-tolerance entry equivalence; no independent reference accuracy claim.')
    (OUT / 'python-entry.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Python entry', len(results), 'pairs; mismatches', result['mismatches'])
    if result['mismatches'] or successful == 0:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
