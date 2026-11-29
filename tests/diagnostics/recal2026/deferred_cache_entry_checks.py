"""Check eager fallback for small budgets and non16 starting grids."""
import csv
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'tests/diagnostics/results/recal2026/deferred-cache-production-20261013'

def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    command = json.loads((OUT / 'final-summary.json').read_text())['command']
    command[command.index('-o') + 1] = str(OUT / 'runner-entry')
    subprocess.run(command, check=True)
    rows = (OUT / 'input.tsv').read_text().splitlines()[-64:][:16]
    path = OUT / 'entry-input.tsv'
    path.write_text('\n'.join(rows) + '\n')
    results = []
    for bins, budget in [(16, 256), (16, 4096), (16, 16384), (8, 1000000), (32, 1000000)]:
        outputs = {}
        for mode in ['before', 'after']:
            env = os.environ.copy()
            env.pop('LCBININT_DIAGNOSTIC_DEFER_LATTICE_CACHE', None)
            env['LCBININT_BENCH_INITIAL_BINS'] = str(bins)
            env['LCBININT_BENCH_MAP_BUDGET'] = str(budget)
            if mode == 'before':
                env['LCBININT_DIAGNOSTIC_DISABLE_DEFER_LATTICE_CACHE'] = '1'
            else:
                env.pop('LCBININT_DIAGNOSTIC_DISABLE_DEFER_LATTICE_CACHE', None)
            target = OUT / f'entry-{bins}-{budget}-{mode}.tsv'
            subprocess.run([str(OUT / 'runner-entry'), str(path), str(target), 'adaptive'], env=env, check=True)
            outputs[mode] = list(csv.DictReader(target.open(), delimiter='\t'))
        fields = ['sample_id', 'nbin', 'target', 'magnification', 'indicator', 'maps',
                  'refinements', 'converged', 'stop_reason']
        changes = [[a['sample_id'], f] for a, b in zip(outputs['before'], outputs['after'])
                   for f in fields if a[f] != b[f]]
        results.append(dict(initial_bins=bins, budget=budget,
                            rows={m: len(v) for m, v in outputs.items()}, changes=changes))
    (OUT / 'entry-checks.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))
    if any(r['changes'] or r['rows']['before'] != r['rows']['after'] for r in results):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
