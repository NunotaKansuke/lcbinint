"""Matched cache comparison, including failures and numerical identity."""
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'tests/diagnostics/results/recal2026/correction-accuracy-cost-20261013'
OUT = ROOT / 'tests/diagnostics/results/recal2026/deferred-cache-production-20261013'
PREFIX = os.environ.get('LCBININT_PRODUCTION_BENCH_PREFIX', '')

def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    command = json.loads((BASE / 'provenance.json').read_text())['build_commands']['corrected']
    command.insert(1, '-DRELATIVE_SINGLE_PASS')
    if os.environ.get('LCBININT_PRODUCTION_BUILD'):
        build = ROOT / os.environ['LCBININT_PRODUCTION_BUILD']
        command = [part.replace(str(ROOT / 'build-boundary-support'), str(build))
                   for part in command if part != '-I' + str(ROOT / 'experiments/boundary-support-overlay/src')]
    command[command.index('-o') + 1] = str(OUT / 'runner')
    subprocess.run(command, check=True)
    for repeat in range(3):
        for mode in (['before', 'after'] if repeat % 2 == 0 else ['after', 'before']):
            env = os.environ.copy()
            env.pop('LCBININT_DIAGNOSTIC_DEFER_LATTICE_CACHE', None)
            if os.environ.get('LCBININT_PRODUCTION_COMPARE_GUARD'):
                env.pop('LCBININT_DIAGNOSTIC_DISABLE_DEFER_LATTICE_CACHE', None)
                if mode == 'before':
                    env['LCBININT_DIAGNOSTIC_DISABLE_MISSING_CAP_GUARD'] = '1'
                else:
                    env.pop('LCBININT_DIAGNOSTIC_DISABLE_MISSING_CAP_GUARD', None)
            elif mode == 'before':
                env['LCBININT_DIAGNOSTIC_DISABLE_DEFER_LATTICE_CACHE'] = '1'
            else:
                env.pop('LCBININT_DIAGNOSTIC_DISABLE_DEFER_LATTICE_CACHE', None)
                env['LCBININT_DIAGNOSTIC_DEFER_LATTICE_CACHE'] = '1'
            subprocess.run([str(OUT / 'runner'), str(OUT / 'input.tsv'),
                            str(OUT / f'{PREFIX}{mode}-{repeat}.tsv'), 'adaptive'], env=env, check=True)
        print('repeat', repeat, flush=True)
    rows = {}
    for mode in ['before', 'after']:
        for repeat in range(3):
            for row in csv.DictReader((OUT / f'{PREFIX}{mode}-{repeat}.tsv').open(), delimiter='\t'):
                rows[mode, repeat, row['sample_id'], row['target']] = row
    inputs = json.loads((OUT / 'inputs.json').read_text())
    groups = []
    for profile in ['uniform', 'linear']:
        for target in ['0.001', '0.0001']:
            pairs, changes = [], []
            exceptions = dict(before=[], after=[])
            bad = dict(before=[], after=[])
            accepted = dict(before=0, after=0)
            for item in inputs:
                if item['profile'] != profile:
                    continue
                key = str(item['sample_id'])
                first = {}
                timing = {}
                for mode in ['before', 'after']:
                    row = rows.get((mode, 0, key, target))
                    if row is None:
                        exceptions[mode].append(key)
                        continue
                    first[mode] = row
                    timing[mode] = statistics.median(float(rows[mode, r, key, target]['ms']) for r in range(3))
                    if row['converged'] == '1':
                        accepted[mode] += 1
                        if abs(float(row['magnification']) / item['reference'] - 1) > float(target):
                            bad[mode].append(key)
                if len(first) == 2:
                    pairs.append((timing['before'], timing['after']))
                    for field in ['magnification', 'indicator', 'refinements', 'converged', 'stop_reason']:
                        if any(rows['before', r, key, target][field] != rows['after', r, key, target][field] for r in range(3)):
                            changes.append([key, field])
            groups.append(dict(profile=profile, target=target, paired_count=len(pairs),
                median_ratio=statistics.median(b / a for a, b in pairs),
                sum_ratio=sum(b for a, b in pairs) / sum(a for a, b in pairs),
                accepted=accepted, exceptions=exceptions, false_accept_ids=bad,
                new_false_accept_ids=sorted(set(bad['after']) - set(bad['before'])),
                numerical_changes=changes))
    result = dict(groups=groups, repetitions=3, cpu=min(os.sched_getaffinity(0)),
                  input_sha256=hashlib.sha256((OUT / 'input.tsv').read_bytes()).hexdigest(),
                  command=command, timing='Initial16; same executable; three alternating batches; native median3; center roots and caustics excluded.')
    (OUT / f'{PREFIX}summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
