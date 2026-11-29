#!/usr/bin/env python3
"""Small paired initial-grid probe; no production policy is changed."""
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'tests/diagnostics/results/recal2026/cartesian-polar-optimization-review-20261015/grid-pilot'


def main():
    spec = importlib.util.spec_from_file_location('seed_bench',ROOT/'tests/diagnostics/recal2026/seed_inclusive_cart_polar_benchmark.py')
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    inputs = {r['geom_id']:r for r in bench.read_tsv(bench.INPUTS)}
    old = bench.read_tsv(bench.RUN/'full/raw.tsv')
    failed = {r['sample_id'] for r in old if r['warm_met']=='exception'}
    ids = ['0','84','4906','7196']
    rng = random.Random(20261015)
    for profile in ['uniform','linear']:
        pool = [i for i in inputs if inputs[i]['profile']==profile]
        ids += sorted(failed & set(pool),key=int)[:2]
        ids += rng.sample(pool,4)
    ids = list(dict.fromkeys(ids))
    references = {i:float(inputs[i]['reference']) for i in ids}
    adjudications = ROOT/'figures/recal2026/polar-relative-matched-six-panel-20261015/reference-adjudications.tsv'
    for r in bench.read_tsv(adjudications):
        if r['geom_id'] in references:
            references[r['geom_id']] = float(r['adjudicated_reference'])
    OUT.mkdir(exist_ok=False)
    os.sched_setaffinity(0,{0})
    for key in list(os.environ):
        if key.startswith('LCBININT_'):
            os.environ.pop(key)
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    command = bench.compile_runner(OUT)
    all_rows = []
    parity = []
    for index,i in enumerate(ids):
        input_path = OUT/f'{i}-input.tsv'
        input_path.write_text(bench.native_line(inputs[i])+'\n')
        configurations = [('baseline',16,4),('coarse',8,2)]
        if index%2:
            configurations.reverse()
        for name,cart,polar in configurations:
            raw_path = OUT/f'{i}-{name}.tsv'
            with (OUT/f'{i}-{name}.log').open('w') as log:
                subprocess.run([str(OUT/'runner'),str(input_path),str(raw_path),str(cart),str(polar)],
                    stdout=log,stderr=log,check=True,timeout=60)
            with raw_path.open() as stream:
                parsed = list(csv.reader(stream,delimiter='\t'))
            assert len(parsed)==13 and all(len(r)==23 for r in parsed),(i,name)
            rows = bench.read_tsv(raw_path)
            assert len({(r['method'],r['target'],r['repeat']) for r in rows})==12
            for method in ['cartesian','polar']:
                for target in [1e-3,1e-4]:
                    rr = [r for r in rows if r['method']==method and float(r['target'])==target]
                    r = rr[0]
                    mag = float(r['cold_magnification'])
                    finite = math.isfinite(mag)
                    error = abs(mag/references[i]-1) if finite else math.inf
                    indicator = float(r['cold_indicator'])
                    accepted = r['cold_met']=='1'
                    if method=='polar' and accepted:
                        assert indicator<=target*abs(mag),(i,name,indicator,target,mag)
                    record = dict(id=i,profile=inputs[i]['profile'],configuration=name,method=method,
                        target=target,finite=finite,accepted=accepted,reference_pass=error<=target,
                        error_over_target=error/target,indicator_relative=indicator/abs(mag) if finite else math.inf,
                        cold_ms=statistics.median(float(x['cold_ms']) for x in rr),maps=int(r['cold_maps']))
                    all_rows.append(record)
                    if method=='polar' and name=='baseline':
                        frozen = json.loads((ROOT/'tests/diagnostics/results/recal2026/polar-full-retained-independent-angular-20261015'/f'{int(i):05d}.json').read_text())
                        prior = next(x['result'] for x in frozen if x['target']==target)
                        change = abs(mag/prior['magnification']-1)
                        assert finite and change<1e-7,(i,target,change)
                        parity.append(dict(id=i,target=target,magnification_relative_change=change,
                            indicator_relative_change=abs(indicator-prior['error_indicator'])/max(prior['error_indicator'],1e-300)))
        print('inputs',index+1,'/',len(ids),flush=True)
    groups = []
    for profile in ['uniform','linear']:
        for method in ['cartesian','polar']:
            for target in [1e-3,1e-4]:
                selected = [r for r in all_rows if r['profile']==profile and r['method']==method and r['target']==target]
                baseline = {r['id']:r for r in selected if r['configuration']=='baseline'}
                coarse = {r['id']:r for r in selected if r['configuration']=='coarse'}
                pairs = [i for i in baseline if baseline[i]['finite'] and coarse[i]['finite']]
                accurate = [i for i in pairs if all(r['accepted'] and r['reference_pass'] for r in [baseline[i],coarse[i]])]
                groups.append(dict(profile=profile,method=method,target=target,inputs=len(baseline),
                    finite_pairs=len(pairs),both_accurate_pairs=len(accurate),
                    accurate_paired_median_speedup=statistics.median(baseline[i]['cold_ms']/coarse[i]['cold_ms'] for i in accurate) if accurate else None,
                    baseline_false_accepts=[i for i,r in baseline.items() if r['accepted'] and not r['reference_pass']],
                    coarse_false_accepts=[i for i,r in coarse.items() if r['accepted'] and not r['reference_pass']],
                    new_precision_failures=[i for i in baseline if baseline[i]['accepted'] and baseline[i]['reference_pass'] and not(coarse[i]['accepted'] and coarse[i]['reference_pass'])],
                    baseline_exceptions=[i for i,r in baseline.items() if not r['finite']],
                    coarse_exceptions=[i for i,r in coarse.items() if not r['finite']]))
    result = dict(ids=ids,groups=groups,rows=all_rows,baseline_polar_api_parity=parity,
        schema_columns=23,source_sha256=bench.sha256(bench.RUNNER_SOURCE),
        library_sha256=bench.sha256(bench.BUILD/'liblcbinint_magnification.a'),
        header_sha256=bench.sha256(ROOT/'src/lcbinint/magnification/probe_diagnostics.hpp'),
        command=command,cpu=0,threads=1,selection='four regression cases, four known budget failures and eight deterministic sampled inputs',
        timing='median3 seed-cache misses plus adaptive integration; roots/caustics prebuilt; configuration order alternates by input')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Paired coarse-start pilot','',f'{len(ids)} geometries; median3; CPU0; one thread. Cartesian16 vs8 and Polar4 vs2.','',
        '|profile|method|target|accurate pairs|baseline / coarse median|new precision failures|baseline exceptions|coarse exceptions|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        speed=g['accurate_paired_median_speedup']
        lines.append(f"|{g['profile']}|{g['method']}|{g['target']:g}|{g['both_accurate_pairs']}|{speed:.3f}|{len(g['new_precision_failures'])}|{len(g['baseline_exceptions'])}|{len(g['coarse_exceptions'])}|" if speed else str(g))
    lines += ['', 'This failure-enriched small matrix is a screening experiment, not a full-corpus speed or precision guarantee. '
        'Exceptions and inaccurate pairs are retained in summary.json, and excluded only from the explicitly accurate paired timing statistic. '
        'Baseline Polar matches the completed API audit within 1e-7 relative magnification; the indicator is checked against its requested magnification-error budget.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    main()
