"""Pair the frozen polar baseline with a candidate on identical inputs."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
import make_polar_adaptive_vbm_six_panel_20261014 as bench

ROOT = bench.ROOT
OUT = ROOT / 'tests/diagnostics/results/recal2026/polar-speed-20261014'


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--samples', type=int, default=384)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--baseline', type=Path, help='Frozen executable for the matched comparison')
    args = parser.parse_args()
    if '/' in args.name or args.samples < 1:
        parser.error('use a simple candidate name and positive sample count')
    os.sched_setaffinity(0, {0})
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for key in list(os.environ):
        if key.startswith('LCBININT_DIAGNOSTIC_'):
            os.environ.pop(key)
    inputs = bench.read_inputs()
    if not args.full:
        selected = random.Random(20261014097).sample(inputs, min(args.samples, len(inputs)))
        mandatory = {'1360', '1361', '1364', '1366', '3486', '3679', '1717', '5099'}
        selected_ids = {r['geom_id'] for r in selected}
        selected += [r for r in inputs if r['geom_id'] in mandatory - selected_ids]
        inputs = selected
    run = OUT / args.name
    run.mkdir(parents=True, exist_ok=True)
    bench.RUN = run
    command = bench.prepare_runner()
    baseline = args.baseline.resolve() if args.baseline else OUT / 'baseline-runner'
    candidate = run / 'runner'
    manifest = dict(
        inputs_sha256=hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
        baseline_sha256=bench.sha256(baseline), candidate_sha256=bench.sha256(candidate),
        source_sha256=bench.sha256(ROOT / 'src/lcbinint/magnification/adaptive_polar_impl.inc'),
        source_files={str(path.relative_to(ROOT)):bench.sha256(path) for path in (
            ROOT/'src/lcbinint/magnification/adaptive_polar_impl.inc',
            ROOT/'src/lcbinint/magnification/adaptive_polar_polynomial.hpp',
            ROOT/'src/lcbinint/magnification/adaptive_polar_roots.hpp',
            ROOT/'src/lcbinint/magnification/finite_source_magnifier.cpp',
            ROOT/'src/lcbinint/magnification/probe_diagnostics.hpp',
            ROOT/'python/bind_lc.cpp',
            bench.RUNNER_SOURCE)},
        compiler_command=command, cpu_affinity=[0], threads=1,
        timing='same preplanned entry, one warmup per target, median of three; alternating executable order by 32-input shard',
    )
    manifest_path = run / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError('campaign identity changed; use another candidate name')
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    (run / 'source.inc').write_bytes((ROOT / 'src/lcbinint/magnification/adaptive_polar_impl.inc').read_bytes())
    (run / 'roots.hpp').write_bytes((ROOT / 'src/lcbinint/magnification/adaptive_polar_roots.hpp').read_bytes())
    (run / 'polynomial.hpp').write_bytes((ROOT / 'src/lcbinint/magnification/adaptive_polar_polynomial.hpp').read_bytes())
    baseline_rows, candidate_rows = [], []
    started = time.monotonic()
    for index, offset in enumerate(range(0, len(inputs), 32)):
        part = inputs[offset:offset+32]
        input_path = run / f'{index:04d}-input.tsv'
        input_path.write_text(''.join('\t'.join(r[k] for k in ('geom_id','s','q','rho','time','y','c'))+'\n' for r in part))
        order = [('baseline', baseline), ('candidate', candidate)]
        if index % 2:
            order.reverse()
        for name, executable in order:
            path = run / f'{index:04d}-{name}.tsv'
            if not bench.shard_is_complete(path, part):
                with (run / f'{index:04d}-{name}.log').open('a') as log:
                    process = subprocess.Popen([str(executable), str(input_path), str(path)],
                                               cwd=ROOT, stdout=log, stderr=log)
                    bench.write_status(run/'status.json',dict(state='running',pid=os.getpid(),
                        worker_pid=process.pid,method=name,completed_inputs=offset,total_inputs=len(inputs),
                        elapsed_seconds=time.monotonic()-started,updated_unix=time.time()))
                    try:
                        code=process.wait(timeout=900)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                        raise RuntimeError(f'timeout on {name} shard {index}; partial data retained')
                    if code:
                        raise RuntimeError(f'{name} shard {index} exited {code}; partial data retained')
            if not bench.shard_is_complete(path, part):
                raise RuntimeError(f'incomplete {name} shard {index}')
            (baseline_rows if name=='baseline' else candidate_rows).extend(read(path))
        print(args.name, min(offset+len(part),len(inputs)), '/', len(inputs), flush=True)
        bench.write_status(run/'status.json',dict(state='running',pid=os.getpid(),
            completed_inputs=min(offset+len(part),len(inputs)),total_inputs=len(inputs),
            elapsed_seconds=time.monotonic()-started,updated_unix=time.time()))
    write(run/'baseline.tsv', baseline_rows)
    write(run/'candidate.tsv', candidate_rows)
    baselines = {(r['sample_id'],float(r['target'])):r for r in baseline_rows}
    input_by_id = {r['geom_id']:r for r in inputs}
    joined = []
    for r in candidate_rows:
        b = baselines[r['sample_id'],float(r['target'])]
        inp = input_by_id[r['sample_id']]
        ref = float(inp['reference'])
        joined.append(dict(id=r['sample_id'],profile=inp['profile'],target=float(r['target']),
            baseline=b,candidate=r,reference=ref,
            baseline_error=abs(float(b['magnification'])/ref-1),
            candidate_error=abs(float(r['magnification'])/ref-1),
            speed_ratio=float(b['ms'])/float(r['ms']) if float(r['ms'])>0 else math.nan))
    groups = []
    for profile in ('uniform','linear'):
        for target in (1e-3,1e-4):
            rows = [r for r in joined if r['profile']==profile and r['target']==target]
            ratios=[r['speed_ratio'] for r in rows if math.isfinite(r['speed_ratio'])]
            groups.append(dict(profile=profile,target=target,conditions=len(rows),
                median_baseline_over_candidate=statistics.median(ratios),
                geometric_baseline_over_candidate=math.exp(statistics.mean(math.log(x) for x in ratios)),
                median_candidate_ms=statistics.median(float(r['candidate']['ms']) for r in rows),
                baseline_reference_disagreements=sum(r['baseline']['converged']=='1' and r['baseline_error']>target for r in rows),
                candidate_reference_disagreements=sum(r['candidate']['converged']=='1' and r['candidate_error']>target for r in rows),
                candidate_rejected=sum(r['candidate']['converged']!='1' for r in rows),
                median_column_ratio=statistics.median(float(r['baseline']['columns'])/max(1,float(r['candidate']['columns'])) for r in rows)))
    summary=dict(inputs=len(inputs),conditions=len(joined),seconds=time.monotonic()-started,groups=groups,
        magnification_bit_matches=sum(r['baseline']['magnification']==r['candidate']['magnification'] for r in joined),
        indicator_bit_matches=sum(r['baseline']['indicator']==r['candidate']['indicator'] for r in joined),
        new_reference_disagreements=[dict(id=r['id'],profile=r['profile'],target=r['target'],error=r['candidate_error']) for r in joined
            if r['candidate']['converged']=='1' and r['candidate_error']>r['target'] and not (r['baseline']['converged']=='1' and r['baseline_error']>r['target'])],
        certified=False,complete_error_model=False)
    (run/'joined.json').write_text(json.dumps(joined,indent=2)+'\n')
    (run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    bench.write_status(run/'status.json',dict(state='paired_measurements_complete',inputs=len(inputs),
        conditions=len(joined),seconds=summary['seconds'],updated_unix=time.time()))
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
