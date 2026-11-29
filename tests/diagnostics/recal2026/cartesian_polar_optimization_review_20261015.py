#!/usr/bin/env python3
"""Audit saved matched timings and the separately completed Polar corpus.

No new numerical reference is generated and no speed claim is inferred from
map counts. Correct the old runner's Polar indicator units only in this new
analysis; preserve the original measurement files.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'tests/diagnostics/results/recal2026'
OUTPUT = BASE / 'cartesian-polar-optimization-review-20261015'
CAMPAIGN = BASE / 'seed-inclusive-cart-polar-20261015/full'
POLAR = BASE / 'polar-full-retained-independent-angular-20261015'
INPUTS = ROOT / 'figures/recal2026/adaptive-vbm-six-panel-20261014/inputs.tsv'
ADJUDICATIONS = ROOT / 'figures/recal2026/polar-relative-matched-six-panel-20261015/reference-adjudications.tsv'


def read_tsv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantiles(values):
    values = sorted(x for x in values if math.isfinite(x))
    if not values:
        return None
    def percentile(p):
        pos = (len(values)-1)*p
        lo = math.floor(pos)
        hi = math.ceil(pos)
        return values[lo]+(values[hi]-values[lo])*(pos-lo)
    return {'n': len(values), 'p50': percentile(.5), 'p95': percentile(.95), 'max': values[-1]}


def write_tsv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inputs = {r['geom_id']: r for r in read_tsv(INPUTS)}
    references = {key: float(r['reference']) for key, r in inputs.items()}
    for r in read_tsv(ADJUDICATIONS):
        references[r['geom_id']] = float(r['adjudicated_reference'])
    repeats = defaultdict(list)
    for r in read_tsv(CAMPAIGN/'raw.tsv'):
        repeats[(r['sample_id'],r['method'],r['target'])].append(r)
    raw = []
    for rows in repeats.values():
        assert len(rows)==3 and {r['repeat'] for r in rows}=={'0','1','2'}
        representative = dict(next(r for r in rows if r['repeat']=='0'))
        for field in ['cold_ms','warm_ms','seed_only_us']:
            representative[field] = str(statistics.median(float(r[field]) for r in rows))
        raw.append(representative)
    assert len(raw) == len(inputs)*4
    old_groups = defaultdict(list)
    raw_rows = []
    missing_polar = set()
    for r in raw:
        inp = inputs[r['sample_id']]
        mag = float(r['cold_magnification'])
        norm = math.pi*float(inp['rho'])**2*(1-float(inp['c'])/3)
        indicator = float(r['cold_indicator'])
        if r['method'] == 'polar':
            indicator *= norm  # Undo the historical double normalization.
        target = float(r['target'])
        finite = math.isfinite(mag)
        error = abs(mag/references[r['sample_id']]-1) if finite else math.inf
        row = dict(id=r['sample_id'], profile=inp['profile'], method=r['method'],
            target=target, finite=finite, accepted=r['cold_met']=='1',
            error_relative=error, indicator_relative=indicator/abs(mag) if finite else math.inf,
            error_over_target=error/target,
            cold_ms=float(r['cold_ms']), warm_ms=float(r['warm_ms']),
            seed_only_us=float(r['seed_only_us']), maps=int(r['cold_maps'] or 0),
            subdivisions=int(r['cold_subdivisions'] or 0), stop_reason=r['stop_reason'])
        old_groups[(row['profile'], row['method'], target)].append(row)
        raw_rows.append(row)
        if row['method']=='polar' and not finite:
            missing_polar.add((row['id'], target))
    old_summary = []
    for key, rows in sorted(old_groups.items()):
        finite = [r for r in rows if r['finite']]
        accepted = [r for r in finite if r['accepted']]
        false = [r['id'] for r in accepted if r['error_over_target']>1]
        old_summary.append(dict(profile=key[0], method=key[1], target=key[2],
            conditions=len(rows), finite=len(finite), accepted=len(accepted),
            false_accepts=len(false), false_accept_ids=false,
            accepted_error_over_target=quantiles(r['error_over_target'] for r in accepted),
            accepted_indicator_over_error=quantiles(r['indicator_relative']/r['error_relative']
                for r in accepted if r['error_relative']>0),
            cold_ms=quantiles(r['cold_ms'] for r in finite),
            seed_only_us=quantiles(r['seed_only_us'] for r in finite),
            separately_measured_seed_over_cold=quantiles(r['seed_only_us']/(1000*r['cold_ms']) for r in finite),
            cold_over_warm=quantiles(r['cold_ms']/r['warm_ms'] for r in finite)))
    polar_rows = []
    groups = defaultdict(list)
    recovered = []
    for path in sorted(POLAR.glob('[0-9]*.json')):
        for saved in json.loads(path.read_text()):
            r = saved['result']
            key = saved['id']
            error = abs(r['magnification']/references[key]-1)
            row = dict(id=key, profile=saved['profile'], target=saved['target'],
                accepted=r['estimated_target_met'], actual_error_relative=error,
                error_over_target=error/saved['target'],
                indicator_relative=r['error_indicator']/abs(r['magnification']),
                indicator_over_target=r['error_indicator']/r['requested_error_budget'],
                maps=r['new_lattice_maps'], discovery_maps=r['discovery_lattice_maps'],
                discovery_map_fraction=r['discovery_lattice_maps']/max(1,r['new_lattice_maps']),
                columns=r['evaluated_columns'], angular_refinements=r['angular_refinements'],
                radial_refinements=r['radial_refinements'],
                stationary_full_solves=r['stationary_full_solves'],
                partition_acceptance=r['limb_partition_accepts']/max(1,r['limb_partition_checks']),
                smooth_fraction=r['smooth_angular_error']/max(r['error_indicator'],1e-300),
                topology_fraction=r['topology_angular_error']/max(r['error_indicator'],1e-300),
                seed_fraction=r['seed_angular_error']/max(r['error_indicator'],1e-300),
                cap_fraction=r['cap_angular_error']/max(r['error_indicator'],1e-300),
                coverage_fraction=r.get('coverage_angular_error',0)/max(r['error_indicator'],1e-300),
                radial_fraction=r['radial_error_indicator']/max(r['error_indicator'],1e-300),
                stop_reason=r['stop_reason'])
            polar_rows.append(row)
            groups[(row['profile'], row['target'])].append(row)
            if (key, saved['target']) in missing_polar:
                recovered.append(dict(id=key,target=saved['target'],accepted=row['accepted'],error_over_target=row['error_over_target']))
    assert len(polar_rows)==14432
    polar_summary = []
    for key, rows in sorted(groups.items()):
        accepted = [r for r in rows if r['accepted']]
        result = dict(profile=key[0],target=key[1],conditions=len(rows),accepted=len(accepted),
            false_accepts=sum(r['error_over_target']>1 for r in accepted),
            error_over_target=quantiles(r['error_over_target'] for r in accepted),
            error_below_one_percent_target=sum(r['error_over_target']<.01 for r in accepted),
            indicator_over_error=quantiles(r['indicator_relative']/r['actual_error_relative'] for r in accepted if r['actual_error_relative']>0))
        for field in ['indicator_over_target','discovery_map_fraction','maps','columns',
                      'angular_refinements','radial_refinements','stationary_full_solves','partition_acceptance',
                      'smooth_fraction','topology_fraction','seed_fraction','cap_fraction','coverage_fraction','radial_fraction']:
            result[field] = quantiles(r[field] for r in rows)
        polar_summary.append(result)
    transitions = []
    for profile in ['uniform','linear']:
        for method in ['cartesian','polar']:
            lo = {r['id']:r for r in old_groups[(profile,method,1e-3)] if r['finite']}
            hi = {r['id']:r for r in old_groups[(profile,method,1e-4)] if r['finite']}
            ids = sorted(lo.keys() & hi.keys())
            transitions.append(dict(profile=profile,method=method,paired=len(ids),
                strict_over_loose_time=quantiles(hi[i]['cold_ms']/lo[i]['cold_ms'] for i in ids),
                same_map_count=sum(hi[i]['maps']==lo[i]['maps'] for i in ids),
                loose_zero_subdivisions=sum(lo[i]['subdivisions']==0 for i in ids)))
    manifest = json.loads((CAMPAIGN/'manifest.json').read_text())
    provenance = dict(review_script_sha256=digest(Path(__file__)),
        reference_adjudications_sha256=digest(ADJUDICATIONS),
        inputs_sha256=digest(INPUTS),raw_sha256=digest(CAMPAIGN/'raw.tsv'),
        campaign_manifest_sha256=digest(CAMPAIGN/'manifest.json'),
        audit_identity_sha256=digest(BASE/'polar-completion-audit-20261015/identity.json'),
        polar_corpus_identity_sha256=digest(POLAR/'identity.json'),
        current_source_matches_campaign={p:digest(ROOT/p)==h for p,h in manifest['source_sha256'].items() if (ROOT/p).exists()},
        indicator_unit_correction='old Polar indicator multiplied by pi*rho^2*(1-c/3); never applied to Cartesian',
        reference_scope='saved VBM RelTol1e-6 plus three independently adjudicated references; not a global certificate',
        timing_scope=manifest['timing'],
        counts_are_not_timings=True)
    result = dict(matched_timing_groups=old_summary,completed_polar_groups=polar_summary,
        tolerance_transitions=transitions,polar_rows_censored_by_old_runner=len(missing_polar),
        censored_polar_verified_in_completed_audit=len(recovered),
        censored_polar_false_accepts=sum(r['accepted'] and r['error_over_target']>1 for r in recovered),
        provenance=provenance)
    (OUTPUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    write_tsv(OUTPUT/'matched_conditions.tsv',raw_rows)
    write_tsv(OUTPUT/'polar_audit_conditions.tsv',polar_rows)
    lines=['# Cartesian / Polar optimization review','',
        'Saved seed-inclusive matched timings and the separately completed Polar audit are kept distinct. '
        'Polar indicator units are corrected in this analysis only. Original inputs, timings and figures are preserved.','',
        '## Matched timings and reference error','',
        '|profile|method|target|finite / total|false accepts|median actual / target|p95 actual / target|median indicated / actual|median ms|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in old_summary:
        lines.append(f"|{g['profile']}|{g['method']}|{g['target']:g}|{g['finite']}/{g['conditions']}|{g['false_accepts']}|{g['accepted_error_over_target']['p50']:.4g}|{g['accepted_error_over_target']['p95']:.4g}|{g['accepted_indicator_over_error']['p50']:.4g}|{g['cold_ms']['p50']:.4g}|")
    lines += ['', '## Completed Polar error and work decomposition','',
        '|profile|target|false accepts|median actual / target|median indicated / actual|discovery / maps median|angular columns median|smooth error median|topology error median|radial error median|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in polar_summary:
        lines.append(f"|{g['profile']}|{g['target']:g}|{g['false_accepts']}|{g['error_over_target']['p50']:.4g}|{g['indicator_over_error']['p50']:.4g}|{g['discovery_map_fraction']['p50']:.1%}|{g['columns']['p50']:.0f}|{g['smooth_fraction']['p50']:.1%}|{g['topology_fraction']['p50']:.1%}|{g['radial_fraction']['p50']:.1%}|")
    lines += ['', f"The old runner censored {len(missing_polar)} Polar conditions after Cartesian exceptions. "
        f"All {len(recovered)} have results in the separately completed Polar audit; "
        f"false accepts among these: {result['censored_polar_false_accepts']}. These are accuracy results, not replacement matched timings.", '',
        'Error categories describe admission indicators, not CPU time. Discovery map fractions describe evaluation counts, not wall time. '
        'Separate seed-only measurements are not an exact additive decomposition of a cold call.', '',
        '## Candidates and validation gates','',
        '1. Cartesian initial fill: explicitly compare initial8/16, preserving endpoint correction, coarse-start guards, '
        'thin-image/gap/junction fallback and known false accepts. Most loose-tolerance work can precede adaptive refinement.',
        '2. Polar angular admission: corrected Boole values still incur 64 times a lower-order Simpson defect before smooth contraction. '
        'Preserve non-nested Gauss observations and discovery/seed witnesses; do not lower the multiplier globally. '
        'Investigate a matched-order initial indicator and localized contact rules, measuring additional-column cost.',
        '3. Polar discovery: ratio<=4 discovery is distinct from coarse angular integration. '
        'Test initial radial2/4 without dropping narrow components or retry budget accounting; reuse successful discovery work.',
        '4. Polar LD: radial targets reserve only 2% absolute-density or 8% relative-column budgets and an 8x admission factor. '
        'A posteriori allocation could spend more radial error while angular error dominates. '
        'Keep independent physical witnesses, boundary uncertainty and total error budget.',
        '5. LD arithmetic: a column can precompute lens constants and reuse denominators between map, derivatives and weights. '
        'A sixth-degree limb polynomial divided by the exact lens denominator is algebraically equivalent, '
        'but direct Horner evaluation can catastrophically cancel for tiny sources; require roundoff bounds and direct-map fallback. '
        'This is an arithmetic candidate, not a replacement image-flux model.',
        '6. Non-fill overhead: repeated quartic/degree-eight interpolation over retained angular observations, '
        'two angular-column indexes, priority queue panel copies/shared cap allocations and cache bookkeeping. '
        'Profile these explicitly before replacing containers; mathematical guards must survive.', '',
        'No production numerical policy or tolerance is relaxed by this review. The full Polar audit uses the same initial '
        'angular ratio256 as the matched runner; the older ratio64 handoff is historical. '
        'Cartesian initial16 is not evidence for the optional initial8 configuration.', '',
        'The earlier Cartesian phase report is historical: initial fill about78–86% aggregate, '
        'error aggregation about3–4%; these fractions are not current matched Polar timing evidence.', '',
        'Reproduce: `python tests/diagnostics/recal2026/cartesian_polar_optimization_review_20261015.py`. '
        'Requires the preserved local campaign and completed-audit artifacts listed in the script.']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:30]))
    print('Saved:',OUTPUT)


if __name__=='__main__':
    main()
