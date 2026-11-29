"""Validate complete shard identity and coverage; retain numerical failures as diagnostics."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
state=json.loads((HERE/'status.json').read_text())
if not state.get('finished') or state.get('mode')!='full':
    print('Validation deferred until full coordinator finishes.')
    raise SystemExit(0)
manifest=json.loads((HERE/'manifest.json').read_text())
source=json.loads((ROOT/'evidence/library_comparison_20261016/corrected_value_gradient_12cases/inputs.json').read_text())
libs=['vbm','microlux','microjax','autodiff_vbm','lcbinint']
counts={lib:{'value_finite':0,'value_total':0,'gradient_finite':0,'gradient_total':0,'value_gradient_finite':0} for lib in libs}
checks={'requested_tasks':60,'completed_tasks':len(state['completed']),'failed_tasks':state['failed'],'cases':{},'metadata_versions_consistent':True}
versions=None
for c in source['cases']:
    name=c['id'];n=len(c['times']);input_hashes=set();case={}
    for lib in libs:
        d=HERE/'shards'/name/lib
        task=json.loads((d/'task.json').read_text())
        assert task['status']=='completed',(name,lib,task)
        metadata=json.loads((d/'metadata.json').read_text())
        assert metadata['script_sha256']==manifest['runner_sha256']
        assert metadata['versions']['lcbinint']['native_sha256']==manifest['native_sha256']
        if versions is None:versions=metadata['versions']
        assert metadata['versions']==versions,(name,lib,'version identity drift')
        input_hashes.add(metadata['input_hash'])
        summary=json.loads((d/'summary.json').read_text())['cases'][name]
        phases=['value'] if lib=='vbm' else ['value','value_plus_gradient']
        for phase in phases:
            t=summary['timing'][lib+'_'+phase]
            assert t['repetitions']==3 and t['steady_median_ms']>0
        with np.load(d/'raw'/f'{name}.npz',allow_pickle=False) as a:
            np.testing.assert_array_equal(a['times'],np.asarray(c['times']))
            value=a['value__'+lib];assert value.shape==(n,)
            counts[lib]['value_finite']+=int(np.isfinite(value).sum());counts[lib]['value_total']+=n
            if lib!='vbm':
                g=a['gradient__'+lib];assert g.shape==(n,7)
                counts[lib]['gradient_finite']+=int(np.isfinite(g).sum());counts[lib]['gradient_total']+=g.size
                counts[lib]['value_gradient_finite']+=int(np.isfinite(a['value_plus_gradient__'+lib]).sum())
            if lib=='lcbinint':
                backends=np.unique(a['diagnostic__integrator_backend']).tolist()
                assert set(backends)<={'point_source','hexadecapole','seeded_radial_frontier_nested_fejer'}
                case['lcbinint_backends']=backends
                case['lcbinint_gradient_valid_components']=int(a['gradient_valid__lcbinint'].sum())
                case['lcbinint_gradient_components']=int(a['gradient_valid__lcbinint'].size)
                case['lcbinint_accepted_value_epochs']=int(a['value_accepted__lcbinint'].sum())
                case['lcbinint_accepted_gradient_mode_epochs']=int(a['value_accepted__lcbinint_value_plus_gradient'].sum())
    assert len(input_hashes)==1,(name,'inputs differ across libraries')
    checks['cases'][name]=case
for filename,digest in manifest['python_sha256'].items():
    assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==digest,filename
assert hashlib.sha256((ROOT/'build-route-unified/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so').read_bytes()).hexdigest()==manifest['native_sha256']
external=json.loads((HERE/'external-provenance.json').read_text())
repos={'microlux':Path('/rogue1_8/nunota/microlux'),'microjax':Path('/rogue1_8/nunota/microjax'),'autodiff_vbm':Path('/rogue1_8/nunota/moasarc-ecosystem/integration/autodiff-vbm')}
for lib,data in external.items():
    for filename,digest in data['source_and_native_sha256'].items():
        assert hashlib.sha256((repos[lib]/filename).read_bytes()).hexdigest()==digest,(lib,filename)
assert len(state['completed'])==60 and not state['failed']
checks['coverage_and_identity_passed']=True;checks['numerical_counts']=counts
(HERE/'validation.json').write_text(json.dumps(checks,indent=2)+'\n')
p=HERE/'REPORT.md';text=p.read_text();text+='\n## Coverage and identity validation\n\nAll 60 tasks and 108 API phases completed. Each library covers the same 3,317 epochs; all shard input hashes agree within each case. Native/Python identities remained fixed, and external source/native hashes were checked. All lcbinint epochs used the intended point/hex/seeded-frontier backend. Numerical finite counts below are observations, not precision certification.\n\n| Library | Finite values | Finite gradient-mode values | Finite gradient components |\n|---|---:|---:|---:|\n'
for lib,c in counts.items():
    text+=f"| {lib} | {c['value_finite']}/{c['value_total']} | "+('not available | not available |\n' if lib=='vbm' else f"{c['value_gradient_finite']}/{c['value_total']} | {c['gradient_finite']}/{c['gradient_total']} |\n")
text+='\n## lcbinint status coverage\n\nAccepted here means public status OK, not independent scientific certification. `support_unproven` rows remain finite timing candidates and are included in the timing table.\n\n| Case | Accepted value epochs | Accepted gradient-mode epochs | Gradient-valid components | Backends |\n|---|---:|---:|---:|---|\n'
for name,c in checks['cases'].items():
    n=len(next(x for x in source['cases'] if x['id']==name)['times'])
    text+=f"| {name} | {c['lcbinint_accepted_value_epochs']}/{n} | {c['lcbinint_accepted_gradient_mode_epochs']}/{n} | {c['lcbinint_gradient_valid_components']}/{c['lcbinint_gradient_components']} | {', '.join(c['lcbinint_backends'])} |\n"
text+='\nThree steady repetitions do not resolve very small timing differences. Finite outputs, successful measurement completion, public acceptance, and independent accuracy certification are separate claims.\n'
text+='\nExisting MicroLUX native artifacts were pinned by hash; source HEAD alone does not establish how those binaries were built. See external-provenance.json and validation.json for exact identities and per-case lcbinint acceptance/gradient-valid counts.\n';p.write_text(text)
print(json.dumps({'coverage_and_identity_passed':True,'counts':counts}))
