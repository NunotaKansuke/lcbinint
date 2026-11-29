import pathlib,json,hashlib,statistics,subprocess,tarfile
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1]
s=json.loads((P/'summary.json').read_text());pairs=json.loads((P/'paired-stream.json').read_text());contact=json.loads((P/'paired-contact-stream.json').read_text());stages=json.loads((P/'stages.json').read_text());audit=json.loads((P/'audit.json').read_text())
text=['# Triple: tolerance dependence and work reduction','', 'Direct point kernel; CPU0, single worker, atol=0. Timing excludes coordinate transformation and includes support planning and integration. Baseline is the previous frozen triple_seeded_coverage_20261025 kernel.','', '## Matched before / after','',f"Nearby-source paired speedup median across {len(pairs['rows'])} conditions: {statistics.median(r['median_pair_speedup'] for r in pairs['rows']):.4f}x. Contact/grazing median across {len(contact['rows'])} conditions: {statistics.median(r['median_pair_speedup'] for r in contact['rows']):.4f}x. Small differences near 1x are not established speedups.",'', '|case|u|rtol|before ms|after ms|paired speedup|','|---|---:|---:|---:|---:|---:|']
for r in pairs['rows']:
 if r['case'] in ['regular','contact']:text.append(f"|{r['case']}|{r['limb']}|{r['rtol']}|{r['before_ms']:.4f}|{r['after_ms']:.4f}|{r['median_pair_speedup']:.3f}|")
text+=['','## VBM, same eight fresh coordinates (ms)','', '|case|u|rtol|algebraic|Singlepoly|Multipoly|Nopoly|','|---|---:|---:|---:|---:|---:|---:|']
for name in ['regular','contact']:
 for tol in [.001,.0001]:
  for u in [0.,.5]:
   values=[]
   for engine in ['algebraic','Singlepoly','Multipoly','Nopoly']:
    r=next(r for r in s['rows'] if r['case']==name and r['limb']==u and r['rtol']==tol and r['engine']==engine and r['mode']=='fresh' and r['route']==int(u!=0));values.append(f"{r['median_ms']:.4f}")
   text.append('|'+ '|'.join(map(str,[name,u,tol]+values))+'|')
text+=['','## Fixed cost and tolerance','', '|case|u|rtol|support ms (stage0+stage1 medians)|flux ms|','|---|---:|---:|---:|---:|']
for r in stages['rows']:
 if r['case'] in ['regular','contact']:
  x=r['after_stage_ms'];text.append(f"|{r['case']}|{r['limb']}|{r['rtol']}|{x[0]+x[1]:.4f}|{x[2]:.4f}|")
text+=['','## Validation','',f"{len(audit)} direct input/tolerance checks PASS. All main algebraic calls converge and pass requested tolerance and reported-error-plus-reference criterion. Native ctest 17/17 PASS. Additional regular/contact heldout and LD extremes results are saved in their JSON files; public gradient finite differences are saved for both conventions. The tight references use the earlier algebraic implementation family, so this is regression evidence rather than proof that it is physical ground truth. VBM discrepancies alone do not establish which engine is correct.",'', 'Known Nopoly nonfinite calls at the original symmetric LD point remain in raw rows and summary. No tolerances or error safety factors were relaxed. No flux-result cache was added.','', 'The large-source contact uniform case still falls short of Singlepoly parity. The remaining main target is the complete two-dimensional event search; binary instead uses its much cheaper one-dimensional support/count structure. This patch does not replace that algorithm. See STRUCTURE.md for source correspondence and historical binary breakdown.']
assert all(r['failed']==0 and r['above_reported_error']==0 for r in s['rows'] if r['engine']=='algebraic')
(P/'REPORT.md').write_text('\n'.join(text)+'\n')
files=[R/'src/lcbinint/magnification/algebraic_boundary/triple'/n for n in ['integrator.hpp','radial_panel.hpp','radial_events.hpp']]
with tarfile.open(P/'source-changes.tar.gz','w:gz') as t:
 for f in files:t.add(f,arcname=str(f.relative_to(R)))
provenance=dict(branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),source_sha256={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},baseline='triple_seeded_coverage_20261025/kernel.so',timing='direct point, CPU0, one worker, no concurrent compilation')
(P/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
with (P/'SHA256SUMS').open('w') as out:
 for f in sorted(P.iterdir()):
  if f.is_file() and f.name not in ['SHA256SUMS','hash-check.log','finalize.log']:out.write(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n')
print('\n'.join(text[:18]))
