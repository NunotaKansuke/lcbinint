from pathlib import Path
import json,shutil,subprocess
R=Path.cwd();E=R/'evidence/epoch_reuse_20261020/current-profile';T=E/'instrumented/lcbinint/magnification';save=E/'before-fp-package'
for n in ['lcbinint','lcbinint_jax']:shutil.copytree(E/'package'/n,save/n,dirs_exist_ok=True)
p=T/'algebraic_boundary/tangent/geometry.hpp';s=p.read_text();(E/'geometry-before-fp.hpp').write_text(s)
for name in ['inline std::vector<Pair> known_internal_pairs(', 'inline std::vector<Pair> known_upper_edge_pairs(', 'inline std::vector<Pair> detect(']:
 a=s.index(name);b=s.index('{',a)
 prefix=''
 if 'detect(' in name:
  prefix='\n#if defined(__SSE__)\n if(meter::enabled.load(std::memory_order_relaxed)>0 && (_mm_getcsr() & 0x8040u)) meter::calls[31].fetch_add(1,std::memory_order_relaxed);\n#endif\n'
 s=s[:b+1]+prefix+' const ScopedNoFlushDenormals proof_environment;'+s[b+1:]
p.write_text(s)
labels=json.loads((E/'labels.json').read_text());assert len(labels)==31;labels+=['ftz_daz_entries'];(E/'labels.json').write_text(json.dumps(labels,indent=2))
commands=json.loads((E/'commands.json').read_text())
for i,cmd in enumerate([commands[1],commands[-1]]):
 print('FP BUILD',i,flush=True)
 with (E/f'fp-build-{i}.log').open('w') as out:subprocess.run(cmd,cwd=R if i==0 else R/'build-point-selector',stdout=out,stderr=subprocess.STDOUT,check=True)
