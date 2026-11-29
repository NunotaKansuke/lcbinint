from pathlib import Path
import shutil,json,shlex,subprocess
R=Path.cwd();B=R/'evidence/public_api_stage_profile_20261020';E=R/'evidence/local_root_reuse_20261020/tree-profile';E.mkdir(exist_ok=True)
shutil.copytree(B/'instrumented',E/'instrumented',dirs_exist_ok=True)
shutil.copyfile(B/'meter.hpp',E/'meter.hpp')
labels=json.loads((B/'labels.json').read_text())+['moving_tree','exact_tree','tree_generation_updates','moving_phase_cover','exact_phase_cover'];(E/'labels.json').write_text(json.dumps(labels,indent=2))
p=E/'instrumented/lcbinint/magnification/binary_caustic_tree.hpp';s=p.read_text();a=s.index('    double clearance(double separation,double q,');b=s.index('{',a);s=s[:b+1]+'\n        meter::Scope tree_scope(width==0.0?27:26);'+s[b+1:]
s=s.replace('            if(++generation_==0)', '            if(meter::enabled.load(std::memory_order_relaxed)>0) meter::calls[28].fetch_add(1,std::memory_order_relaxed);\n            if(++generation_==0)')
a=s.index('cover_binary_caustic_phase(');b=s.index('(',a);d=1;j=b+1
while d:d+=(s[j]=='(')-(s[j]==')');j+=1
s=s[:a]+'meter::measure(width_==0.0?30:29,[&](){return '+s[a:j]+';})'+s[j:];p.write_text(s)
(E/'package/lcbinint').mkdir(parents=True,exist_ok=True)
for name in ['lcbinint','lcbinint_jax']:shutil.copytree(B/'package'/name,E/'package'/name,dirs_exist_ok=True)
args=['c++','-O3','-DNDEBUG','-std=gnu++17','-fPIC','-fext-numeric-literals','-I'+str(E/'instrumented'),'-I'+str(E),'-Iinclude','-Isrc','-Ithird_party/skowron_gould','-isystem','/home/nunota/.miniconda3/envs/myenv/include','-c',str(E/'instrumented/lcbinint/magnification/finite_source_magnifier.cpp'),'-o',str(E/'finite.o')]
link=shlex.split((R/'build-point-selector/CMakeFiles/lcbinint_python.dir/link.txt').read_text());i=link.index('-o')+1;link[i]=str(E/'package/lcbinint'/Path(link[i]).name);i=link.index('liblcbinint_lightcurve.a');link[i:i]=[str(E/'finite.o')]+[str(B/(n+'.o')) for n in ['fused','point','exports']]
(E/'commands.json').write_text(json.dumps([args,link],indent=2))
s=(B/'run-detailed.py').read_text().replace('evidence/public_api_stage_profile_20261020','evidence/local_root_reuse_20261020/tree-profile').replace("for orbit in ['static','kepler']:","for orbit in ['kepler']:")
(E/'run.py').write_text(s)
for k,cmd in enumerate([args,link]):
 print('TREE BUILD',k,flush=True)
 with (E/f'build-{k}.log').open('w') as f:subprocess.run(cmd,cwd=R if k==0 else R/'build-point-selector',stdout=f,stderr=subprocess.STDOUT,check=True)
print('TREE BUILD COMPLETE',flush=True)
