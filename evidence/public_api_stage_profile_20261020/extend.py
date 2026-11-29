from pathlib import Path
E=Path('evidence/public_api_stage_profile_20261020');s=(E/'setup.py').read_text()
s=s.replace("'point_impl']","'point_impl','safety_evaluation','topology_clearance','disk_clearance','hex_value','cold_roots','warm_predict','warm_polish','warm_validate']")
s=s.replace('inline std::atomic<int> enabled{0};','inline std::atomic<int> enabled{0};\ninline std::atomic<int> root_policy{0};')
s=s.replace('extern "C" {','extern "C" {\n__attribute__((visibility("default"))) void stage_root_policy(int value){meter::root_policy=value;}')
extra='''
entry(f,'PointSourceSafetyEvaluation evaluate_point_source_safety(',18)
entry(f,'FiniteSourceMagnifier::binary_point_topology_clearance(',19)
entry('binary_caustic_tree.hpp','inline double binary_caustic_disk_clearance(',20)
entry(f,'HexResult hexadecapole_binary(',21)
entry('algebraic_boundary/tangent/adaptive_epoch.hpp','inline AdaptiveResult flux_adaptive_integrate(',16)
entry('algebraic_boundary/adaptive_epoch.hpp','inline AdaptiveResult flux_adaptive_integrate(',15)
p=T/'point_source_magnifier.cpp';z=p.read_text();a=z.index('PointSourceResult PointSourceMagnifier::binary_mag0_impl(');b=z.index('void PointSourceMagnifier::binary_mag0_batch(',a);part=z[a:b]
part=part.replace('use_root_cache &&\\n        root_cache_valid_;','use_root_cache &&\\n        root_cache_valid_ && meter::root_policy.load(std::memory_order_relaxed)==0;')
z=z[:a]+part+z[b:];p.write_text(z)
for name,i in [('cmplx_roots_gen(',22),('apply_binary_image_predictor(',23),('polish_binary_root_set(',24),('polynomial_roots_are_usable(',25)]:
 # Wrap call sites only inside the binary_mag0 implementation, not definitions.
 p=T/'point_source_magnifier.cpp';z=p.read_text();a=z.index('PointSourceResult PointSourceMagnifier::binary_mag0_impl(');b=z.index('void PointSourceMagnifier::binary_mag0_batch(',a);part=z[a:b];pos=0
 while (start:=part.find(name,pos))>=0:
  begin=part.index('(',start);depth=1;j=begin+1
  while depth:depth+=(part[j]=='(')-(part[j]==')');j+=1
  replacement=f'meter::measure({i},[&](){{return {part[start:j]};}})';part=part[:start]+replacement+part[j:];pos=start+len(replacement)
 p.write_text(z[:a]+part+z[b:])
'''
s=s.replace("files=list(R.glob",extra+"\nfiles=list(R.glob")
(E/'setup-detailed.py').write_text(s)
for name in ['profile-rows.json','profile-outputs.npz','profile-metadata.json','profile.log','labels.json']:
 import shutil
 shutil.copyfile(E/name,E/('coarse-'+name))
