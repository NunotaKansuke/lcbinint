from pathlib import Path
import shutil,json,hashlib,subprocess,shlex
R=Path.cwd();E=R/'evidence/public_api_stage_profile_20261020';S=R/'src/lcbinint/magnification';T=E/'instrumented/lcbinint/magnification';T.mkdir(parents=True,exist_ok=True)
shutil.copytree(S,T,dirs_exist_ok=True)
labels=['finite_selector','local_jacobian_driver','deep_driver','support_seeds','smooth_disk','radial_value','radial_gradient','gradient_replay','point_safety','point_images','point_jacobian','multipole_jacobian','radial_plan','local_seeds','exact_seeds','value_quadrature','gradient_quadrature','point_impl','safety_evaluation','topology_clearance','disk_clearance','hex_value','cold_roots','warm_predict','warm_polish','warm_validate']
(E/'labels.json').write_text(json.dumps(labels,indent=2))
(E/'meter.hpp').write_text('''#pragma once
#include <atomic>
#include <chrono>
#include <array>
namespace meter {
inline std::atomic<int> enabled{0};
inline std::atomic<int> root_policy{0};
inline std::array<std::atomic<long long>,32> ns{},calls{};
struct Frame {int id; long long child=0; Frame*parent;};
inline thread_local Frame*current=nullptr;
struct Scope {
 bool on; Frame frame; std::chrono::steady_clock::time_point start;
 Scope(int id,int level=1):on(enabled.load(std::memory_order_relaxed)>=level),frame{id,0,current}{if(on){start=std::chrono::steady_clock::now();current=&frame;}}
 ~Scope(){if(on){auto dt=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();ns[frame.id].fetch_add(dt-frame.child,std::memory_order_relaxed);calls[frame.id].fetch_add(1,std::memory_order_relaxed);current=frame.parent;if(current)current->child+=dt;}}
};
template<class F>auto measure(int id,F&&f){Scope s(id);return f();}
}
''')
(E/'exports.cpp').write_text('''#include "meter.hpp"
extern "C" {
__attribute__((visibility("default"))) void stage_root_policy(int value){meter::root_policy=value;}
__attribute__((visibility("default"))) void stage_reset(int level){meter::enabled=0;for(int i=0;i<32;++i){meter::ns[i]=0;meter::calls[i]=0;}meter::enabled=level;}
__attribute__((visibility("default"))) long long stage_ns(int i){return meter::ns[i];}
__attribute__((visibility("default"))) long long stage_calls(int i){return meter::calls[i];}
}
''')
def entry(rel,needle,idx,level=1):
 p=T/rel;s=p.read_text();a=s.index(needle);b=s.index('{',a);s=s[:b+1]+f'\n meter::Scope stage_scope_{idx}({idx},{level});'+s[b+1:];p.write_text(s if '#include "meter.hpp"' in s else '#include "meter.hpp"\n'+s)
def wrap(rel,needle,idx):
 p=T/rel;s=p.read_text();pos=0;n=0
 while (a:=s.find(needle,pos))>=0:
  b=s.index('(',a);depth=1;j=b+1
  while depth:
   depth+=(s[j]=='(')-(s[j]==')');j+=1
  z=f'meter::measure({idx},[&](){{return {s[a:j]};}})';s=s[:a]+z+s[j:];pos=a+len(z);n+=1
 assert n,(rel,needle)
 p.write_text(s if '#include "meter.hpp"' in s else '#include "meter.hpp"\n'+s)
f='finite_source_magnifier.cpp'
for name,i in [('FiniteSourceMagnifier::binary_mag(',0),('FiniteSourceMagnifier::algebraic_boundary_binary_jacobian(',1),('FiniteSourceMagnifier::algebraic_boundary_deep_solve(',2)]:entry(f,name,i)
for name,i in [('algebraic_boundary::make_caustic_aware_binary_seeds(',3),('algebraic_boundary::source_disk_detail::evaluate(',4),('algebraic_boundary::epoch_seeded_radial_frontier_value(',5),('algebraic_boundary::epoch_fused_gradient(',6),('autodiff::algebraic_boundary_point_jacobian(',10),('autodiff::algebraic_boundary_multipole_jacobian(',11)]:wrap(f,name,i)
entry('algebraic_boundary/tangent/fused_gaussian.hpp','inline AdaptiveResult gaussian_replay(',7)
for name,i in [('PointSourceMagnifier::binary_safety_diagnostic_cached(',8),('PointSourceMagnifier::binary_images(',9),('PointSourceMagnifier::binary_mag0_impl(',17)]:entry('point_source_magnifier.cpp',name,i,2)
for name,i in [('exact_support_detail::radial_plan(',12),('magnification::detail::binary_local_image_seeds(',13),('exact_support_detail::seeds(',14)]:wrap('algebraic_boundary/seeded_radial_frontier_value.hpp',name,i)
wrap('algebraic_boundary/seeded_radial_frontier.hpp','flux_adaptive_integrate(',15)
wrap('algebraic_boundary/tangent/seeded_radial_frontier.hpp','flux_adaptive_integrate(',16)

entry(f,'PointSourceSafetyEvaluation evaluate_point_source_safety(',18)
entry(f,'FiniteSourceMagnifier::binary_point_topology_clearance(',19)
entry('binary_caustic_tree.hpp','inline double binary_caustic_disk_clearance(',20)
entry(f,'HexResult hexadecapole_binary(',21)
entry('algebraic_boundary/tangent/adaptive_epoch.hpp','inline AdaptiveResult flux_adaptive_integrate(',16)
entry('algebraic_boundary/adaptive_epoch.hpp','inline AdaptiveResult flux_adaptive_integrate(',15)
p=T/'point_source_magnifier.cpp';z=p.read_text();a=z.index('PointSourceResult PointSourceMagnifier::binary_mag0_impl(');b=z.index('void PointSourceMagnifier::binary_mag0_batch(',a);part=z[a:b]
part=part.replace('use_root_cache &&\n        root_cache_valid_;','use_root_cache &&\n        root_cache_valid_ && meter::root_policy.load(std::memory_order_relaxed)==0;')
z=z[:a]+part+z[b:];p.write_text(z)
for name,i in [('cmplx_roots_gen(',22),('apply_binary_image_predictor(',23),('polish_binary_root_set(',24),('polynomial_roots_are_usable(',25)]:
 # Wrap call sites only inside the binary_mag0 implementation, not definitions.
 p=T/'point_source_magnifier.cpp';z=p.read_text();a=z.index('PointSourceResult PointSourceMagnifier::binary_mag0_impl(');b=z.index('void PointSourceMagnifier::binary_mag0_batch(',a);part=z[a:b];pos=0
 while (start:=part.find(name,pos))>=0:
  begin=part.index('(',start);depth=1;j=begin+1
  while depth:depth+=(part[j]=='(')-(part[j]==')');j+=1
  replacement=f'meter::measure({i},[&](){{return {part[start:j]};}})';part=part[:start]+replacement+part[j:];pos=start+len(replacement)
 p.write_text(z[:a]+part+z[b:])

files=list(R.glob('src/**/*.cpp'))+list(R.glob('src/**/*.hpp'))+list(R.glob('python/**/*.py'))
(E/'source-hashes.json').write_text(json.dumps({str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
package=E/'package';package.mkdir(exist_ok=True)
for name in ['lcbinint','lcbinint_jax']:shutil.copytree(R/'build-point-selector'/name,package/name,dirs_exist_ok=True)
args=['c++','-O3','-DNDEBUG','-std=gnu++17','-fPIC','-fext-numeric-literals','-I'+str(E/'instrumented'),'-I'+str(E),'-Iinclude','-Isrc','-Ithird_party/skowron_gould','-isystem','/home/nunota/.miniconda3/envs/myenv/include']
commands=[]
for name,src in [('finite',T/f),('fused',T/'algebraic_boundary/fused_gradient.cpp'),('point',T/'point_source_magnifier.cpp'),('exports',E/'exports.cpp')]:
 cmd=args+['-c',str(src),'-o',str(E/(name+'.o'))];commands.append(cmd)
link=shlex.split((R/'build-point-selector/CMakeFiles/lcbinint_python.dir/link.txt').read_text());out=link.index('-o')+1;link[out]=str(package/'lcbinint'/Path(link[out]).name);i=next(i for i,a in enumerate(link) if a=='liblcbinint_lightcurve.a');link[i:i]=[str(E/(n+'.o')) for n in ['finite','fused','point','exports']]
commands.append(link)
(E/'commands.json').write_text(json.dumps(commands,indent=2))
for i,cmd in enumerate(commands):
 print('BUILD',i,flush=True)
 with (E/f'build-{i}.log').open('w') as out:subprocess.run(cmd,cwd=R if i<4 else R/'build-point-selector',stdout=out,stderr=subprocess.STDOUT,check=True)
print('COMPLETE',flush=True)
