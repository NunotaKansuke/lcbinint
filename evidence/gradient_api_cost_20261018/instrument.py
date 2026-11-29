from pathlib import Path
import shutil
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
S=R/'src/lcbinint/magnification';T=O/'instrumented/lcbinint/magnification';T.mkdir(parents=True,exist_ok=True)
shutil.copytree(S/'algebraic_boundary',T/'algebraic_boundary',dirs_exist_ok=True)
shutil.copyfile(S/'finite_source_magnifier.cpp',T/'finite_source_magnifier.cpp')
# Profiling-only copies: no edits to library sources or normal builds.
(O/'meter.hpp').write_text('''#pragma once
#include <array>
#include <chrono>
namespace meter {
inline thread_local std::array<double,12> ms{};
inline thread_local std::array<int,12> calls{},depth{};
struct Scope {int i; std::chrono::steady_clock::time_point start;
 Scope(int id):i(id),start(std::chrono::steady_clock::now()){++depth[i];}
 ~Scope(){if(--depth[i]==0){ms[i]+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();++calls[i];}}};
template<class F> auto measure(int i,F&& f){Scope s(i);return f();}
inline void reset(){ms.fill(0);calls.fill(0);}
}
''')
def wrap(s,needle,idx):
 start=0
 while True:
  a=s.find(needle,start)
  if a<0:break
  b=s.index('(',a);level=1;j=b+1
  while level:
   if s[j]=='(':level+=1
   elif s[j]==')':level-=1
   j+=1
  call=s[a:j];rep=f'meter::measure({idx},[&](){{return {call};}})'
  s=s[:a]+rep+s[j:];start=a+len(rep)
 return s
p=T/'finite_source_magnifier.cpp';s=p.read_text()
for name,i in [('algebraic_boundary::make_caustic_aware_binary_seeds(',2),('algebraic_boundary::source_disk_detail::evaluate(',3),('algebraic_boundary::epoch_fused_gradient(',5),('algebraic_boundary::epoch_seeded_radial_frontier_value(',6),('autodiff::algebraic_boundary_multipole_jacobian(',7)]:s=wrap(s,name,i)
for name,i in [('FiniteSourceMagnifier::algebraic_boundary_binary_jacobian(',0),('FiniteSourceMagnifier::binary_mag(',1)]:
 a=s.index(name);b=s.index('{',a);s=s[:b+1]+f'\n meter::Scope prof_scope({i});'+s[b+1:]
p.write_text('#include "meter.hpp"\n'+s)
p=T/'algebraic_boundary/source_disk_gradient.hpp';s=wrap(p.read_text(),'magnification::detail::build_binary_caustic_enclosure(',4);p.write_text('#include "meter.hpp"\n'+s)
p=T/'algebraic_boundary/fused_gradient.cpp';s=p.read_text()
for name,i in [('kernel::epoch_seeded_radial_frontier(',8),('kernel::geometry_experiment::known_upper_edge_pairs(',9),('kernel::epoch_adaptive(',10)]:s=wrap(s,name,i)
p.write_text('#include "meter.hpp"\n'+s)
p=T/'algebraic_boundary/tangent/fused_gaussian.hpp';s=p.read_text();a=s.index('inline AdaptiveResult gaussian_replay(');b=s.index('{',a);s=s[:b+1]+'meter::Scope prof_scope(11);'+s[b+1:];p.write_text('#include "meter.hpp"\n'+s)
print('Instrumented copies prepared')
