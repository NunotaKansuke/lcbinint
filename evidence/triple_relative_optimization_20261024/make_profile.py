from pathlib import Path
import shutil
P=Path(__file__).resolve().parent
root=P.parents[1]/'src/lcbinint/magnification/algebraic_boundary'
dst=P/'timed-include';dst.mkdir(exist_ok=True)
if (dst/'triple').exists():shutil.rmtree(dst/'triple')
shutil.copytree(root/'triple',dst/'triple')
for f in root.iterdir():
 if f.name=='triple':continue
 q=dst/f.name
 if not q.exists():q.symlink_to(f.resolve(),target_is_directory=f.is_dir())
f=dst/'triple/radial_events.hpp';s=f.read_text().replace('#include <map>','#include <map>\n#include <chrono>')
s=s.replace('    double rmin=0,rmax=0;','    double rmin=0,rmax=0;\n    std::array<double,8> profile{};')
needle='''    using namespace event_detail;
    RadialEventPlan out;p.validate();'''
rep='''    using namespace event_detail;
    RadialEventPlan out;p.validate();
    using Clock=std::chrono::steady_clock;
    auto timed=[&](int index,auto fn) {auto start=Clock::now();auto v=fn();out.profile[index]+=std::chrono::duration<double>(Clock::now()-start).count();return v;};
    struct Timer {double& total;Clock::time_point start=Clock::now();~Timer(){total+=std::chrono::duration<double>(Clock::now()-start).count();}};''';assert needle in s;s=s.replace(needle,rep)
s=s.replace('''    if(flux_tolerance>0) {
        std::vector<Complex> starts;''','''    if(flux_tolerance>0) {
        Timer timer{out.profile[5]};
        std::vector<Complex> starts;''')
s=s.replace('const auto radial_base=surface_detail::radial_base(out.rmin,out.rmax,p);','const auto radial_base=timed(7,[&]{return surface_detail::radial_base(out.rmin,out.rmax,p);});')
s=s.replace('if(physical_exclusion(box,p))continue;','if(timed(2,[&]{return physical_exclusion(box,p);}))continue;')
s=s.replace('auto proof=prove_surface(box,node.polynomial,p);','auto proof=timed(0,[&]{return prove_surface(box,node.polynomial,p);});')
s=s.replace('auto local=prove_physical(box,p);','auto local=timed(1,[&]{return prove_physical(box,p);});')
s=s.replace('proof=prove_quad(box,p,&quad_cache);','proof=timed(3,[&]{return prove_quad(box,p,&quad_cache);});')
s=s.replace('auto q=prove_quad(enlarged,p,&quad_cache);','auto q=timed(3,[&]{return prove_quad(enlarged,p,&quad_cache);});')
s=s.replace('auto final=prove_quad(tiny,p,&quad_cache);','auto final=timed(3,[&]{return prove_quad(tiny,p,&quad_cache);});')
s=s.replace('''        if(proof.kind==2) {
            const Box enclosure''','''        if(proof.kind==2) {
            Timer timer{out.profile[6]};
            const Box enclosure''')
# Calls with multiline arguments: wrap by locating balanced parentheses.
for token in ('surface_detail::restrict(', 'surface_detail::split('):
 pos=0
 while True:
  a=s.find(token,pos)
  if a<0:break
  b=a+len(token);depth=1
  while depth:
   if s[b]=='(':depth+=1
   elif s[b]==')':depth-=1
   b+=1
  call=s[a:b];rep='timed(4,[&]{return '+call+';})';s=s[:a]+rep+s[b:];pos=a+len(rep)
f.write_text(s)
s=(P/'point.cpp').read_text().replace('lcbinint/magnification/algebraic_boundary/triple/','triple/')
s=s.replace('size_t continued=0,global=0;','size_t continued=0,global=0;std::array<double,8> profile{};').replace('global=r.global_radii;','global=r.global_radii;profile=r.support.profile;')
s=s.replace('<<global<<"}"','<<global<<",\\\"profile\\\":[";for(int k=0;k<8;++k){if(k)std::cout<<",";std::cout<<profile[k];}std::cout<<"]}"')
(P/'timed-point.cpp').write_text(s)
