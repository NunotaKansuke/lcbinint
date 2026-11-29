#include "lcbinint/magnification/algebraic_boundary/triple/projected_radial_events.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "source_box.hpp"
#include "physical_box.hpp"
#include <iostream>
#include <iomanip>
#include <chrono>
namespace tr=lcbinint::algebraic_boundary::triple;
namespace ex=tr::source_box_experiment;
using Clock=std::chrono::steady_clock;
volatile double sink;
struct Stats {int nodes=0,empty=0,simple=0,unresolved=0;double empty_fraction=0;};
void walk(ex::Coefficients b,int depth,Stats& s) {
 if(s.nodes>=256){++s.unresolved;return;}
 ++s.nodes;
 if(ex::excludes(b)){++s.empty;s.empty_fraction+=std::ldexp(1.,-depth);return;}
 if(depth>=6 && tr::projected_event_detail::variations(b)==1 && b.front().sign()!=0 && b.back().sign()!=0){++s.simple;return;}
 if(depth==12 || s.nodes>=256){++s.unresolved;return;}
 auto h=ex::split(b);walk(h.first,depth+1,s);walk(h.second,depth+1,s);
}
int main(){std::cout<<std::setprecision(17);std::string name;int parity=0,checks=0;
 while(std::cin>>name){double x,y,rho;std::array<tr::Complex,3> lenses;std::array<double,3> m;std::cin>>x>>y>>rho;for(int j=0;j<3;++j){double a,b;std::cin>>a>>b>>m[j];lenses[j]={a,b};}
 auto p=tr::primary_frame(lenses,{x,y},rho,m[1],m[2]).geometry;tr::RadialEventPlan domain;if(!tr::event_detail::radial_domain(p,domain))return 2;
 const double lo=std::max(0.,domain.rmin*domain.rmin*.9),hi=domain.rmax*domain.rmax*1.1;
 auto base=tr::resultant_detail::support_raw(p,lo,hi),same=ex::support_raw(p,lo,hi);
 for(int j=0;j<29;++j){if(base[j].value!=same[j].value || base[j].error!=same[j].error)return 3;++parity;}
 for(double relative:{0.,.001,.01}){
 struct Cell {double a,b,c,d;int depth;bool chart;};
 std::vector<Cell> pending{{domain.rmin,domain.rmax,-1,1,0,false},{domain.rmin,domain.rmax,-1,1,0,true}};
 int nodes=0,empty=0,unresolved=0;double excluded=0,unresolved_area=0;
 auto start=Clock::now();
 while(!pending.empty()){
 auto c=pending.back();pending.pop_back();double area=(c.b-c.a)/(domain.rmax-domain.rmin)*(c.d-c.c)/4;
 if(nodes>=16384){++unresolved;unresolved_area+=area;continue;}
 ++nodes;using I=tr::surface_detail::I;
 auto delta=I(-rho*relative,rho*relative);
 tr::physical_box_experiment::Ray<I> ray(I(c.a,c.b),p,delta);
 auto f=ray.angular(I(c.c,c.d),c.chart);
 if(f && (std::abs(f->v.sign())==1 || std::abs(f->t.sign())==1)){++empty;excluded+=area;continue;}
 if(c.depth==24){++unresolved;unresolved_area+=area;continue;}
 if(c.depth%2==0){double m=c.a+(c.b-c.a)*.5;pending.push_back({m,c.b,c.c,c.d,c.depth+1,c.chart});pending.push_back({c.a,m,c.c,c.d,c.depth+1,c.chart});}
 else {double m=c.c+(c.d-c.c)*.5;pending.push_back({c.a,c.b,m,c.d,c.depth+1,c.chart});pending.push_back({c.a,c.b,c.c,m,c.depth+1,c.chart});}
 }
 double ms=std::chrono::duration<double>(Clock::now()-start).count()*1000;
 if(std::abs(excluded+unresolved_area-1)>1e-10)return 5;
 std::cout<<"{\"case\":\""<<name<<"\",\"mode\":\"physical\",\"relative_halfwidth\":"<<relative<<",\"nodes\":"<<nodes<<",\"excluded_fraction\":"<<excluded<<",\"unresolved_cells\":"<<unresolved<<",\"build_ms\":"<<ms<<"}\n";
 }
 for(double relative:{0.,.0001,.001,.01}){
 int empty=0;auto start=Clock::now();
 for(int cell=0;cell<64;++cell){double a=lo+(hi-lo)*cell/64,b=lo+(hi-lo)*(cell+1)/64;
 auto c=ex::bernstein(p,a,b,rho*relative);if(ex::excludes(c))++empty;}
 double ms=std::chrono::duration<double>(Clock::now()-start).count()*1000;
 std::cout<<"{\"case\":\""<<name<<"\",\"mode\":\"local\",\"relative_halfwidth\":"<<relative<<",\"empty_cells\":"<<empty<<",\"cells\":64,\"build_ms\":"<<ms<<"}\n";
 }
 for(double relative:{0.,1e-10,1e-8,1e-6,1e-4,.001,.01,.05}){
 const double delta=rho*relative;auto b=ex::bernstein(p,lo,hi,delta);Stats s;walk(b,0,s);
 for(int ix=-1;ix<=1;++ix)for(int iy=-1;iy<=1;++iy){auto q=p;q.X+=ix*delta*.5;q.Y+=iy*delta*.5;auto sample=ex::support_raw(q,lo,hi);auto enclosure=ex::support_raw(p,lo,hi,delta);
 for(int j=0;j<29;++j){auto bound=enclosure[j].interval();double centre=double(sample[j].value);if(!(centre>=bound.lo && centre<=bound.hi))return 4;++checks;}}
 auto start=Clock::now();for(int k=0;k<64;++k){auto c=ex::bernstein(p,lo,hi,delta);sink=c[k%29].lo;}double us=std::chrono::duration<double>(Clock::now()-start).count()*1e6/64;
 std::cout<<"{\"case\":\""<<name<<"\",\"relative_halfwidth\":"<<relative<<",\"nodes\":"<<s.nodes<<",\"empty_cells\":"<<s.empty<<",\"simple_cells\":"<<s.simple<<",\"unresolved_cells\":"<<s.unresolved<<",\"empty_fraction\":"<<s.empty_fraction<<",\"coefficient_us\":"<<us<<"}\n";
 }
 }
 std::cerr<<"zero-width coefficient parity "<<parity<<"; sampled centre enclosure checks "<<checks<<"\n";
}
