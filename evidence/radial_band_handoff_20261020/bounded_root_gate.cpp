#include "lcbinint/magnification/algebraic_boundary/bounded_radial_roots.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
using namespace lcbinint::algebraic_boundary;
namespace exact=lcbinint::algebraic_boundary::exact_support_detail;
namespace bounded=exact::bounded_detail;
int cases=0,fast=0,fallback=0,refused=0;
bool check(const LensParams& p){auto pf=PrimaryFrame::from(p);auto a=exact::isolate(pf);auto b=exact::radial_support_roots(pf);++cases;fast+=b.used_bounded;fallback+=!b.used_bounded;
 if(a.completed!=b.completed)return false;if(!a.completed){++refused;return true;}if(a.boxes.size()!=b.boxes.size())return false;
 for(std::size_t i=0;i<a.boxes.size();++i){auto&x=a.boxes[i];auto&y=b.boxes[i];if(x.lo!=y.lo||x.hi!=y.hi||y.lower_sign!=(x.b[0]>0?1:x.b[0]<0?-1:0)||y.upper_sign!=(x.b[14]>0?1:x.b[14]<0?-1:0))return false;}return true;}
int main(){
 for(int n=-101;n<=101;++n)for(int bits=0;bits<=14;++bits)if(bounded::floor_div(bounded::Coefficient(n),bits)!=static_cast<long long>(std::floor(std::ldexp(double(n),-bits))))return 1;
 for(unsigned error:{0u,3u,1000u}){
  bounded::CoefficientBox box;box.hi=1;box.error=error;exact::Box lo,hi;lo.hi=hi.hi=1;
  for(int i=0;i<15;++i){box.b[i]=(bounded::Coefficient(1)<<190)+(17*i-143);if(i%2)box.b[i]=-box.b[i];lo.b[i]=exact::Integer(box.b[i])-error;hi.b[i]=exact::Integer(box.b[i])+error;}
  exact::Integer scale=1;
  for(int depth=0;depth<12;++depth){auto a=bounded::split(box);auto b=exact::split(lo);auto c=exact::split(hi);box=depth%2?std::move(a.first):std::move(a.second);lo=depth%2?std::move(b.first):std::move(b.second);hi=depth%2?std::move(c.first):std::move(c.second);scale*=16384;
   for(int i=0;i<15;++i){const exact::Integer center(box.b[i]);if((center-box.error)*scale>lo.b[i]||(center+box.error)*scale<hi.b[i])return 2;}
  }
 }
 exact::Box uncertain;uncertain.hi=1;for(auto&b:uncertain.b)b=exact::Integer(1)<<200;uncertain.b[0]=1;if(bounded::isolate_box(uncertain,32).completed)return 3;
 std::ifstream f("evidence/source_root_clearance_20261020/seed-geometry-baseline.csv");std::string line;std::getline(f,line);while(std::getline(f,line)){for(char& c:line)if(c==',')c=' ';std::istringstream in(line);int index;double s,q,x,y;in>>index>>s>>q>>x>>y;if(!check({x,y,.0012494568390355699,q,s,true}))return 4;}
 for(double s:{.3,1.,1.7,3.})for(double q:{1e-4,.1,1.,10.})for(double rho:{1e-5,.01,.3})for(auto xy:{std::array<double,2>{0.,0.},std::array<double,2>{.2,.03},std::array<double,2>{2.,.7}})if(!check({xy[0],xy[1],rho,q,s,true}))return 5;
 std::cout<<"arithmetic enclosure passed; cases="<<cases<<" bounded="<<fast<<" exact_fallback="<<fallback<<" unresolved="<<refused<<"; all root boxes and endpoint signs identical\n";
}
