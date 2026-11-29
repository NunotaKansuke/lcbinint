#include "lcbinint/magnification/algebraic_boundary/radial_support_plan.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
using namespace lcbinint::algebraic_boundary;
namespace exact=lcbinint::algebraic_boundary::exact_support_detail;
int completed=0,refused=0,cells=0;
bool check(const LensParams& p){
 const auto pf=PrimaryFrame::from(p);const auto plan=exact::radial_plan(pf);
 if(!plan.completed){++refused;return true;}++completed;
 for(std::size_t i=0;i<plan.radii.size();++i){
  auto pc=exact::angular_coefficients(plan.radii[i],pf);
  auto direct=exact::angular_roots(pc);
  auto reciprocal=exact::angular_roots({pc[4],-pc[3],pc[2],-pc[1],pc[0]});
  if(!direct.completed||!reciprocal.completed)return false;
  int count=direct.boxes.size()+reciprocal.boxes.size();
  for(double t:{-1.,1.}){exact::Dyadic value=pc[4];for(int k=3;k>=0;--k)value=value*exact::Dyadic(t)+pc[k];if(value.n==0)--count;}
  if(count!=std::max(0,plan.crossings[i])){std::cerr<<"count mismatch "<<i<<' '<<count<<' '<<plan.crossings[i]<<'\n';return false;}++cells;
 }
 return true;
}
int main(){
 std::ifstream f("evidence/source_root_clearance_20261020/seed-geometry-baseline.csv");std::string line;std::getline(f,line);
 while(std::getline(f,line)){for(char& c:line)if(c==',')c=' ';std::istringstream in(line);int index;double s,q,x,y;in>>index>>s>>q>>x>>y;if(!check({x,y,.0012494568390355699,q,s,true}))return 1;}
 for(double s:{.3,1.,1.7,3.})for(double q:{1e-4,.1,1.,10.})for(double rho:{1e-5,.01,.3})for(auto xy:{std::array<double,2>{0.,0.},std::array<double,2>{.2,.03},std::array<double,2>{2.,.7}})if(!check({xy[0],xy[1],rho,q,s,true}))return 2;
 if(exact::radial_plan(PrimaryFrame{1.,.5,0.,0.,0.}).completed)return 3;
 std::cout<<"completed="<<completed<<" refused="<<refused<<" exact angular count cells="<<cells<<'\n';
 return completed?0:4;
}
