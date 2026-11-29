#include "lcbinint/magnification/algebraic_boundary/exact_radial_support.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
using namespace lcbinint::algebraic_boundary;
namespace exact=lcbinint::algebraic_boundary::exact_support_detail;
void dump(const LensParams& p){auto result=exact::isolate(PrimaryFrame::from(p));std::cout<<result.completed<<' '<<result.boxes.size();for(const auto&b:result.boxes)std::cout<<' '<<std::hexfloat<<b.lo<<' '<<b.hi<<' '<<(b.b[0]>0?1:b.b[0]<0?-1:0)<<' '<<(b.b[14]>0?1:b.b[14]<0?-1:0);std::cout<<'\n';}
int main(){std::ifstream f("evidence/source_root_clearance_20261020/seed-geometry-baseline.csv");std::string line;std::getline(f,line);while(std::getline(f,line)){for(char&c:line)if(c==',')c=' ';std::istringstream in(line);int index;double s,q,x,y;in>>index>>s>>q>>x>>y;dump({x,y,.0012494568390355699,q,s,true});}for(double s:{.3,1.,1.7,3.})for(double q:{1e-4,.1,1.,10.})for(double rho:{1e-5,.01,.3})for(auto xy:{std::array<double,2>{0.,0.},std::array<double,2>{.2,.03},std::array<double,2>{2.,.7}})dump({xy[0],xy[1],rho,q,s,true});}
