#include "lcbinint/magnification/algebraic_boundary/radial_events.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <chrono>
using namespace lcbinint;using namespace lcbinint::algebraic_boundary;
int main(){std::ifstream f("evidence/source_root_clearance_20261020/seed-geometry-baseline.csv");std::string line;std::getline(f,line);int n=0;double seconds=0;std::vector<Cplx<__float128>> old;
while(std::getline(f,line)){for(char&c:line)if(c==',')c=' ';std::istringstream in(line);int index;double s,q,x,y;in>>index>>s>>q>>x>>y;auto pf=PrimaryFrame::from({x,y,.0012494568390355699,q,s,true});double rmax;std::vector<Cplx<__float128>> next;auto start=std::chrono::steady_clock::now();auto events=radial_events(pf,&rmax,1e-7,old.empty()?nullptr:&old,&next);double t=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();old=std::move(next);seconds+=t;++n;std::cout<<index<<','<<events.size()<<','<<t<<'\n';}std::cerr<<"n="<<n<<" seconds="<<seconds<<'\n';}
