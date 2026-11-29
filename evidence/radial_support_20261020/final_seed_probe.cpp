#include "lcbinint/magnification/algebraic_boundary/radial_support_seeds.hpp"
#include "lcbinint/magnification/algebraic_boundary/lens_frame.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <chrono>
using namespace lcbinint;using namespace lcbinint::algebraic_boundary;
int main(){std::ifstream f("evidence/source_root_clearance_20261020/seed-geometry-baseline.csv");std::string line;std::getline(f,line);int n=0,cert=0;double seconds=0;while(std::getline(f,line)){for(char& c:line)if(c==',')c=' ';std::istringstream in(line);int index;double s,q,x,y;in>>index>>s>>q>>x>>y;auto pf=PrimaryFrame::from({x,y,.0012494568390355699,q,s,true});double W=std::hypot(pf.X,pf.Y)+pf.rho;double rmax=.5*(s+W+std::hypot(s-W,2.))+1e-12;auto start=std::chrono::steady_clock::now();auto result=lcbinint::algebraic_boundary::exact_support_detail::seeds(pf);double t=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();seconds+=t;++n;cert+=result.completed;std::cout<<index<<','<<result.completed<<','<<result.bands<<','<<result.seeds.size()<<','<<t<<'\n';}std::cerr<<"n="<<n<<" certified="<<cert<<" seconds="<<seconds<<'\n';}
