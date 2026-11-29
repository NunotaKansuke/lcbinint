#include "lcbinint/magnification/binary_local_seeds.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <chrono>
using namespace lcbinint;
int main(){std::ifstream f("evidence/source_root_clearance_20261020/seed-geometry-baseline.csv");std::string line;std::getline(f,line);int total=0,ok=0;long nodes=0,seeds=0;double seconds=0;while(std::getline(f,line)){for(char& c:line)if(c==',')c=' ';std::istringstream row(line);int index;double s,q,x,y;row>>index>>s>>q>>x>>y;auto start=std::chrono::steady_clock::now();auto r=magnification::detail::binary_local_image_seeds(s,q,{x,y},.0012494568390355699);seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();++total;ok+=r.completed;nodes+=r.nodes;seeds+=r.seeds.size();std::cout<<index<<','<<r.completed<<','<<r.nodes<<','<<r.seeds.size()<<'\n';}std::cerr<<"total="<<total<<" completed="<<ok<<" nodes="<<nodes<<" seeds="<<seeds<<" seconds="<<seconds<<'\n';}
