#include "lcbinint/magnification/point_source_magnifier.hpp"
#include <fstream>
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <iomanip>
using namespace lcbinint::magnification;
int main(int argc,char**argv){
 std::ifstream in(argv[1]);double s,q;in>>s>>q;std::vector<lcbinint::SourcePosition> sources;double x,y;
 while(in>>x>>y)sources.push_back({x,y});
 volatile double sink=0.;
 for(int mode=0;mode<4;++mode){std::vector<double> ms;
  for(int rep=0;rep<12;++rep){PointSourceMagnifier shared;auto start=std::chrono::steady_clock::now();double sum=0.;
   for(auto source:sources){PointSourceMagnifier point;
    if(mode==0)sum+=point.binary_mag0(s,q,source).magnification;
    if(mode==1)sum+=point.binary_safety_diagnostic_cached(s,q,source).magnification;
    if(mode==2){sum+=point.binary_mag0(s,q,source).magnification;sum+=point.binary_safety_diagnostic_cached(s,q,source).magnification;}
    if(mode==3)sum+=shared.binary_safety_diagnostic_cached(s,q,source).magnification;
   }
   sink=sum;double t=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();if(rep)ms.push_back(t);
  }
  std::sort(ms.begin(),ms.end());std::cout<<mode<<" "<<std::setprecision(12)<<ms[ms.size()/2]<<" "<<sink<<"\n";
 }
}
