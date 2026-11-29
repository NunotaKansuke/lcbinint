#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include <fstream>
#include <iostream>
#include <vector>
#include <map>
#include <chrono>
#include <algorithm>
#include <iomanip>
using namespace lcbinint::magnification;
int main(int argc,char**argv){std::ifstream in(argv[1]);double s,q,rho,ld;in>>s>>q>>rho>>ld;std::vector<lcbinint::SourcePosition> sources;double x,y;while(in>>x>>y)sources.push_back({x,y});
 FiniteSourceSettings settings;settings.finite_source_tol=settings.finite_source_reltol=1e-3;settings.limb_darkening_c=ld;AlgebraicBoundarySettings alg;alg.absolute_tolerance=alg.relative_tolerance=1e-3;
 for(int rep=0;rep<7;++rep){FiniteSourceMagnifier mag(settings);mag.clear_binary_epoch_caches();std::map<int,double> times;std::map<int,int> counts;double peak=0;size_t peak_index=0;std::string reason; double checksum=0;
 for(size_t i=0;i<sources.size();++i){FiniteSourceResult result;auto start=std::chrono::steady_clock::now();mag.algebraic_boundary_binary_mag(s,q,sources[i],rho,alg,&result,nullptr,true);double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();int route=static_cast<int>(result.decision.method);times[route]+=ms;++counts[route];if(ms>peak){peak=ms;peak_index=i;reason=result.decision.reason;}checksum+=result.magnification;}
 std::cout<<rep<<" checksum="<<std::setprecision(15)<<checksum<<" peak_ms="<<peak<<" peak_index="<<peak_index<<" peak_reason="<<reason;
 for(auto [key,value]:times)std::cout<<" route="<<key<<" n="<<counts[key]<<" ms="<<value;std::cout<<"\n";
 }
}
