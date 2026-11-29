#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "lcbinint/magnification/probe_diagnostics.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace lcbinint; using namespace lcbinint::magnification;
int main(int argc,char** argv) {
 if(argc!=3)return 2;
 std::ifstream in(argv[1]); std::ofstream out(argv[2]);
 out<<"sample_id\ttarget\tmagnification\tms\tmet\tindicator\tangular_error\tradial_error\tmaps\tcolumns\tangular_refinements\tradial_refinements\tinitial_phi_bins\tstop_reason\n"<<std::setprecision(17);
 std::string line;
 while(std::getline(in,line)) {
  int key; double s,q,rho,x,y,c; std::istringstream ss(line); if(!(ss>>key>>s>>q>>rho>>x>>y>>c))continue;
  SourcePosition source{x,y}; PointSourceMagnifier point; auto images=point.binary_images(s,1/q,source);
  double pm=0; std::vector<SourcePosition> seeds; for(auto im:images){pm+=1/std::abs(im.jacobian_determinant);seeds.push_back(im.position);}
  FiniteSourceSettings settings; settings.source_bins=8; settings.polar_source_bins=8;
  if(const char* v=std::getenv("POLAR_INITIAL_BINS"))settings.source_bins=settings.polar_source_bins=std::atoi(v);
  settings.limb_darkening_c=c;settings.limb_darkening_d=0;settings.automatic_source_bins=false;
  FiniteSourceMagnifier mag(settings);
  for(double tol:{1e-3,1e-4}) {
   auto call=[&](){AdaptivePolarRequest w; w.relative_tolerance=tol;
    if(const char* v=std::getenv("POLAR_INITIAL_RATIO"))w.initial_angular_ratio=std::atof(v);
    if(const char* v=std::getenv("POLAR_MAP_BUDGET"))w.budget=std::stoull(v);
    struct Scope{AdaptivePolarRequest* prior; Scope(AdaptivePolarRequest& w):prior(adaptive_polar_request()){adaptive_polar_request()=&w;}~Scope(){adaptive_polar_request()=prior;}} scope(w);
    auto r=mag.binary_mag_preplanned(s,1/q,source,rho,pm,FiniteSourceMethod::inverse_ray_polar,settings.source_bins,&seeds,&point);
    return std::make_pair(r.magnification,std::move(w));};
   try{call();std::vector<double> times;decltype(call()) r;
    int repeats=3;if(const char* v=std::getenv("POLAR_REPEATS"))repeats=std::atoi(v);
    for(int i=0;i<repeats;++i){auto t=std::chrono::steady_clock::now();r=call();times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());}
    std::sort(times.begin(),times.end());const auto& w=r.second;
    out<<key<<'\t'<<tol<<'\t'<<r.first<<'\t'<<times[times.size()/2]<<'\t'<<w.met<<'\t'<<w.error_indicator<<'\t'<<w.angular_error<<'\t'<<w.radial_error<<'\t'<<w.maps<<'\t'<<w.columns<<'\t'<<w.angular_refinements<<'\t'<<w.radial_refinements<<'\t'<<w.initial_phi_bins<<'\t'<<w.stop_reason<<'\n';
   }catch(const std::exception& e){out<<key<<'\t'<<tol<<"\tnan\tnan\t0\tinf\tinf\tinf\t0\t0\t0\t0\t0\texception\n";std::cerr<<key<<' '<<e.what()<<'\n';}
   out.flush();
  }
 }
}
