#include "lcbinint/lcbinint.h"
#include "lcbinint/model/lens_model.hpp"
#include "lcbinint/magnification/probe_diagnostics.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

// Price the nbin16 flux estimate used to convert a relative target to the
// absolute-flux API. The first call warms this same-geometry caustic cache;
// only repeat estimates with the cache warm are timed.
int main(int argc,char** argv) {
 if(argc!=3)return 2;
 using namespace lcbinint::magnification;
 for(const char* k:{"LCBININT_DIAGNOSTIC_DIRECTIONAL_ADAPTIVE","LCBININT_DIAGNOSTIC_LOCAL_ROW_INTERPOLATION","LCBININT_DIAGNOSTIC_LOCAL_BOUNDARY_STRIPS","LCBININT_DIAGNOSTIC_LOCAL_VERTICAL_CAPS","LCBININT_DIAGNOSTIC_DEFECT_CORRECTION"})setenv(k,"1",1);
 std::ifstream in(argv[1]);std::ofstream out(argv[2]);
 out<<"scale_key\tmu_scale\tmedian_scale_ms\tmedian_maps\n"<<std::setprecision(17);
 std::string line;int count=0;
 while(std::getline(in,line)) {
  if(line.empty()||line[0]=='#')continue;
  std::istringstream ss(line);int key;double s,q,rho,x,y,c,target;
  if(!(ss>>key>>s>>q>>rho>>x>>y>>c>>target))return 3;
  auto p=lcbi_default_params();p.t0=-x;p.tE=1;p.umin=y;p.theta=0;p.sep=s;p.q=1/q;p.rho=rho;p.limb_darkening_c=c;p.limb_darkening_d=0;
  auto o=lcbi_default_options();o.mode=1;o.source_bins=16;o.max_source_bins=16;o.automatic_source_bins=0;o.point_source_threshold=0;o.hexadecapole_threshold=0;o.adaptive_hex_threshold=0;o.vbm_compatible=0;o.center_of_mass=1;o.parallax_mode=0;o.xallarap_param_type=LCBI_XALLARAP_NONE;
  lcbinint::model::LensModel model(lcbinint::model::from_c_params(p),lcbinint::model::from_c_options(&o));
  const double norm=3.141592653589793*rho*rho*(1-c/3);
  auto call=[&]() {
   AdaptiveFluxRequest work;work.max_bins=512;work.budget=1000000;work.local_vertical_caps=true;work.defect_correction=true;work.target=1e100*norm;
   struct Scope {
    AdaptiveFluxRequest* prior=adaptive_flux_request();bool old=lightweight_flux_error_mode();ProbeCounters saved=probe_counters();
    Scope(AdaptiveFluxRequest& w){adaptive_flux_request()=&w;lightweight_flux_error_mode()=true;}
    ~Scope(){adaptive_flux_request()=prior;lightweight_flux_error_mode()=old;probe_counters()=saved;}
   } scope(work);
   auto r=model.magnification(0);
   if(!work.executed||!std::isfinite(r.magnification))throw std::runtime_error("initial nbin16 scale failed");
   return std::make_pair(r.magnification,work.new_maps);
  };
  try {
   const double scale=call().first;for(int k=0;k<3;++k)call();
   std::vector<double> ms;std::size_t maps=0;
   for(int k=0;k<5;++k){auto t0=std::chrono::steady_clock::now();auto result=call();auto t1=std::chrono::steady_clock::now();scale;maps=result.second;ms.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());}
   std::sort(ms.begin(),ms.end());out<<key<<'\t'<<scale<<'\t'<<ms[2]<<'\t'<<maps<<'\n';
  } catch(const std::exception& e){out<<key<<"\tnan\tnan\t0\n";std::cerr<<key<<": "<<e.what()<<'\n';}
  out.flush();if(++count%32==0)std::cerr<<"progress "<<count<<'\n';
 }
}
