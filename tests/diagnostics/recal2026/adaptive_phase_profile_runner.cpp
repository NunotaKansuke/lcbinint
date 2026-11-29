#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "lcbinint/magnification/probe_diagnostics.hpp"
#include <chrono>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cmath>
using namespace lcbinint;using namespace lcbinint::magnification;
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){
 if(argc!=3)return 2;
 for(const char*k:{"LCBININT_DIAGNOSTIC_DIRECTIONAL_ADAPTIVE","LCBININT_DIAGNOSTIC_LOCAL_ROW_INTERPOLATION","LCBININT_DIAGNOSTIC_LOCAL_BOUNDARY_STRIPS","LCBININT_DIAGNOSTIC_LOCAL_VERTICAL_CAPS","LCBININT_DIAGNOSTIC_DEFECT_CORRECTION"})setenv(k,"1",1);
 std::ifstream in(argv[1]);std::ofstream out(argv[2]);out<<std::setprecision(17);
 out<<"sample_id\ttarget\ttrace\trepeat\tmagnification\tmet\tmaps\trefinements\tcentre_ms\tkernel_ms\tseed_ms\tseed_root_ms\tseed_roots\tinitial_fill_ms\tadditional_fill_ms\terror_aggregation_ms\tcontrol_ms\tother_ms\tcaustic_ms\trow_boundary_ms\tfill_queries\tfill_cells\tfill_rows\treused_maps\tduplicate_seeds\n";
 std::string line;while(std::getline(in,line)){
  int key;double s,q,rho,x,y,c;std::istringstream ss(line);if(!(ss>>key>>s>>q>>rho>>x>>y>>c))continue;
  auto call=[&](double tol,bool trace,int rep){
   FiniteSourceSettings st;st.source_bins=16;st.caustic_bins=1400;st.grid_ratio=4;st.finite_mode=1;st.kinji_threshold=st.hex_threshold=st.adaptive_hex_threshold=0;st.limb_darkening_c=c;st.limb_darkening_d=0;st.automatic_source_bins=false;st.max_source_bins=16;
   FiniteSourceMagnifier mag(st);PointSourceMagnifier point;SourcePosition source{x,y};
   auto t=Clock::now();mag.binary_caustic_branches(s,1/q);mag.binary_critical_curve_branches_cached(s,1/q);double caustic=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
   t=Clock::now();auto ims=point.binary_images(s,1/q,source);double pm=0;std::vector<SourcePosition>centres;for(auto im:ims){pm+=1/std::abs(im.jacobian_determinant);centres.push_back(im.position);}double root=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
   AdaptiveFluxRequest w;w.relative_target=tol;w.target=tol*3.141592653589793*rho*rho*(1-c/3);w.max_bins=512;w.budget=1000000;w.local_vertical_caps=true;w.defect_correction=true;w.cost_trace=trace;
   auto*prior=adaptive_flux_request();bool old=lightweight_flux_error_mode();adaptive_flux_request()=&w;lightweight_flux_error_mode()=true;probe_counters()={};
   t=Clock::now();auto got=mag.binary_mag(s,1/q,source,rho,pm,&centres,true,&point);double kernel=std::chrono::duration<double,std::milli>(Clock::now()-t).count();adaptive_flux_request()=prior;lightweight_flux_error_mode()=old;
   if(rep>=0){double used=1000*(w.seed_seconds+w.run_fill_seconds+w.error_aggregation_seconds+w.adaptive_control_seconds);
    out<<key<<'\t'<<tol<<'\t'<<trace<<'\t'<<rep<<'\t'<<got.magnification<<'\t'<<w.met<<'\t'<<w.new_maps<<'\t'<<w.refinements<<'\t'<<root<<'\t'<<kernel<<'\t'<<1000*w.seed_seconds<<'\t'<<1000*w.seed_root_seconds<<'\t'<<w.seed_root_calls<<'\t'<<1000*w.initial_fill_seconds<<'\t'<<1000*(w.run_fill_seconds-w.initial_fill_seconds)<<'\t'<<1000*w.error_aggregation_seconds<<'\t'<<1000*w.adaptive_control_seconds<<'\t'<<kernel-used<<'\t'<<caustic<<'\t'<<1000*w.row_boundary_seconds<<'\t'<<w.fill_queries<<'\t'<<w.fill_cells<<'\t'<<w.fill_rows<<'\t'<<w.reused_maps<<'\t'<<w.duplicate_seed_starts<<'\n';out.flush();}
  };
  for(double tol:{1e-3,1e-4}){call(tol,false,-1);for(int rep=0;rep<3;++rep){call(tol,rep%2==0,rep);call(tol,rep%2!=0,rep);}}
 }
}
