#include "meter.hpp"
#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
using namespace lcbinint::magnification;
int main(int argc,char**argv){
 std::ifstream in(argv[1]);int n;in>>n;
 struct Row{double s,q,x,y,r,mu;};std::vector<Row> rows(n);
 for(auto& r:rows)in>>r.s>>r.q>>r.x>>r.y>>r.r>>r.mu;
 FiniteSourceSettings cfg;cfg.automatic_source_bins=true;cfg.finite_source_tol=1e-4;cfg.finite_source_reltol=1e-4;cfg.limb_darkening_c=.5;
 FiniteSourceMagnifier finite(cfg);PointSourceMagnifier point;
 AlgebraicBoundarySettings accuracy;accuracy.absolute_tolerance=accuracy.relative_tolerance=1e-4;
 std::cout<<std::setprecision(17);
 for(int repeat=0;repeat<3;++repeat)for(int grad=0;grad<2;++grad){
  finite.clear_binary_epoch_caches();point=PointSourceMagnifier();
  for(int i=0;i<n;++i){const auto&r=rows[i];meter::reset();FiniteSourceResult result;
   if(grad)finite.algebraic_boundary_binary_jacobian(r.s,r.q,{r.x,r.y},r.r,accuracy,&result,nullptr,true,&point);
   else {double mu=point.binary_safety_diagnostic_cached(r.s,r.q,{r.x,r.y}).magnification;
     result=finite.binary_mag(r.s,r.q,{r.x,r.y},r.r,mu,nullptr,true,&point,true,1e-4,1e-4,true);}
   std::cout<<repeat<<' '<<grad<<' '<<i<<' '<<int(result.decision.method)<<' '<<result.magnification<<' '<<result.decision.estimated_evaluations;
   for(int j=0;j<12;++j)std::cout<<' '<<meter::ms[j]<<' '<<meter::calls[j];std::cout<<'\n';
  }
 }
}
