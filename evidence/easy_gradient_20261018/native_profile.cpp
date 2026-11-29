#include "meter.hpp"
#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
namespace lcbinint::algebraic_boundary::tangent::geometry_experiment {
struct ScreenStats {unsigned long epochs=0,bands=0,clear=0,disks=0,dominance_failed=0,witness_failed=0,double_counts=0,precise_counts=0,epochs_clear=0,fine_epochs=0,special_epochs=0;};
extern thread_local ScreenStats screen_stats;
}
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
  for(int i=0;i<n;++i){const auto&r=rows[i];
   const auto screen_before=lcbinint::algebraic_boundary::tangent::geometry_experiment::screen_stats;meter::reset();FiniteSourceResult result;
   if(grad)finite.algebraic_boundary_binary_jacobian(r.s,r.q,{r.x,r.y},r.r,accuracy,&result,nullptr,true,&point);
   else {double mu=point.binary_safety_diagnostic_cached(r.s,r.q,{r.x,r.y}).magnification;
     result=finite.binary_mag(r.s,r.q,{r.x,r.y},r.r,mu,nullptr,true,&point,true,1e-4,1e-4,true);}
   std::cout<<repeat<<' '<<grad<<' '<<i<<' '<<int(result.decision.method)<<' '<<result.magnification<<' '<<result.decision.estimated_evaluations;
   for(int j=0;j<12;++j)std::cout<<' '<<meter::ms[j]<<' '<<meter::calls[j];const auto screen_after=lcbinint::algebraic_boundary::tangent::geometry_experiment::screen_stats;
   std::cout<<' '<<screen_after.fine_epochs-screen_before.fine_epochs<<' '<<screen_after.special_epochs-screen_before.special_epochs<<' '<<screen_after.epochs_clear-screen_before.epochs_clear<<' '<<screen_after.dominance_failed-screen_before.dominance_failed<<' '<<screen_after.witness_failed-screen_before.witness_failed<<' '<<screen_after.precise_counts-screen_before.precise_counts<<' '<<screen_after.double_counts-screen_before.double_counts<<' '<<screen_after.disks-screen_before.disks<<'\n';
  }
 }
}
