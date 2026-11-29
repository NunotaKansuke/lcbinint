#include "experiments/boundary-support-overlay/src/lcbinint/magnification/ld_saddle_error.hpp"
#include <iostream>
using namespace lcbinint::magnification::detail;
int main(){
 for(double phase:{.0001,.03,.135,.293,.5,.9,.9999}){
  constexpr int n=512;long double a=-n-.5L-phase,b=n+.5L-phase;
  long double ref=saddle_log_primitive(b)-saddle_log_primitive(a);
  for(int k=-n;k<=n;++k){long double t=k-phase;if(t!=0)ref-=t*std::log(std::abs(t));}
  ref-=(std::log(std::abs(b))-std::log(std::abs(a)))/24;
  ref+=7*(-1/(b*b)+1/(a*a))/5760;
  ref-=31*(-6/(b*b*b*b)+6/(a*a*a*a))/967680;
  if(std::abs(saddle_log_moment(phase)-ref)>2e-10){std::cerr<<"moment "<<phase<<"\n";return 1;}
  for(double amplitude:{0.,-.7,.3}){
   std::array<double,8> values;
   for(int k=0;k<8;++k){double t=k-3-phase;values[k]=3+.2*t+.03*t*t+amplitude*saddle_log_basis(t);}
   auto model=fit_saddle_rows(values,phase);
   if(!model.resolved||model.held_defect>1e-11||std::abs(model.signed_residual-amplitude*saddle_log_moment(phase))>1e-11)return 2;
  }
 }
 if(fit_saddle_rows({},0).resolved||fit_saddle_rows({},1).resolved)return 3;
 std::cout<<"moment finite-tail check, exact synthetic saddle/regular fits, invalid phase: passed\n";
}
