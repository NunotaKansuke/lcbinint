#include "experiments/boundary-support-overlay/src/lcbinint/magnification/same_grid_flux_error.hpp"
#include <cassert>
int main() {
 using namespace lcbinint::magnification::detail;
 for(double eta : {1.,1.000001,1.03,1.25,1.49})
  for(double w0 : {0.,.3,1.})for(double w1 : {.5,1.,1.4}) {
   auto got=power_endpoint_quadrature_defects(eta,w0,w1);
   for(int k=0;k<3;++k) {
    long double exact=power_lattice_endpoint_constant(eta,k)-(w0-1)*std::pow((long double)eta,k+.5L)-(w1-1)*std::pow((long double)eta+1,k+.5L);
    assert(std::abs(got[k]-exact)<2e-8L);
   }
  }
 assert(std::isnan(power_endpoint_quadrature_defects(1.6,1,1)[0]));
}
