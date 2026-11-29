#include "experiments/boundary-support-overlay/src/lcbinint/magnification/ld_saddle_error.hpp"
#include <cassert>
int main() {
 using namespace lcbinint::magnification::detail;
 for(int count:{9,11,13})for(double left:{1.7,2.4,3.1}) {
  const double right=count-3.3;
  std::array<double,13> values{};
  for(int k=0;k<count;++k)values[k]=10+.3*k+.02*k*k+.005*k*k*k*k+.7*saddle_log_basis((k-left)*(k-right));
  const auto m=fit_paired_saddle_rows(values,count,left,right);
  assert(m.resolved);
  const double lp=left-std::floor(left),rp=right-std::floor(right);
  const double exact=.7*(saddle_square_log_moment(lp)+saddle_square_log_moment(rp)+(right-left)*(saddle_log_moment(rp)-saddle_log_moment(lp)));
  assert(std::abs(m.signed_residual-exact)<1e-8);
  assert(m.quadrature_remainder<1e-8);
  assert(std::abs(m.regular_fourth-.12)<1e-7);
  for(int k=0;k<count;++k)assert(std::abs(m.predicted[k]-values[k])<1e-8);
 }
 assert(!fit_paired_saddle_rows({},8,2.,5.).resolved);
 assert(!fit_paired_saddle_rows({},11,7.,3.).resolved);
}
