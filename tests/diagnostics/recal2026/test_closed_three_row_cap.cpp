#include "experiments/boundary-support-overlay/src/lcbinint/magnification/outer_endpoint_model.hpp"
#include <cassert>
int main() {
 using namespace lcbinint::magnification::detail;
 for(double centre:{.8,1.,1.2})for(double radius:{1.3,1.5,1.7,1.9}) {
  std::array<double,3> w;for(int k=0;k<3;++k)w[k]=2*std::sqrt(radius*radius-(k-centre)*(k-centre));
  const auto m=closed_three_row_cap(w);
  assert(m.resolved);
  assert(std::abs(m.integral-std::acos(-1.)*radius*radius)<1e-12);
  for(int k=0;k<3;++k)assert(std::abs(m.value(k)-w[k])<1e-12);
  assert(m.value(-2)==0&&m.value(4)==0);
 }
 for(std::size_t count=3;count<=7;++count) {
  const double centre=(count-1)/2.+.1,radius=(count-1)/2.+.3;
  std::array<double,7> widths{};
  for(std::size_t k=0;k<count;++k)widths[k]=2*std::sqrt(radius*radius-(k-centre)*(k-centre));
  auto model=closed_short_row_cap(widths,count);
  assert(model.resolved);
  assert(std::abs(model.integral-std::acos(-1.)*radius*radius)<1e-11);
 }
 assert(!closed_three_row_cap({1,1,1}).resolved);
 assert(!closed_three_row_cap({0,1,1}).resolved);
}
