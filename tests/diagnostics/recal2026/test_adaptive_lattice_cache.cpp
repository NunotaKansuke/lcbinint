#include "experiments/boundary-support-overlay/src/lcbinint/magnification/probe_diagnostics.hpp"
#include <cassert>
int main() {
 using Cache=lcbinint::magnification::AdaptiveFluxRequest::LatticeCache;
 Cache cache;
 assert(!cache.access({0,0},false).first);
 for(int i=-50000;i<50000;++i) {
  const std::array<double,2> key{i*.125,(i%197)*.25};auto [p,created]=cache.access(key,true);
  assert(p&&created);*p=i*.5;
 }
 assert(cache.size==100000);
 for(int i=-50000;i<50000;++i) {
  const std::array<double,2> key{i*.125,(i%197)*.25};auto [p,created]=cache.access(key,false);
  assert(p&&!created&&*p==i*.5);
 }
 assert(!cache.access({1e9,2e9},false).first&&cache.size==100000);
 auto [zero,fresh]=cache.access({-0.,-0.},true);assert(zero&&!fresh&&*zero==0);
}
