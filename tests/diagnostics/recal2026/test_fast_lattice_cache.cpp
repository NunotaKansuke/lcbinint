#include "experiments/boundary-support-overlay/src/lcbinint/magnification/probe_diagnostics.hpp"
#include <cassert>
#include <cmath>
int main() {
 using Cache=lcbinint::magnification::AdaptiveFluxRequest::LatticeCache;
 for(bool fast:{false,true})for(std::size_t capacity:{256,8192}) {
  Cache cache;cache.fast_hash=fast;cache.initial_capacity=capacity;
  assert(!cache.access({0,0},false).first);
  for(int i=-60000;i<60000;++i) {
   const std::array<double,2> key{i*.125,(i%197)*.25};
   auto [p,created]=cache.access(key,true);assert(p&&created);*p=i*.5;
  }
  assert(cache.size==120000);
  for(int i=-60000;i<60000;++i) {
   auto [p,created]=cache.access({i*.125,(i%197)*.25},false);
   assert(p&&!created&&*p==i*.5);
  }
  auto [zero,fresh]=cache.access({-0.,-0.},true);assert(zero&&!fresh&&*zero==0);
  assert(!cache.access({1e9,2e9},false).first&&cache.size==120000);
  for(double x:{1e-250,1e250,-1e-250,-1e250}) {
   auto [p,created]=cache.access({x,std::nextafter(x,0.)},true);assert(p&&created);*p=x;
   auto [q,newkey]=cache.access({x,std::nextafter(x,0.)},false);assert(q&&!newkey&&*q==x);
  }
 }
}
