#include "lcbinint/magnification/algebraic_boundary/triple/dyadic_packet_cache.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/radius_terms.hpp"
#include <cassert>
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){struct Point{double coordinate;unsigned generation;};unsigned comparisons=0;
for(unsigned start:{1u,2u}){packet_cache_detail::DyadicPacketCache<Point> cache;unsigned evaluated=0;
for(unsigned level=start;level<=10;++level){cache.prepare(level);const auto& rule=angular_rule_extended(level);for(unsigned k=1;k<(1u<<level);++k){const auto index=packet_cache_detail::slot(level,k);if(!cache.contains(index)){cache[index]={rule.x[k-1],++evaluated};}assert(cache[index].coordinate==rule.x[k-1]);assert(cache[index].generation<=evaluated);++comparisons;}cache.finish(level);assert(evaluated==(1u<<level)-1);for(unsigned k=1;k<(1u<<level);++k)assert(cache.contains(packet_cache_detail::slot(level,k)));}}
std::cout<<comparisons<<" exact nested packet comparisons; each coordinate evaluated once\n";}
