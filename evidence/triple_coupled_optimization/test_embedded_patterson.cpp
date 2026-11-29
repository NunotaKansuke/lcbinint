#include "embedded_patterson.hpp"
#include <cassert>
#include <iostream>
namespace tr=lcbinint::algebraic_boundary::triple;
int main(){int count=0;double worst=0;for(int lev=3;lev<=5;++lev){const auto& q=tr::patterson_rule(lev);const auto& e=tr::embedded_patterson_detail::embedded_radial_rule(lev);for(int d=0;d<int(e.slots.size());++d){double sum=0;for(std::size_t j=0;j<e.slots.size();++j)sum+=e.weights[j]*std::pow(q.x[e.slots[j]],d);double exact=d%2?0:2./(d+1);worst=std::max(worst,std::abs(sum-exact));assert(std::abs(sum-exact)<2e-13);++count;}}std::cout<<"PASS "<<count<<" embedded polynomial moments; maxerror "<<worst<<'\n';}
