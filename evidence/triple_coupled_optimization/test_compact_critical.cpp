#include "lcbinint/magnification/algebraic_boundary/triple/compact_critical_transport.hpp"
#include <random>
#include <iostream>
#include <cassert>
using namespace lcbinint::algebraic_boundary::triple;
using namespace root_pair_detail;
struct Work{std::size_t evaluations=0;};
int main(){std::mt19937 rng(20261027);std::uniform_real_distribution<double> draw(-.05,.05);int count=0;double worst=0;
for(int sample=0;sample<100;++sample){const auto make=[&](double value){Jet<8> a(value);for(double& d:a.dp)d=draw(rng);return a;};Arc<8> a;a.rho=make(1.2);a.inverse_rho=1/1.2;a.pair.mean=make(.1);a.half_width=.05+std::abs(draw(rng));a.pair.square=make(-a.half_width*a.half_width);for(int k=0;k<5;++k)a.pair.quotient[k]=make(k?draw(rng):1.2);for(auto& p:a.poles){p[0]=make(1.1);p[1]=make(.02);p[2]=make(.2);}Jet<8> lo=make(-1.5),hi=make(1.7);Work work;const auto result=shape_gradient_detail::compact_critical_transport(a,lo,hi,false,false,work,1e-10);assert(result);Jet<8> reference;const auto& rule=shape_gradient_detail::gauss_rule(64);for(std::size_t k=0;k<rule.x.size();++k){const auto u=lo+(hi-lo)*Jet<8>((1+rule.x[k])*.5);Jet<8> f;assert(a.moving_critical_density(u,f));reference=reference+f*(hi-lo)*Jet<8>(rule.w[k]*.5);}worst=std::max(worst,std::abs(reference.value-result->flux)/(1+std::abs(reference.value)));for(int j=0;j<8;++j){worst=std::max(worst,std::abs(reference.dp[j]-result->gradient[j])/(1+std::abs(reference.dp[j])));++count;}}
std::cout<<count<<" compact-critical pullbacks max "<<worst<<'\n';assert(worst<1e-7);}
