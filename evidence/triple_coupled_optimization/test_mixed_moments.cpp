#include "lcbinint/magnification/algebraic_boundary/triple/mixed_moment_transport.hpp"
#include <random>
#include <iostream>
#include <cassert>
using namespace lcbinint::algebraic_boundary::triple::fused_detail;
int main(){std::mt19937 rng(20261027);std::uniform_real_distribution<double> d(-.1,.1);double worst=0;int count=0;
for(int mode:{0,1,-1,2})for(int sample=0;sample<100;++sample){MixedPair p;const auto make=[&](double value){Mixed x(value);x.r=d(rng);for(int j=0;j<8;++j){x.p[j]=d(rng);x.rp[j]=d(rng);}return x;};p.rho=make(1.2);p.mean=make(.1);p.square=make((mode==2?-1:1)*(.02+std::abs(d(rng))));for(int k=0;k<5;++k)p.quotient[k]=make(k?d(rng):(mode==0?-2:2));for(auto& b:p.poles){b[0]=make(1);b[1]=make(.02);b[2]=make(.2);}const Mixed lo=make(mode==2?-.5:.2),hi=make(1.3);const bool critical=mode!=0;MixedMomentTransport kernel(p,lo,hi,false,false,mode==2?0:mode,critical);
for(double x:{-.75,0.,.75}){std::array<lcbinint::algebraic_boundary::triple::root_pair_detail::Jet<1>,16> local;assert(kernel.sample_local(x,local));const auto actual=kernel.pullback(local);Mixed expected;if(critical){const auto span=hi-lo;assert(p.critical_density(lo+span*Mixed((1+x)*.5),expected,mode==2?0:mode));expected=expected*span*Mixed(.5);}else assert(p.density(x,expected));const auto check=[&](double a,double b){worst=std::max(worst,std::abs(a-b)/(1+std::abs(b)));++count;};check(actual.value,expected.value);check(actual.r,expected.r);for(int j=0;j<8;++j){check(actual.p[j],expected.p[j]);check(actual.rp[j],expected.rp[j]);}}}
std::cout<<count<<" local spatial moment pullbacks max "<<worst<<'\n';assert(worst<2e-10);}
