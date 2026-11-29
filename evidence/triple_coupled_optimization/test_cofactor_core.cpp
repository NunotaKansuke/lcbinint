#include "lcbinint/magnification/algebraic_boundary/triple/cofactor_core_adjoint.hpp"
#include <random>
#include <iostream>
#include <cassert>
using namespace lcbinint::algebraic_boundary::triple::root_pair_detail;
int main(){std::mt19937 rng(20261027);std::uniform_real_distribution<double> draw(-.1,.1);double worst=0;int count=0,accepted=0;
for(int sample=0;sample<200;++sample){Arc<8> a;const auto make=[&](double v){Jet<8> x(v);for(double& d:x.dp)d=draw(rng);return x;};a.rho=make(1.2);a.inverse_rho=1/1.2;a.pair.mean=make(draw(rng));a.half_width=std::pow(10.,-3-sample%8);a.pair.square=make(-a.half_width*a.half_width);for(int k=0;k<5;++k)a.pair.quotient[k]=make(k?draw(rng):1.2);for(auto& pole:a.poles){pole[0]=make(1.5);pole[1]=make(draw(rng));pole[2]=make(.2);}CofactorSeries<8> forward;CofactorCoreAdjoint<8> reverse(a,1e-8);assert(reverse.valid&&prepare_series(a,1e-8,forward));assert(forward.radius==reverse.series.radius&&forward.degree==reverse.series.degree);++accepted;const double m=a.pair.mean.value,r=forward.radius;
for(auto bounds:{std::array<double,2>{m-.75*r,m+.8*r},std::array<double,2>{m-.6*r,m-.2*r},std::array<double,2>{m+.1*r,m+.7*r}}){Jet<8> f;assert(integrate_series(a,forward,bounds[0],bounds[1],f));const auto actual=reverse.integrate(bounds[0],bounds[1]);assert(actual);worst=std::max(worst,std::abs(actual->value-f.value)/(1+std::abs(f.value)));for(int j=0;j<8;++j){worst=std::max(worst,std::abs(actual->dp[j]-f.dp[j])/(1+std::abs(f.dp[j])));++count;}}
}std::cout<<accepted<<" certified scalar cores, "<<count<<" forward/reverse components max "<<worst<<'\n';assert(worst<2e-11);}
