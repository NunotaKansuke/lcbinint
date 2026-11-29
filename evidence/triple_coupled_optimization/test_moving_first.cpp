#include "lcbinint/magnification/algebraic_boundary/triple/fused_pair.hpp"
#include <iostream>
namespace t=lcbinint::algebraic_boundary::triple;namespace f=t::fused_detail;namespace r=t::root_pair_detail;
int main(){int count=0;double worst=0;for(int n=0;n<30;++n){f::MixedPair a;r::Arc<8> b;a.mean.value=.01*n;a.square.value=-.005-.001*n;a.rho.value=.15;a.quotient[0].value=1;a.quotient[2].value=.01;a.quotient[4].value=.001;
 auto seed=[](f::Mixed& v,int k){for(int j=0;j<8;++j)v.p[j]=.0007*(j+1)*(k+1);};seed(a.mean,1);seed(a.square,2);seed(a.rho,3);for(int i=0;i<5;++i)seed(a.quotient[i],i+4);for(int i=0;i<2;++i){a.poles[i][0].value=1;a.poles[i][2].value=.5;for(int j=0;j<3;++j)seed(a.poles[i][j],i+j+10);}
 const auto copy=[](const f::Mixed& x){r::Jet<8> y(x.value);y.dp=x.p;return y;};b.pair.mean=copy(a.mean);b.pair.square=copy(a.square);b.rho=copy(a.rho);b.inverse_rho=1/b.rho.value;for(int i=0;i<5;++i)b.pair.quotient[i]=copy(a.quotient[i]);for(int i=0;i<2;++i)for(int j=0;j<3;++j)b.poles[i][j]=copy(a.poles[i][j]);
 for(double x:{-2.,-1.,-.5,0.,.5,1.,2.}){f::Mixed u(x),value;seed(u,7);r::Jet<8> actual;if(!a.critical_density(u,value)||!b.moving_critical_density(copy(u),actual))return 2;auto close=[&](double x,double y){worst=std::max(worst,std::abs(x-y)/(1+std::abs(y)));++count;};close(actual.value,value.value);for(int j=0;j<8;++j)close(actual.dp[j],value.p[j]);}
 }std::cout<<count<<" transported first-order components max scaled difference "<<worst<<"\n";return worst<2e-12?0:1;}
