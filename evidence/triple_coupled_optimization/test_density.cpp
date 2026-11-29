#include "lcbinint/magnification/algebraic_boundary/triple/fused_pair.hpp"
#include <iostream>
#include <chrono>
namespace f=lcbinint::algebraic_boundary::triple::fused_detail;
f::Mixed reference(const f::MixedPair& pair,double x){using f::Mixed;const auto t=pair.mean+f::root(pair.square)*Mixed(x),one=Mixed(1)+t*t;auto q=pair.quotient[4];for(int k=3;k>=0;--k)q=q*t+pair.quotient[k];auto den=one*one*one;for(const auto& a:pair.poles)den=den*((a[2]*t+a[1])*t+a[0]);return Mixed(2)*f::inverse(pair.rho)*pair.square*f::root(-q*f::inverse(den));}
int main(){double worst=0;int count=0;for(int n=0;n<20;++n){f::MixedPair p;p.mean.value=.01*n;p.square.value=.01+.002*n;p.rho.value=.15;p.quotient[0].value=-1;p.quotient[2].value=-.01;p.quotient[4].value=-.001;for(int k=0;k<2;++k){p.poles[k][0].value=1+.2*k;p.poles[k][1].value=.1;p.poles[k][2].value=.2;}
 auto seed=[&](f::Mixed& v,int k){v.r=.003*(k+1);for(int j=0;j<8;++j){v.p[j]=.007*(j+1)*(k+1);v.rp[j]=-.0003*(j+1)*(k+1);}};seed(p.mean,0);seed(p.square,1);seed(p.rho,2);for(int k=0;k<5;++k)seed(p.quotient[k],k+3);for(int k=0;k<2;++k)for(int j=0;j<3;++j)seed(p.poles[k][j],k*3+j+8);
 for(int k=0;k<63;++k){double x=std::cos((k+1)*std::acos(-1.)/64);f::Mixed a;if(!p.density(x,a))return 2;auto b=reference(p,x);auto compare=[&](double a,double b){double d=std::abs(a-b)/(1+std::abs(b));worst=std::max(worst,d);++count;};compare(a.value,b.value);compare(a.r,b.r);for(int j=0;j<8;++j){compare(a.p[j],b.p[j]);compare(a.rp[j],b.rp[j]);}}
 }std::cout<<count<<" components max scaled difference "<<worst<<"\n";return worst<2e-12?0:1;}
