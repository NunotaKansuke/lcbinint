#include "lcbinint/magnification/algebraic_boundary/triple/endpoint_cofactor_transport.hpp"
#include <random>
#include <cassert>
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
using namespace root_pair_detail;
using lcbinint::algebraic_boundary::FoldRadialMap;
struct Work{std::size_t evaluations=0;};
struct Params {double m,v,lo,hi,q0,q1,q2,rho;};
template<int N> auto make(Params p,int direction=-1){using J=Jet<N>;std::array<J,8> x{p.m,p.v,p.lo,p.hi,p.q0,p.q1,p.q2,p.rho};if constexpr(N)for(int j=0;j<N;++j)x[j].dp[j]=1;
 Arc<N> a;a.pair.mean=x[0];a.pair.square=x[1];a.half_width=std::sqrt(-p.v);a.rho=x[7];a.inverse_rho=1/p.rho;
 const auto endpoint=[&](int k){J t(p.m+a.half_width*std::sinh(x[k].value));if constexpr(N)for(int j=0;j<N;++j)t.dp[j]=x[0].dp[j]-std::sinh(x[k].value)*x[1].dp[j]/(2*a.half_width)+a.half_width*std::cosh(x[k].value)*x[k].dp[j];return t;};
 const J l=endpoint(2),r=endpoint(3);const std::array<J,3> q{-x[4],-x[5],-x[6]};for(int k=0;k<3;++k){a.pair.quotient[k]=a.pair.quotient[k]+l*r*q[k];a.pair.quotient[k+1]=a.pair.quotient[k+1]-(l+r)*q[k];a.pair.quotient[k+2]=a.pair.quotient[k+2]+q[k];}for(auto& pole:a.poles){pole[0]=J(2);pole[1]=J(.1);pole[2]=J(.4);}return std::make_tuple(a,x[2],x[3]);}
double value(Params p){auto [a,l,r]=make<0>(p);const int cells=std::max(1,int(std::ceil(p.hi-p.lo)));double sum=0;for(int c=0;c<cells;++c){FoldRadialMap map{p.lo+(p.hi-p.lo)*c/cells,p.lo+(p.hi-p.lo)*(c+1)/cells,c==0,c+1==cells};const auto& rule=shape_gradient_detail::gauss_rule(64);for(std::size_t k=0;k<rule.x.size();++k){const auto u=map(rule.x[k]);double t=p.m+a.half_width*std::sinh(u[0]);double Q=a.pair.quotient[4].value;for(int j=3;j>=0;--j)Q=Q*t+a.pair.quotient[j].value;double den=std::pow(1+t*t,3)*std::pow(2+.1*t+.4*t*t,2);sum+=rule.w[k]*u[1]*2/p.rho*(-p.v)*std::pow(std::cosh(u[0]),2)*std::sqrt(std::max(0.,Q/den));}}return sum;}
int main(){double worst=0,worst_value=0;int count=0;for(double span:{.2,1.,2.,5.,8.})for(double m:{-.2,.15})for(double v:{-.0001,-.02,-.4}){Params p{m,v,-.45*span,.55*span,2.,.02,.3,1.2};auto [a,l,r]=make<8>(p);Work work;const auto result=shape_gradient_detail::endpoint_cofactor_transport(a,l,r,true,true,work,8);assert(result);double ref=value(p);worst_value=std::max(worst_value,std::abs(result->flux-ref)/(1+std::abs(ref)));for(int j=0;j<8;++j){Params low=p,high=p;double* pl[]={&low.m,&low.v,&low.lo,&low.hi,&low.q0,&low.q1,&low.q2,&low.rho};double* ph[]={&high.m,&high.v,&high.lo,&high.hi,&high.q0,&high.q1,&high.q2,&high.rho};const double step=j==1?1e-5*std::abs(p.v):1e-5;*pl[j]-=step;*ph[j]+=step;double fd=(value(high)-value(low))/(2*step);worst=std::max(worst,std::abs(result->gradient[j]-fd)/(1+std::abs(fd)));++count;}}
std::cout<<count<<" endpoint-deflated FD components max "<<worst<<"; scalar "<<worst_value<<'\n';assert(worst<2e-5&&worst_value<2e-7);}
