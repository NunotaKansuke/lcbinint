#include "lcbinint/magnification/algebraic_boundary/triple/radius_terms.hpp"
#include <iostream>
#include <iomanip>
#include <complex>
using namespace lcbinint::algebraic_boundary;
using namespace lcbinint::algebraic_boundary::triple;
using L=long double;using C=std::complex<L>;
int main(){
 Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};std::cout<<std::setprecision(18);
 for(double R:{.82,.89,.93,1.04,1.115,1.19}) {
  RadiusWorkspace<> w;if(!w.initialize(R,p)||!w.refine(9))return 2;
  for(auto arc:w.topology.arcs){
   L mid=(L(arc.lo)+arc.hi)/2,half=(L(arc.hi)-arc.lo)/2;
   if(half>=1.5L)continue;
   const auto boundary=boundary_from_radius(L(R),p);C h[4]{};
   auto cc=[](auto x){return C(x.re,x.im);};
   for(int k=0;k<4;++k){for(int j=0;j+k<3;++j)h[k]+=L(p.rho)*p.rho*cc(boundary.denominator[j+k])*std::conj(cc(boundary.denominator[j]));for(int j=0;j+k<4;++j)h[k]-=cc(boundary.numerator[j+k])*std::conj(cc(boundary.numerator[j]));h[k]*=std::polar(L(1),k*mid);}
   L power[7]{};
   for(int k=0;k<4;++k){C c[7]{};c[0]=1;int n=0;for(int i=0;i<2*k;++i){C d[7]{};for(int j=0;j<=n;++j){d[j]+=c[j];d[j+1]+=C(0,1)*c[j];}std::copy(d,d+7,c);++n;}for(int i=0;i<3-k;++i){C d[7]{};for(int j=0;j<=n;++j){d[j]+=c[j];d[j+2]+=c[j];}std::copy(d,d+7,c);n+=2;}for(int j=0;j<7;++j)power[j]+=(k?2:1)*(h[k]*c[j]).real();}
   const L ht=std::tan(half/2);L q[5]{};for(int k=6;k>=2;--k){q[k-2]=-power[k];power[k-2]-=ht*ht*q[k-2];power[k]=0;}
   const C d0=cc(boundary.denominator[0]),d1=cc(boundary.denominator[1])*std::polar(L(1),mid),d2=cc(boundary.denominator[2])*std::polar(L(1),2*mid);
   L reference=0;for(int lev:{2,3,4,5,8}){const auto&rule=fejer_rule(lev);L v=0;for(std::size_t j=0;j<rule.x.size();++j){L t=ht*rule.x[j],num=q[4];for(int k=3;k>=0;--k)num=num*t+q[k];C a(1,-t),b(1,t);L den=std::norm(d0*a*a+d1*a*b+d2*b*b);if(!(num>0)){std::cerr<<"negative quotient\n";return 3;}v+=rule.norm_w[j]*2*L(R)*ht*ht*std::sqrt(num/(L(p.rho)*p.rho*den))/std::pow(1+t*t,1.5L);}if(lev==8)reference=v;std::cout<<"R "<<R<<" arc "<<arc.lo<<" "<<arc.hi<<" nodes "<<rule.x.size()<<" value "<<v<<" remainder "<<std::abs(power[0])+ht*std::abs(power[1])<<"\n";}
   L physical=0;const auto&rule=fejer_rule(8);for(std::size_t j=0;j<rule.x.size();++j){L x=rule.x[j];auto jet=evaluate(R,double(mid+half*x),p);physical+=rule.norm_w[j]*R*half*std::sqrt(std::max(0.,jet.phi)/double((1-x)*(1+x)));}std::cout<<"reference_difference "<<reference-physical<<"\n";
  }
 }
}
