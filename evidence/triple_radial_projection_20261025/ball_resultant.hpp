#pragma once
#include "ball.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/event_surface.hpp"
namespace lcbinint::algebraic_boundary::triple::ball_resultant_trial {
using OutInterval=surface_detail::I;using I=ball_trial::Ball<long double>;using C=coefficient_detail::C<I>;
struct Poly {std::array<C,41>c{};int degree=0;Poly()=default;Poly(double x){c[0]=C{I(x)};}Poly(C x){c[0]=x;}};
inline Poly operator-(Poly a){for(int i=0;i<=a.degree;++i)a.c[i]={-a.c[i].re,-a.c[i].im};return a;}
inline Poly operator+(Poly a,const Poly&b){a.degree=std::max(a.degree,b.degree);for(int i=0;i<=b.degree;++i)a.c[i]=a.c[i]+b.c[i];return a;}
inline Poly operator-(Poly a,const Poly&b){return a+(-b);}
inline Poly operator*(const Poly&a,const Poly&b){Poly r;r.degree=a.degree+b.degree;if(r.degree>40)throw std::logic_error("resultant degree");for(int i=0;i<=a.degree;++i)for(int j=0;j<=b.degree;++j)r.c[i+j]=r.c[i+j]+a.c[i]*b.c[j];return r;}
using Coefficients=std::array<OutInterval,29>;
inline std::array<I,29> support_raw(const Geometry&p){
 Poly s;s.degree=1;s.c[1]=C{I(1)};
 const Poly a(C{I(p.a)}),b(C{I(p.bx),I(p.by)}),bc(C{I(p.bx),-I(p.by)}),w(C{I(p.X),I(p.Y)}),wc(C{I(p.X),-I(p.Y)});
 const Poly m0(C{I(1)-I(p.m1)-I(p.m2)}),m1(p.m1),m2(p.m2),rho2(C{I(p.rho)*I(p.rho)});
 std::array<Poly,3>A{s*s,-s*(a+bc),a*bc},B{a*b,-(a+b),Poly(1)};
 std::array<Poly,4>N{},M{};
 for(int i=0;i<3;++i){N[i]=N[i]-s*w*A[i];N[i+1]=N[i+1]+(s-m0)*A[i];M[i]=M[i]+(s-m0)*B[i];M[i+1]=M[i+1]-wc*B[i];}
 N[1]=N[1]-s*s*(m1+m2);N[2]=N[2]+s*(m1*bc+m2*a);M[1]=M[1]+m1*b+m2*a;M[2]=M[2]-m1-m2;
 std::array<Poly,7>q{};for(int i=0;i<4;++i)for(int j=0;j<4;++j)q[i+j]=q[i+j]-N[i]*M[j];
 for(int i=0;i<3;++i)for(int j=0;j<3;++j)q[i+j+1]=q[i+j+1]+rho2*s*A[i]*B[j];
 std::array<Poly,6>u{},v{};for(int i=0;i<6;++i){u[i]=Poly(i+1)*q[i+1];v[i]=Poly(6-i)*q[i];}
 std::array<std::array<Poly,5>,5>bezout{};
 for(int i=1;i<=5;++i)for(int j=0;j<i;++j){const Poly d=u[i]*v[j]-u[j]*v[i];for(int k=0;k<i-j;++k)bezout[i-1-k][j+k]=bezout[i-1-k][j+k]+d;}
 std::array<Poly,32>det;det[0]=Poly(1);
 for(unsigned mask=0;mask<31;++mask){const int row=__builtin_popcount(mask);for(int j=0;j<5;++j)if(!(mask&(1u<<j))){auto term=det[mask]*bezout[row][j];if(__builtin_popcount(mask>>(j+1))%2)term=-term;det[mask|(1u<<j)]=det[mask|(1u<<j)]+term;}}
 std::array<I,29> out{};for(int i=0;i<29;++i)out[i]=det[31].c[i+6].re;return out;
}
inline Coefficients support(const Geometry&p){const auto raw=support_raw(p);Coefficients c;for(int i=0;i<29;++i)c[i]=raw[i].interval();return c;}
inline Coefficients bernstein_raw(const Geometry&p,double hi){
 const auto raw=support_raw(p);std::array<I,29> power{},b{};I scale(1);for(int i=0;i<29;++i){power[i]=raw[i]*scale;scale=scale*I(hi);}
 for(int i=0;i<29;++i)for(int k=0;k<=i;++k){
  const long double v=(long double)angular_detail::choose(i,k)/angular_detail::choose(28,k);
  const I weight(v,4*std::numeric_limits<long double>::epsilon()*std::abs(v));b[i]=b[i]+power[k]*weight;
 }
 Coefficients out;for(int i=0;i<29;++i)out[i]=b[i].interval();return out;
}
inline Coefficients bernstein(const Coefficients&c,double hi){
 // Form the polynomial on [0,hi]. The positive scaling avoids a cancelling
 // shift of the high-degree coefficients; later subdivision stays convex.
 Coefficients power{},b{};OutInterval scale(1);for(int i=0;i<29;++i){power[i]=c[i]*scale;scale=scale*OutInterval(hi);}
 for(int i=0;i<29;++i)for(int k=0;k<=i;++k){const OutInterval ratio=surface_detail::ratio(angular_detail::choose(i,k),angular_detail::choose(28,k));b[i]=b[i]+power[k]*ratio;}return b;
}
inline bool excludes(const Coefficients&b){bool pos=true,neg=true;for(auto x:b){if(!x.valid())return false;pos=pos&&x.lo>0;neg=neg&&x.hi<0;if(!pos&&!neg)return false;}return pos||neg;}
inline std::pair<Coefficients,Coefficients> split(Coefficients work){Coefficients left{},right{};left[0]=work[0];right[28]=work[28];for(int k=1;k<=28;++k){for(int j=0;j<=28-k;++j)work[j]=surface_detail::bounded_midpoint(work[j],work[j+1]);left[k]=work[0];right[28-k]=work[28-k];}return {left,right};}
struct Result {int tested=0,excluded=0;double covered=0;std::vector<std::pair<double,double>>bands;};
inline Result project(const Geometry&p,double rlo,double rhi,int depth){
 const double hi=interval_detail::up(rhi*rhi),lo=interval_detail::down(rlo*rlo);
 struct Node{double lo,hi;int depth;Coefficients b;};std::vector<Node>pending{{0,hi,0,bernstein_raw(p,hi)}};Result out;
 while(!pending.empty()){auto n=std::move(pending.back());pending.pop_back();if(n.hi<lo)continue;++out.tested;if(excludes(n.b)){++out.excluded;out.covered+=std::max(0.,n.hi-std::max(lo,n.lo));continue;}const double mid=n.lo+(n.hi-n.lo)*.5;if(n.depth>=depth||!(mid>n.lo&&mid<n.hi)){out.bands.emplace_back(n.lo,n.hi);continue;}auto h=split(n.b);pending.push_back({mid,n.hi,n.depth+1,h.second});pending.push_back({n.lo,mid,n.depth+1,h.first});}
 return out;
}
}
