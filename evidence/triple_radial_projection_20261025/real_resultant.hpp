#pragma once
#include "ball.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/event_surface.hpp"
namespace lcbinint::algebraic_boundary::triple::real_resultant_trial {
using OutInterval=surface_detail::I;using I=ball_trial::Ball<long double>;using C=coefficient_detail::C<I>;
struct Poly {std::array<C,29>c{};int degree=0;Poly()=default;Poly(double x){c[0]=C{I(x)};}Poly(C x){c[0]=x;}};
inline Poly operator-(Poly a){for(int i=0;i<=a.degree;++i)a.c[i]={-a.c[i].re,-a.c[i].im};return a;}
inline Poly operator+(Poly a,const Poly&b){a.degree=std::max(a.degree,b.degree);for(int i=0;i<=b.degree;++i)a.c[i]=a.c[i]+b.c[i];return a;}
inline Poly operator-(Poly a,const Poly&b){return a+(-b);}
inline Poly operator*(const Poly&a,const Poly&b){Poly r;r.degree=a.degree+b.degree;if(r.degree>28)throw std::logic_error("resultant degree");for(int i=0;i<=a.degree;++i)for(int j=0;j<=b.degree;++j)r.c[i+j]=r.c[i+j]+a.c[i]*b.c[j];return r;}
struct RealPoly {std::array<I,29> c{};int degree=0;RealPoly()=default;RealPoly(I x){c[0]=x;}};
inline RealPoly operator-(RealPoly a){for(int i=0;i<=a.degree;++i)a.c[i]=-a.c[i];return a;}
inline RealPoly operator+(RealPoly a,const RealPoly&b){a.degree=std::max(a.degree,b.degree);for(int i=0;i<=b.degree;++i)a.c[i]=a.c[i]+b.c[i];return a;}
inline RealPoly operator*(const RealPoly&a,const RealPoly&b){RealPoly r;r.degree=a.degree+b.degree;if(r.degree>28)throw std::logic_error("real determinant degree");for(int i=0;i<=a.degree;++i)if(!a.c[i].zero())for(int j=0;j<=b.degree;++j)if(!b.c[j].zero())r.c[i+j]=r.c[i+j]+a.c[i]*b.c[j];return r;}
using Coefficients=std::array<OutInterval,29>;
inline std::array<I,29> support_raw(const Geometry&p,double lo,double hi){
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
 // B/s^(r_i+r_j) has conjugate reversal symmetry. The constant
 // congruence with paired real/imaginary basis makes it real symmetric;
 // det(U)^2=16. Paired coordinates have identical degree weights.
 const int valuation[5]={2,1,0,0,0},weight[5]={2,3,4,3,2};
 int phase[5][5];for(auto&row:phase)for(auto&x:row)x=-1;
 phase[0][0]=phase[4][0]=phase[1][1]=phase[3][1]=phase[2][2]=0;
 phase[0][4]=phase[1][3]=1;phase[4][4]=phase[3][3]=3;
 std::array<std::array<RealPoly,5>,5>matrix{};
 for(int i=0;i<5;++i)for(int j=i;j<5;++j){
  const int degree=weight[i]+weight[j];RealPoly raw;raw.degree=degree;
  for(int k=0;k<5;++k)if(phase[k][i]>=0)for(int l=0;l<5;++l)if(phase[l][j]>=0){
   const int shift=valuation[k]+valuation[l],ph=(phase[k][i]+phase[l][j])%4;
   for(int n=0;n<=degree;++n){const C z=bezout[k][l].c[n+shift];I v=ph==0?z.re:ph==1?-z.im:ph==2?-z.re:z.im;raw.c[n]=raw.c[n]+v;}
  }
  RealPoly current(raw.c[degree]);
  for(int step=1;step<=degree;++step){RealPoly next;next.degree=step;
   for(int k=0;k<=step;++k){if(k<step)next.c[k]=next.c[k]+current.c[k]*I(lo);if(k)next.c[k]=next.c[k]+current.c[k-1]*I(hi);next.c[k]=next.c[k]+raw.c[degree-step]*I(angular_detail::choose(step,k));}current=next;
  }matrix[i][j]=matrix[j][i]=current;
 }
 std::array<RealPoly,32>det;det[0]=RealPoly(I(1));
 for(unsigned mask=0;mask<31;++mask){const int row=__builtin_popcount(mask);for(int j=0;j<5;++j)if(!(mask&(1u<<j))){auto term=det[mask]*matrix[row][j];if(__builtin_popcount(mask>>(j+1))%2)term=-term;det[mask|(1u<<j)]=det[mask|(1u<<j)]+term;}}
 std::array<I,29> out{};for(int i=0;i<29;++i)out[i]=det[31].c[i];return out;
}
inline Coefficients bernstein(const Geometry&p,double lo,double hi){
 const auto raw=support_raw(p,lo,hi);Coefficients out;
 for(int i=0;i<29;++i){using T=typename I::Scalar;const T v=T(1)/T(angular_detail::choose(28,i));
  out[i]=(raw[i]*I(v,4*std::numeric_limits<T>::epsilon()*std::abs(v))).interval();}
 return out;
}
inline bool excludes(const Coefficients&b){bool pos=true,neg=true;for(auto x:b){if(!x.valid())return false;pos=pos&&x.lo>0;neg=neg&&x.hi<0;if(!pos&&!neg)return false;}return pos||neg;}
inline std::pair<Coefficients,Coefficients> split(Coefficients work){Coefficients left{},right{};left[0]=work[0];right[28]=work[28];for(int k=1;k<=28;++k){for(int j=0;j<=28-k;++j)work[j]=surface_detail::bounded_midpoint(work[j],work[j+1]);left[k]=work[0];right[28-k]=work[28-k];}return {left,right};}
struct Result {int tested=0,excluded=0;double covered=0;std::vector<std::pair<double,double>>bands;};
inline Result isolate(Coefficients b,double lo,double hi,int depth){
 struct Node{unsigned index;int depth;Coefficients b;};std::vector<Node>pending{{0,0,b}};Result out;
 while(!pending.empty()){auto n=std::move(pending.back());pending.pop_back();++out.tested;
  const OutInterval width=OutInterval(hi)-OutInterval(lo);
  const auto left=OutInterval(lo)+width*OutInterval(std::ldexp(double(n.index),-n.depth));
  const auto right=OutInterval(lo)+width*OutInterval(std::ldexp(double(n.index+1),-n.depth));
  if(excludes(n.b)){++out.excluded;out.covered+=right.hi-left.lo;continue;}
  if(n.depth>=depth){out.bands.emplace_back(left.lo,right.hi);continue;}
  auto h=split(n.b);pending.push_back({2*n.index+1,n.depth+1,h.second});pending.push_back({2*n.index,n.depth+1,h.first});
 }return out;
}
inline Result project(const Geometry&p,double rlo,double rhi,int depth){
 const double lo=interval_detail::down(rlo*rlo),hi=interval_detail::up(rhi*rhi);return isolate(bernstein(p,lo,hi),lo,hi,depth);
}
}
