#pragma once
#include "coefficient_ball.hpp"
#include "event_surface.hpp"
#include "resultant_matrix_terms.hpp"
#include <memory>
#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif
namespace lcbinint::algebraic_boundary::triple::resultant_detail {
// The final polynomial and all root isolation use binary64 intervals.
// Only coefficient formation uses the hardware 64-bit significand tier:
// binary64 coefficient balls cannot separate the nearby discriminant roots.
using OutInterval=surface_detail::I;
using Ball=coefficient_ball_detail::Ball<long double>;using C=coefficient_detail::C<Ball>;
// Before the real determinant, Q has radial degree <=4 and Bezout
// products have degree <=8. Only the final real polynomial needs degree 28.
struct Poly {std::array<C,9>c{};int degree=0;Poly()=default;Poly(double x){c[0]=C{Ball(x)};}Poly(C x){c[0]=x;}};
inline Poly operator-(Poly a){for(int i=0;i<=a.degree;++i)a.c[i]={-a.c[i].re,-a.c[i].im};return a;}
inline Poly operator+(Poly a,const Poly&b){a.degree=std::max(a.degree,b.degree);for(int i=0;i<=b.degree;++i)a.c[i]=a.c[i]+b.c[i];return a;}
inline Poly operator-(Poly a,const Poly&b){return a+(-b);}
inline Poly operator*(const Poly&a,const Poly&b){Poly r;r.degree=a.degree+b.degree;if(r.degree>8)throw std::logic_error("resultant intermediate degree");for(int i=0;i<=a.degree;++i)for(int j=0;j<=b.degree;++j)r.c[i+j]=r.c[i+j]+a.c[i]*b.c[j];return r;}
struct RealPoly {std::array<Ball,29> c{};int degree=0;RealPoly()=default;RealPoly(Ball x){c[0]=x;}};
inline RealPoly operator-(RealPoly a){for(int i=0;i<=a.degree;++i)a.c[i]=-a.c[i];return a;}
inline RealPoly operator+(RealPoly a,const RealPoly&b){a.degree=std::max(a.degree,b.degree);for(int i=0;i<=b.degree;++i)a.c[i]=a.c[i]+b.c[i];return a;}
// Each coefficient is a short dot product. Accumulate its propagated
// input uncertainty and centre-rounding bound once, rather than inflating
// a Ball for every multiply and every add. With n <= 29, 2n+2 eps
// bounds the rounded centre dot product; 64n eps also covers all positive
// uncertainty/magnitude accumulations and the final bound construction.
inline RealPoly operator*(const RealPoly&a,const RealPoly&b){
 RealPoly r;r.degree=a.degree+b.degree;
 if(r.degree>28)throw std::logic_error("real determinant degree");
 using T=typename Ball::Scalar;constexpr T eps=std::numeric_limits<T>::epsilon();
 for(int k=0;k<=r.degree;++k){
  T value=0,uncertainty=0,magnitude=0;int count=0;
  const int first=std::max(0,k-b.degree),last=std::min(a.degree,k);
  for(int i=first;i<=last;++i){
   const auto&x=a.c[i];const auto&y=b.c[k-i];
   if(x.zero() || y.zero())continue;
   const T product=x.value*y.value;
   value+=product;magnitude+=std::abs(product);
   uncertainty+=std::abs(x.value)*y.error+std::abs(y.value)*x.error+x.error*y.error;
   ++count;
  }
  if(count)r.c[k]=Ball(value,(uncertainty+T(2*count+2)*eps*magnitude+
      T(8*count)*std::numeric_limits<T>::min())*(T(1)+T(64*count)*eps));
 }
 return r;
}
using Coefficients=std::array<OutInterval,29>;
// Source dependence is quadratic before the Bezout determinant. Prepare
// the four exact polynomial bases once per lens geometry, with error balls.
struct LensBasis {
 std::array<double,5> identity;
 std::array<Poly,7> constant{},x{},y{},disk{};
 explicit LensBasis(const Geometry&p):identity{p.m1,p.m2,p.a,p.bx,p.by} {
  Poly s;s.degree=1;s.c[1]=C{Ball(1)};
  const Poly a(C{Ball(p.a)}),b(C{Ball(p.bx),Ball(p.by)}),bc(C{Ball(p.bx),-Ball(p.by)});
  const Poly m0(C{Ball(1)-Ball(p.m1)-Ball(p.m2)}),m1(p.m1),m2(p.m2),imaginary(C{Ball(0),Ball(1)});
  std::array<Poly,3>A{s*s,-s*(a+bc),a*bc},B{a*b,-(a+b),Poly(1)};
  std::array<Poly,4>N{},M{};
  for(int i=0;i<3;++i){N[i+1]=N[i+1]+(s-m0)*A[i];M[i]=M[i]+(s-m0)*B[i];}
  N[1]=N[1]-s*s*(m1+m2);N[2]=N[2]+s*(m1*bc+m2*a);M[1]=M[1]+m1*b+m2*a;M[2]=M[2]-m1-m2;
  for(int i=0;i<4;++i)for(int j=0;j<4;++j)constant[i+j]=constant[i+j]-N[i]*M[j];
  std::array<Poly,7>w{},wc{};
  for(int i=0;i<3;++i)for(int j=0;j<4;++j)w[i+j]=w[i+j]+s*A[i]*M[j];
  for(int i=0;i<4;++i)for(int j=0;j<3;++j)wc[i+j+1]=wc[i+j+1]+N[i]*B[j];
  for(int i=0;i<3;++i)for(int j=0;j<3;++j)disk[i+j+1]=disk[i+j+1]+s*A[i]*B[j];
  for(int i=0;i<7;++i){x[i]=w[i]+wc[i];y[i]=imaginary*(w[i]-wc[i]);}
 }
};
// Polarize the quadratic Bezout construction in the four source scalars
// (1, X, Y, rho^2-X^2-Y^2). All ten matrix coefficients depend only on lenses.
struct MatrixBasis {
 std::array<double,5> identity;
 using Entry=std::array<Ball,9>;
 std::array<std::array<std::array<Entry,5>,5>,10> coefficients{};
 explicit MatrixBasis(const Geometry&p):identity{p.m1,p.m2,p.a,p.bx,p.by} {
  const LensBasis base(p);
  const std::array<const std::array<Poly,7>*,4> q{{&base.constant,&base.x,&base.y,&base.disk}};
  int degrees[4][7];
  for(int h=0;h<4;++h)for(int i=0;i<7;++i){
   int degree=(*q[h])[i].degree;
   while(degree>=0 && (*q[h])[i].c[degree].re.zero() && (*q[h])[i].c[degree].im.zero())--degree;
   degrees[h][i]=degree;
  }
  constexpr int weight[5]={2,3,4,3,2};
  int term=0;
  for(int a=0;a<4;++a)for(int b=a;b<4;++b,++term){
   std::array<Poly,49> products;std::array<bool,49> valid{};
   auto multiply=[&](int h,int i,int k,int j) {
    Poly result;const int da=degrees[h][i],db=degrees[k][j];
    if(da<0 || db<0)return result;
    result.degree=da+db;
    if(result.degree>8)throw std::logic_error("resultant basis product degree");
    for(int x=0;x<=da;++x)for(int y=0;y<=db;++y)
     result.c[x+y]=result.c[x+y]+(*q[h])[i].c[x]*(*q[k])[j].c[y];
    return result;
   };
   auto product=[&](int i,int j)->const Poly& {
    const int index=7*i+j;
    if(!valid[index]){
     products[index]=multiply(a,i,b,j);
     if(a!=b)products[index]=products[index]+multiply(b,i,a,j);
     valid[index]=true;
    }
    return products[index];
   };
   int entry=0;
   for(int i=0;i<5;++i)for(int j=i;j<5;++j,++entry){
    auto&raw=coefficients[term][i][j];const int degree=weight[i]+weight[j];
    for(int k=matrix_term_starts[entry];k<matrix_term_starts[entry+1];++k){
     const auto&t=matrix_terms[k];const auto&value=product(t.a,t.b);
     const Ball scale(t.coefficient);const int last=std::min(degree,value.degree-t.shift);
     for(int n=0;n<=last;++n){const auto&z=value.c[n+t.shift];
      raw[n]=raw[n]+scale*(t.imaginary?z.im:z.re);
     }
    }
   }
  }
 }
};
inline const MatrixBasis* matrix_basis(const Geometry&p) {
 // Keep the existing one-shot route cheap. Build a geometry-only basis
 // only after the lens has actually been reused; source and rho may vary.
 struct Cache {std::array<double,5> identity{};unsigned visits=0;std::unique_ptr<MatrixBasis> basis;};
 thread_local Cache cached;
 const std::array<double,5> identity{p.m1,p.m2,p.a,p.bx,p.by};
 if(!cached.visits || cached.identity!=identity){cached.identity=identity;cached.visits=1;cached.basis.reset();return nullptr;}
 if(!cached.basis && ++cached.visits>=4)cached.basis=std::make_unique<MatrixBasis>(p);
 return cached.basis.get();
}
inline std::array<Ball,29> support_raw_direct(const Geometry&p,double lo,double hi){
 Poly s;s.degree=1;s.c[1]=C{Ball(1)};
 const Poly a(C{Ball(p.a)}),b(C{Ball(p.bx),Ball(p.by)}),bc(C{Ball(p.bx),-Ball(p.by)}),w(C{Ball(p.X),Ball(p.Y)}),wc(C{Ball(p.X),-Ball(p.Y)});
 const Poly m0(C{Ball(1)-Ball(p.m1)-Ball(p.m2)}),m1(p.m1),m2(p.m2),rho2(C{Ball(p.rho)*Ball(p.rho)});
 // With s=R^2 and z the complex image coordinate:
 // Q = rho^2*s*z*A*B - N*M, where g=N/(s*A), conjugate(g)=M/(z*B).
 // This sextic is R^3 times the boundary Laurent polynomial at z/R.
 std::array<Poly,3>A{s*s,-s*(a+bc),a*bc},B{a*b,-(a+b),Poly(1)};
 std::array<Poly,4>N{},M{};
 for(int i=0;i<3;++i){N[i]=N[i]-s*w*A[i];N[i+1]=N[i+1]+(s-m0)*A[i];M[i]=M[i]+(s-m0)*B[i];M[i+1]=M[i+1]-wc*B[i];}
 N[1]=N[1]-s*s*(m1+m2);N[2]=N[2]+s*(m1*bc+m2*a);M[1]=M[1]+m1*b+m2*a;M[2]=M[2]-m1-m2;
 std::array<Poly,7>q{};for(int i=0;i<4;++i)for(int j=0;j<4;++j)q[i+j]=q[i+j]-N[i]*M[j];
 for(int i=0;i<3;++i)for(int j=0;j<3;++j)q[i+j+1]=q[i+j+1]+rho2*s*A[i]*B[j];
 std::array<Poly,6>u{},v{};for(int i=0;i<6;++i){u[i]=Poly(i+1)*q[i+1];v[i]=Poly(6-i)*q[i];}
 // Bezout(Q_z, 6Q-zQ_z) includes projective infinity correctly.
 // Its determinant is -6^4 times the homogeneous sextic discriminant.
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
   for(int n=0;n<=degree;++n){const C z=bezout[k][l].c[n+shift];Ball v=ph==0?z.re:ph==1?-z.im:ph==2?-z.re:z.im;raw.c[n]=raw.c[n]+v;}
  }
  RealPoly current(raw.c[degree]);
  for(int step=1;step<=degree;++step){RealPoly next;next.degree=step;
   for(int k=0;k<=step;++k){if(k<step)next.c[k]=next.c[k]+current.c[k]*Ball(lo);if(k)next.c[k]=next.c[k]+current.c[k-1]*Ball(hi);next.c[k]=next.c[k]+raw.c[degree-step]*Ball(angular_detail::choose(step,k));}current=next;
  }matrix[i][j]=matrix[j][i]=current;
 }
 // Subset determinant: all products contributing to a state have the
 // same weighted degree, so no coefficient-basis conversion is needed.
 std::array<RealPoly,32>det;det[0]=RealPoly(Ball(1));
 // Apply the same row/column permutation: determinant sign is unchanged.
 // Low-degree rows first minimize weighted convolution work (5910 versus
 // 6714 coefficient products for the original order).
 constexpr int order[5]={0,1,4,3,2};
 for(unsigned mask=0;mask<31;++mask){const int row=order[__builtin_popcount(mask)];for(int j=0;j<5;++j)if(!(mask&(1u<<j))){auto term=det[mask]*matrix[row][order[j]];if(__builtin_popcount(mask>>(j+1))%2)term=-term;det[mask|(1u<<j)]=det[mask|(1u<<j)]+term;}}
 std::array<Ball,29> out{};for(int i=0;i<29;++i)out[i]=det[31].c[i];return out;
}
inline std::array<Ball,29> support_raw(const Geometry&p,double lo,double hi){
 const auto*prepared=matrix_basis(p);
 if(!prepared)return support_raw_direct(p,lo,hi);
 const auto&basis=*prepared;
 const std::array<Ball,4> source{{Ball(1),Ball(p.X),Ball(p.Y),Ball(p.rho)*Ball(p.rho)-Ball(p.X)*Ball(p.X)-Ball(p.Y)*Ball(p.Y)}};
 std::array<Ball,10> monomials;int term=0;
 for(int a=0;a<4;++a)for(int b=a;b<4;++b)monomials[term++]=source[a]*source[b];
 constexpr int weight[5]={2,3,4,3,2};
 std::array<std::array<RealPoly,5>,5>matrix{};
 for(int i=0;i<5;++i)for(int j=i;j<5;++j){
  const int degree=weight[i]+weight[j];RealPoly raw;raw.degree=degree;
  for(int h=0;h<10;++h)for(int n=0;n<=degree;++n)raw.c[n]=raw.c[n]+monomials[h]*basis.coefficients[h][i][j][n];
  RealPoly current(raw.c[degree]);
  for(int step=1;step<=degree;++step){RealPoly next;next.degree=step;
   for(int k=0;k<=step;++k){if(k<step)next.c[k]=next.c[k]+current.c[k]*Ball(lo);if(k)next.c[k]=next.c[k]+current.c[k-1]*Ball(hi);next.c[k]=next.c[k]+raw.c[degree-step]*Ball(angular_detail::choose(step,k));}current=next;
  }matrix[i][j]=matrix[j][i]=current;
 }
 // Subset determinant: all products contributing to a state have the
 // same weighted degree, so no coefficient-basis conversion is needed.
 std::array<RealPoly,32>det;det[0]=RealPoly(Ball(1));
 // Apply the same row/column permutation: determinant sign is unchanged.
 // Low-degree rows first minimize weighted convolution work (5910 versus
 // 6714 coefficient products for the original order).
 constexpr int order[5]={0,1,4,3,2};
 for(unsigned mask=0;mask<31;++mask){const int row=order[__builtin_popcount(mask)];for(int j=0;j<5;++j)if(!(mask&(1u<<j))){auto term=det[mask]*matrix[row][order[j]];if(__builtin_popcount(mask>>(j+1))%2)term=-term;det[mask|(1u<<j)]=det[mask|(1u<<j)]+term;}}
 std::array<Ball,29> out{};for(int i=0;i<29;++i)out[i]=det[31].c[i];return out;
}
// Direct homogeneous construction avoids forming badly cancelling power
// coefficients of the degree-28 resultant. Divide the binomial scaling only
// after the determinant; subsequent subdivision is ordinary binary64.
inline Coefficients bernstein(const Geometry&p,double lo,double hi){
 const auto raw=support_raw(p,lo,hi);Coefficients out;
 for(int i=0;i<29;++i){using T=typename Ball::Scalar;const T v=T(1)/T(angular_detail::choose(28,i));
  out[i]=(raw[i]*Ball(v,4*std::numeric_limits<T>::epsilon()*std::abs(v))).interval();}
 return out;
}
inline bool excludes(const Coefficients&b){bool pos=true,neg=true;for(auto x:b){if(!x.valid())return false;pos=pos&&x.lo>0;neg=neg&&x.hi<0;if(!pos&&!neg)return false;}return pos||neg;}
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"))) inline std::pair<Coefficients,Coefficients>
split_wide(const Coefficients& work){
 Coefficients left{},right{};left[0]=work.front();right[28]=work.back();
 // Four signed interval pairs per vector, plus padding for the last shifted load.
 alignas(64) double net[64]{};
 for(int j=0;j<=28;++j)_mm_store_pd(net+2*j,interval_detail::signed_endpoints(work[j]));
 const auto one=_mm512_set1_epi64(1);
 for(int k=1;k<=28;++k){
  for(int j=0;j<=28-k;j+=4){
   const auto sum=_mm512_add_pd(_mm512_load_pd(net+2*j),_mm512_loadu_pd(net+2*j+2));
   const auto mid=_mm512_mul_pd(sum,_mm512_set1_pd(.5));
   const auto bits=_mm512_castpd_si512(mid);
   const auto negative=_mm512_cmp_epi64_mask(bits,_mm512_setzero_si512(),_MM_CMPINT_LT);
   auto next=_mm512_mask_sub_epi64(_mm512_add_epi64(bits,one),negative,bits,one);
   next=_mm512_mask_mov_epi64(next,_mm512_cmp_pd_mask(mid,_mm512_setzero_pd(),_CMP_EQ_OQ),one);
   _mm512_store_pd(net+2*j,_mm512_castsi512_pd(next));
  }
  left[k]=interval_detail::endpoints(_mm_load_pd(net));
  right[28-k]=interval_detail::endpoints(_mm_load_pd(net+2*(28-k)));
 }
 return {left,right};
}
#endif
inline std::pair<Coefficients,Coefficients> split(Coefficients work){
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
 if(__builtin_cpu_supports("avx512f"))return split_wide(work);
#endif
 Coefficients left{},right{};left[0]=work[0];right[28]=work[28];
#if defined(__SSE2__)
 __m128d net[29];
 for(int j=0;j<=28;++j)net[j]=interval_detail::signed_endpoints(work[j]);
 for(int k=1;k<=28;++k){
  for(int j=0;j<=28-k;++j)net[j]=interval_detail::packed_up(_mm_mul_pd(_mm_add_pd(net[j],net[j+1]),_mm_set1_pd(.5)));
  left[k]=interval_detail::endpoints(net[0]);right[28-k]=interval_detail::endpoints(net[28-k]);
 }
#else
 for(int k=1;k<=28;++k){for(int j=0;j<=28-k;++j)work[j]=surface_detail::bounded_midpoint(work[j],work[j+1]);left[k]=work[0];right[28-k]=work[28-k];}
#endif
 return {left,right};
}
}
#if defined(__GNUC__)
#pragma GCC pop_options
#endif
