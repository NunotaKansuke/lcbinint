#pragma once
#include "point_polynomial-prototype.hpp"
namespace lcbinint::algebraic_boundary::triple::point_polynomial_detail {
template<class T> struct LensCache {
 using P=Poly<T>;using B=coefficient_ball_detail::Ball<T>;using C=coefficient_detail::C<P>;
 std::array<double,5> identity;
 std::array<std::array<P,7>,4> basis{};
 static std::array<P,7> transform(const std::array<C,4>& h) {
  std::array<P,7> result{};
  for(int k=0;k<4;++k) {
   std::array<C,7> poly{};poly[0]=C{P(1)};int degree=0;
   for(int i=0;i<2*k;++i){std::array<C,7> next{};for(int j=0;j<=degree;++j){next[j]=next[j]+poly[j];next[j+1]=next[j+1]+C{P(0),P(1)}*poly[j];}poly=next;++degree;}
   for(int i=0;i<3-k;++i){std::array<C,7> next{};for(int j=0;j<=degree;++j){next[j]=next[j]+poly[j];next[j+2]=next[j+2]+poly[j];}poly=next;degree+=2;}
   for(int j=0;j<7;++j)result[j]=result[j]+P(k?2:1)*(h[k]*poly[j]).re;
  }
  return result;
 }
 explicit LensCache(const Geometry&p):identity{p.m1,p.m2,p.a,p.bx,p.by} {
  auto lens=p;lens.X=lens.Y=lens.rho=0;P R;R.degree=1;R.c[1]=B(1);const auto b=boundary_from_radius(R,lens);
  const auto& n=b.numerator;const auto& d=b.denominator;std::array<C,4> base{},area{},crossx{},crossy{};
  for(int k=0;k<4;++k) {
   C a{},c{};
   for(int j=0;j+k<4;++j)base[k]=base[k]-n[j+k]*coefficient_detail::conj(n[j]);
   for(int j=0;j+k<3;++j)area[k]=area[k]+d[j+k]*coefficient_detail::conj(d[j]);
   for(int j=0;j<3 && j+k<4;++j)a=a+n[j+k]*coefficient_detail::conj(d[j]);
   for(int j=0;j<4 && j+k<3;++j)c=c+d[j+k]*coefficient_detail::conj(n[j]);
   crossx[k]=a+c;crossy[k]=C{P(0),P(1)}*(c-a);
  }
  basis={transform(base),transform(area),transform(crossx),transform(crossy)};
 }
 Cache<T> query(const Geometry&p)const {
  if(identity!=std::array<double,5>{p.m1,p.m2,p.a,p.bx,p.by})throw std::invalid_argument("lens coefficient identity");
  Cache<T> result;const B x(p.X),y(p.Y),area=B(p.rho)*B(p.rho)-x*x-y*y;
  for(int k=0;k<7;++k) {
   auto& out=result.coefficients[k];out.degree=std::max({basis[0][k].degree,basis[1][k].degree,basis[2][k].degree,basis[3][k].degree});
   for(int i=0;i<=out.degree;++i)out.c[i]=basis[0][k].c[i]+basis[1][k].c[i]*area+basis[2][k].c[i]*x+basis[3][k].c[i]*y;
  }
  return result;
 }
};
}
