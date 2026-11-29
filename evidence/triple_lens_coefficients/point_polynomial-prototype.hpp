#pragma once
#include "lcbinint/magnification/algebraic_boundary/triple/geometry.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/coefficient_ball.hpp"
#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif
namespace lcbinint::algebraic_boundary::triple::point_polynomial_detail {
template<class T> struct Poly {
 using B=coefficient_ball_detail::Ball<T>;std::array<B,9> c{};int degree=0;
 Poly()=default;Poly(double x){c[0]=B(x);}
};
template<class T> Poly<T> operator-(Poly<T>a){for(auto&x:a.c)x=-x;return a;}
template<class T> Poly<T> operator+(Poly<T>a,const Poly<T>&b){a.degree=std::max(a.degree,b.degree);for(int i=0;i<=b.degree;++i)a.c[i]=a.c[i]+b.c[i];return a;}
template<class T> Poly<T> operator-(Poly<T>a,const Poly<T>&b){return a+(-b);}
template<class T> Poly<T> operator*(const Poly<T>&a,const Poly<T>&b){Poly<T> r;r.degree=a.degree+b.degree;if(r.degree>8)throw std::logic_error("radial degree");for(int i=0;i<=a.degree;++i)for(int j=0;j<=b.degree;++j)r.c[i+j]=r.c[i+j]+a.c[i]*b.c[j];return r;}
template<class T> struct Cache {
 using B=coefficient_ball_detail::Ball<T>;
 std::array<Poly<T>,7> coefficients;
 Cache()=default;
 Cache(const Geometry&p){Poly<T> R;R.degree=1;R.c[1]=B(1);coefficients=boundary_from_radius(R,p).coefficients;}
 struct Radius {
  std::array<B,7> c;
  int sign(double x,bool chart)const {
   B f=chart?c[0]:c[6];const B t(x);
   for(int i=5;i>=0;--i){B a=chart?c[6-i]:c[i];if(chart && i%2)a=-a;f=f*t+a;}
   if(!std::isfinite(f.value)||!std::isfinite(f.error)||f.error<0)return 0;
   return f.value>f.error?1:f.value<-f.error?-1:0;
  }
 };
 Radius at(double r)const{Radius out;for(int k=0;k<7;++k){const auto&p=coefficients[k];B a=p.c[p.degree];for(int j=p.degree-1;j>=0;--j)a=a*B(r)+p.c[j];out.c[k]=a;}return out;}
};
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
