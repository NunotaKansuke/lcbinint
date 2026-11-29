#pragma once
#include <limits>
#include <cmath>
#include "lcbinint/magnification/algebraic_boundary/triple/interval.hpp"
namespace ball_trial {
template<class T> struct Ball {
 using Scalar=T;T value=0,error=0;Ball()=default;Ball(double x):value(x){};Ball(T v,T e):value(v),error(e){}
 bool zero()const{return value==0&&error==0;}
 auto interval()const {
  using I=lcbinint::algebraic_boundary::triple::interval_detail::Interval<double>;
  if(!std::isfinite(value)||!std::isfinite(error)||error<0)return I(-INFINITY,INFINITY);
  const T pad=(T(4)*std::numeric_limits<T>::epsilon()*(std::abs(value)+error)+std::numeric_limits<T>::min())*(T(1)+T(16)*std::numeric_limits<T>::epsilon());
  T lo=value-error-pad,hi=value+error+pad;double l=double(lo),h=double(hi);
  if(T(l)>lo)l=std::nextafter(l,-INFINITY);if(T(h)<hi)h=std::nextafter(h,INFINITY);
  return I(l,h);
 }
};
template<class T> Ball<T> operator-(Ball<T>a){return {-a.value,a.error};}
template<class T> Ball<T> operator+(Ball<T>a,Ball<T>b){if(a.zero())return b;if(b.zero())return a;constexpr T e=std::numeric_limits<T>::epsilon();const T v=a.value+b.value;const T r=(a.error+b.error+e*(std::abs(a.value)+std::abs(b.value))+std::numeric_limits<T>::min())*(T(1)+T(16)*e);return {v,r};}
template<class T> Ball<T> operator-(Ball<T>a,Ball<T>b){return a+(-b);}
template<class T> Ball<T> operator*(Ball<T>a,Ball<T>b){if(a.zero()||b.zero())return {};if(a.error==0&&a.value==1)return b;if(b.error==0&&b.value==1)return a;constexpr T e=std::numeric_limits<T>::epsilon();T v=a.value*b.value;T r=(std::abs(a.value)*b.error+std::abs(b.value)*a.error+a.error*b.error+e*std::abs(v)+std::numeric_limits<T>::min())*(T(1)+T(32)*e);return {v,r};}
}
