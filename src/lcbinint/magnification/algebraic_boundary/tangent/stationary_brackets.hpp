#pragma once
#include "../exact_radial_support.hpp"
#include "d14_real_sturm.hpp"
namespace lcbinint::algebraic_boundary::tangent::geometry_experiment {

// The derivative in Bernstein form uses adjacent differences. Isolate all its
// positive roots once and share their certified enclosures between bands.
class StationaryBrackets {
 using I=positive_detail::Interval<__float128>;
 using Integer=exact_support_detail::Integer;
 std::vector<I> roots_;
 double maximum_=0;

 static I enclose(const Integer& value) {
  if(value==0)return {};
  const Integer magnitude=value<0?-value:value;
  const int shift=std::max(0,int(boost::multiprecision::msb(magnitude))-111);
  const auto top=(magnitude>>shift).convert_to<unsigned __int128>();
  const __float128 lo=scalbnq(__float128(top),shift);
  const __float128 hi=shift?scalbnq(__float128(top+1),shift):lo;
  return value<0?I(-hi,-lo):I(lo,hi);
 }
 static bool refine(const exact_support_detail::BernsteinBox<13>& box,I& root) {
  if(box.lo==box.hi){root=I(box.lo);return true;}
  if(box.b.front()==0 || box.b.back()==0 || (box.b.front()>0)==(box.b.back()>0))return false;
  std::array<I,14> coeff;
  std::array<long double,14> approx;
  int choose=1;
  for(int k=0;k<=13;++k) {
   coeff[k]=enclose(box.b[k]*choose);
   if(!coeff[k].valid())return false;
   approx[k]=static_cast<long double>(coeff[k].lo);
   if(!std::isfinite(approx[k]))return false;
   choose=choose*(13-k)/(k+1);
  }
  // Divide the Bernstein sum by the larger of u^13 and (1-u)^13.
  // The divisor is positive in the interior and the Horner argument <= 1.
  const bool left_positive=box.b.front()>0;
  long double lo=0,hi=1;
  for(int it=0;it<68;++it) {
   const long double u=(lo+hi)/2;
   if(u==lo || u==hi)break;
   const bool reverse=u>.5L;
   const long double z=reverse?(1-u)/u:u/(1-u);
   long double f=approx[reverse?0:13];
   for(int j=1;j<=13;++j)f=f*z+approx[reverse?j:13-j];
   if((f>0)==left_positive)lo=u;else hi=u;
  }
  const __float128 a=box.lo,b=box.hi,mid=a+(b-a)*((lo+hi)/2);
  const __float128 pad=5e-19Q*fabsq(mid);
  root={fmaxq(a,mid-pad),fminq(b,mid+pad)};
  auto sign=[&](__float128 v) {
   if(v==a)return left_positive?1:-1;
   if(v==b)return left_positive?-1:1;
   const I dl=I(v,v)-I(a,a),dr=I(b,b)-I(v,v);
   const bool reverse=dl.lo>dr.lo;
   const I num=reverse?dr:dl,den=reverse?dl:dr;
   if(!(den.lo>0 && num.lo>=0))return 2;
   const I z(positive_detail::down(num.lo/den.hi),positive_detail::up(num.hi/den.lo));
   I f=coeff[reverse?0:13];
   for(int j=1;j<=13;++j)f=f*z+coeff[reverse?j:13-j];
   return f.sign();
  };
  return sign(root.lo)==(left_positive?1:-1) && sign(root.hi)==(left_positive?-1:1);
 }
public:
 explicit StationaryBrackets(const PrimaryFrame& p) {
  exact_support_detail::Box value;
  if(!exact_support_detail::make_radial_bernstein_box({p.a,p.m0,p.X,p.Y,p.rho},value))return;
  exact_support_detail::BernsteinBox<13> derivative;
  derivative.hi=value.hi;
  for(int i=0;i<=13;++i)derivative.b[i]=value.b[i+1]-value.b[i];
  auto isolated=exact_support_detail::isolate_bernstein(std::move(derivative));
  if(!isolated.completed)return;
  for(const auto& box:isolated.boxes) {
   I root;
   if(!refine(box,root))return;
   roots_.push_back(root);
  }
  maximum_=value.hi;
 }
 bool inside(__float128 lo,__float128 hi,std::vector<__float128>& values)const {
  if(lo<0 || hi>maximum_ || !(maximum_>0))return false;
  values.clear();
  for(auto root:roots_) {
   if(root.hi<lo || root.lo>hi)continue;
   if(root.lo<=lo || root.hi>=hi)return false;
   values.push_back((root.lo+root.hi)/2);
  }
  return true;
 }
};
}
