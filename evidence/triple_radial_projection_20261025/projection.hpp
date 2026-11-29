#pragma once
#include "lcbinint/magnification/algebraic_boundary/triple/event_surface.hpp"
namespace lcbinint::algebraic_boundary::triple::projection_trial {
using I=surface_detail::I;
inline bool nonsingular(const surface_detail::Tensor& base) {
 std::array<I,7>c{};
 for(int j=0;j<7;++j){c[j]=base.b[0][j];for(int i=1;i<=8;++i){c[j].lo=std::min(c[j].lo,base.b[i][j].lo);c[j].hi=std::max(c[j].hi,base.b[i][j].hi);}}
 std::array<I,6> p{},q{};for(int j=0;j<6;++j){p[j]=I(j+1)*c[j+1];q[j]=I(6-j)*c[j];}
 std::array<std::array<I,5>,5>b{};
 // Bezout(F_t,6F-tF_t) in the homogeneous sextic's projective chart.
 // Both partials have degree five. This avoids a spurious leading-F
 // coefficient factor when a simple root crosses projective infinity.
 for(int i=1;i<=5;++i)for(int j=0;j<i;++j){I d=p[i]*q[j]-p[j]*q[i];for(int k=0;k<i-j;++k)b[i-1-k][j+k]=b[i-1-k][j+k]+d;}
 for(const auto&row:b)for(auto x:row)if(!x.valid())return false;
 auto lower=[](I x){return x.lo>0?x.lo:x.hi<0?-x.hi:0.;};
 for(int k=0;k<5;++k){int pi=k,pj=k;double best=0;for(int i=k;i<5;++i)for(int j=k;j<5;++j)if(lower(b[i][j])>best){best=lower(b[i][j]);pi=i;pj=j;}
  if(!(best>0&&std::isfinite(best)))return false;
  if(pi!=k)std::swap(b[pi],b[k]);if(pj!=k)for(auto&row:b)std::swap(row[pj],row[k]);
  const I inv(interval_detail::down(1/b[k][k].hi),interval_detail::up(1/b[k][k].lo));
  for(int i=k+1;i<5;++i){I f=b[i][k]*inv;for(int j=k+1;j<5;++j){b[i][j]=b[i][j]-f*b[k][j];if(!b[i][j].valid())return false;}}
 }
 return true;
}
struct Result {int tested=0,excluded=0;double covered=0;std::vector<std::pair<double,double>> bands;};
inline Result project(const Geometry&p,double lo,double hi,int depth=9){
 struct Node{double lo,hi;int depth;surface_detail::Tensor coefficients;};
 std::vector<Node>pending{{lo,hi,0,surface_detail::radial_base(lo,hi,p)}};Result out;
 while(!pending.empty()){
  auto n=std::move(pending.back());pending.pop_back();++out.tested;
  if(nonsingular(n.coefficients)){++out.excluded;out.covered+=n.hi-n.lo;continue;}
  const double mid=n.lo+(n.hi-n.lo)*.5;
  if(n.depth>=depth||!(mid>n.lo&&mid<n.hi)){out.bands.emplace_back(n.lo,n.hi);continue;}
  auto halves=surface_detail::split(n.coefficients,0,surface_detail::fraction(mid,n.lo,n.hi));
  pending.push_back({mid,n.hi,n.depth+1,std::move(halves.second)});pending.push_back({n.lo,mid,n.depth+1,std::move(halves.first)});
 }
 return out;
}
}
