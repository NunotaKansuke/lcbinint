#pragma once
#include "point_polynomial.hpp"
#include <optional>
#include <vector>
namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail {
// For phi=P6/(rho^2 R^2 D6), angular stationary points are the zeros of
// S10=P6' D6-P6 D6'. The degree-eleven term cancels symbolically. Rounded
// coefficient balls and Bernstein variations certify the proposed brackets;
// an ambiguous sign/budget returns no certificate to the incumbent search.
class AngularStationarity {
 using B=coefficient_ball_detail::Ball<double>;using Poly=std::array<B,11>;
 Poly coefficients_{};
 static int choose(int n,int k){int out=1;for(int j=1;j<=k;++j)out=out*(n-j+1)/j;return out;}
 static int sign(B x){if(!std::isfinite(x.value)||!std::isfinite(x.error)||x.error<0)return 2;return x.value>x.error?1:x.value<-x.error?-1:x.zero()?0:2;}
 static int variations(const Poly& b){int previous=0,count=0;for(auto x:b){const int s=sign(x);if(s==2)return -1;if(!s)continue;if(previous&&s!=previous)++count;previous=s;}return count;}
 static Poly restrict(const Poly& p,double lo,double hi){Poly power{},out{};const B a(lo),width=B(hi)-a;std::array<B,11> ap{},wp{};ap[0]=wp[0]=B(1);for(int j=1;j<=10;++j){ap[j]=ap[j-1]*a;wp[j]=wp[j-1]*width;}
  for(int k=0;k<=10;++k)for(int j=k;j<=10;++j)power[k]=power[k]+p[j]*B(choose(j,k))*ap[j-k]*wp[k];
  const double eps=std::numeric_limits<double>::epsilon();for(int i=0;i<=10;++i)for(int k=0;k<=i;++k){const double ratio=double(choose(i,k))/choose(10,k);out[i]=out[i]+power[k]*B(ratio,4*eps*std::abs(ratio));}return out;
 }
 static std::pair<Poly,Poly> split(Poly b){Poly left{},right{};left[0]=b[0];right[10]=b[10];for(int level=1;level<=10;++level){for(int j=0;j<=10-level;++j)b[j]=(b[j]+b[j+1])*B(.5);left[level]=b[0];right[10-level]=b[10-level];}return {left,right};}
public:
 AngularStationarity(double R,const Geometry& p,const point_polynomial_detail::Cache<double>& cache){
  const B r(R),a(p.a),bx(p.bx),by(p.by);const auto pc=cache.at(R).c;
  const std::array<std::array<B,3>,3> factors{{{B(1),B(0),B(1)},{(r-a)*(r-a),B(0),(r+a)*(r+a)},{(r-bx)*(r-bx)+by*by,B(-4)*r*by,(r+bx)*(r+bx)+by*by}}};
  std::array<B,7> denominator{};denominator[0]=B(1);int degree=0;for(const auto& factor:factors){std::array<B,7> next{};for(int i=0;i<=degree;++i)for(int j=0;j<3;++j)next[i+j]=next[i+j]+denominator[i]*factor[j];denominator=next;degree+=2;}
  for(int i=0;i<=6;++i)for(int j=0;j<=6;++j)if(i!=j)coefficients_[i+j-1]=coefficients_[i+j-1]+B(i-j)*pc[i]*denominator[j];
 }
 std::optional<std::vector<std::array<double,2>>> minimum_brackets(double lo,double hi)const{
  const double pi=std::acos(-1.),eps=std::numeric_limits<double>::epsilon();std::vector<std::array<double,2>> result;int boxes=0;
  double begin=lo;while(begin<hi){const long turn=long(std::floor((begin+pi*.5)/pi));const double basis=turn*pi,end=std::min(hi,basis+pi*.5);if(!(end>begin))return std::nullopt;
   Poly p=coefficients_;if(turn%2){for(int j=0;j<=10;++j)p[j]=j%2?-coefficients_[10-j]:coefficients_[10-j];}
   const double tl=std::tan((begin-basis)*.5),th=std::tan((end-basis)*.5),pad=32*eps*(1+std::abs(tl)+std::abs(th));
   struct Box {double lo,hi;Poly b;};std::vector<Box> stack;stack.push_back({tl-pad,th+pad,restrict(p,tl-pad,th+pad)});
   while(!stack.empty()){if(++boxes>32)return std::nullopt;auto box=std::move(stack.back());stack.pop_back();const int n=variations(box.b);if(n==0)continue;
    if(n==1){const int l=sign(box.b.front()),r=sign(box.b.back());if(l==1&&r==-1)continue;if(l==-1&&r==1){result.push_back({basis+2*std::atan(box.lo),basis+2*std::atan(box.hi)});continue;}}
    const double mid=box.lo+(box.hi-box.lo)*.5;if(!(mid>box.lo&&mid<box.hi))return std::nullopt;auto halves=split(box.b);stack.push_back({mid,box.hi,std::move(halves.second)});stack.push_back({box.lo,mid,std::move(halves.first)});
   }
   begin=end;
  }return result;
 }
};
}
