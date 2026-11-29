#pragma once
#include "lcbinint/magnification/algebraic_boundary/exact_radial_support.hpp"
namespace bounded_bernstein_experiment {
using namespace lcbinint::algebraic_boundary;
namespace exact=lcbinint::algebraic_boundary::exact_support_detail;
using Fixed=boost::multiprecision::number<boost::multiprecision::cpp_int_backend<256,256,boost::multiprecision::signed_magnitude,boost::multiprecision::checked,void>>;
struct Bound {Fixed lo=0,hi=0;int sign()const{return lo>0?1:hi<0?-1:lo==0&&hi==0?0:2;}};
inline Fixed floor_div(Fixed x,int bits){if(!bits)return x;const Fixed mask=(Fixed(1)<<bits)-1;return x<0?-((-x+mask)>>bits):Fixed(x>>bits);}
inline Fixed ceil_div(Fixed x,int bits){return -floor_div(-x,bits);}
struct Box {double lo=0,hi=0;std::array<Bound,15>b;int count=0;};
struct Result {bool completed=false;int nodes=0;std::vector<Box> boxes;};
inline int variations(const std::array<Bound,15>& b){int last=0,n=0;for(const auto& x:b){int s=x.sign();if(s==2)return -1;if(s){n+=last&&last!=s;last=s;}}return n;}
inline std::pair<Box,Box> split(const Box& box){
 Box a,b;const double mid=.5*(box.lo+box.hi);a.lo=box.lo;a.hi=b.lo=mid;b.hi=box.hi;
 a.b[0]=box.b[0];b.b[14]=box.b[14];auto work=box.b;
 for(int k=1;k<=14;++k){for(int j=0;j<=14-k;++j){work[j].lo+=work[j+1].lo;work[j].hi+=work[j+1].hi;}
  a.b[k]={floor_div(work[0].lo,k),ceil_div(work[0].hi,k)};
  b.b[14-k]={floor_div(work[14-k].lo,k),ceil_div(work[14-k].hi,k)};
 }
 a.count=variations(a.b);b.count=variations(b.b);return {std::move(a),std::move(b)};
}
inline exact::Box initial(const PrimaryFrame& pf){
 auto polynomial=positive_detail::polynomial<exact::Dyadic>(pf);const int power=exact::radial_domain_power(pf);exact::Box first;first.hi=std::ldexp(1.,power);
 int base=0;for(int k=0;k<=14;++k)if(polynomial.c[k].n!=0)base=std::min(base,polynomial.c[k].e+power*k);
 constexpr int binomial[15]={1,14,91,364,1001,2002,3003,3432,3003,2002,1001,364,91,14,1};
 for(int i=0;i<=14;++i){int choose=1;for(int k=0;k<=i;++k){if(k)choose=choose*(i-k+1)/k;exact::Integer term=polynomial.c[k].n;term<<=polynomial.c[k].e+power*k-base;first.b[i]+=term*(24024/binomial[k])*choose;}}
 return first;
}
inline Result isolate_box(const exact::Box& source,int precision=128){
 Result out;if(precision<32||precision>224)return out;
 int magnitude=0;
 for(const auto& x:source.b)if(x!=0)magnitude=std::max(magnitude,int(boost::multiprecision::msb(x<0?-x:x))+1);
 const int drop=std::max(0,magnitude-precision);Box first;first.lo=source.lo;first.hi=source.hi;
 for(int i=0;i<=14;++i){const auto x=source.b[i];const bool negative=x<0;const exact::Integer value=negative?-x:x;const exact::Integer q=value>>drop;const bool lost=(q<<drop)!=value;const Fixed lower(q),upper(q+(lost?1:0));first.b[i]=negative?Bound{-upper,-lower}:Bound{lower,upper};}
 first.count=variations(first.b);const double vmax=first.hi;std::vector<Box> pending;pending.push_back(std::move(first));
 while(!pending.empty()){
  if(++out.nodes>2048)return out;auto b=std::move(pending.back());pending.pop_back();
  if(b.count<0||b.b[0].sign()==0||b.b[14].sign()==0)return out;
  if(b.count==0)continue;if(b.count==1){out.boxes.push_back(std::move(b));continue;}
  const double mid=.5*(b.lo+b.hi);if(!(mid>b.lo&&mid<b.hi))return out;auto children=split(b);pending.push_back(std::move(children.second));pending.push_back(std::move(children.first));
 }
 std::sort(out.boxes.begin(),out.boxes.end(),[](const Box&a,const Box&b){return a.lo<b.lo;});
 auto refine=[](Box& b){const double mid=.5*(b.lo+b.hi);if(!(mid>b.lo&&mid<b.hi))return false;auto children=split(b);if(children.first.count<0||children.second.count<0||children.first.b[14].sign()==0)return false;if(children.first.count==1)b=std::move(children.first);else if(children.second.count==1)b=std::move(children.second);else return false;return true;};
 for(std::size_t i=1;i<out.boxes.size();++i)for(int k=0;out.boxes[i-1].hi>=out.boxes[i].lo;++k){if(k==64||!refine(out.boxes[i-1])||!refine(out.boxes[i]))return out;}
 for(auto& b:out.boxes)for(int k=0;b.lo==0||b.hi==vmax;++k)if(k==64||!refine(b))return out;
 for(const auto& b:out.boxes)if(b.b[0].sign()==2||b.b[14].sign()==2)return out;
 out.completed=true;return out;
}
}
