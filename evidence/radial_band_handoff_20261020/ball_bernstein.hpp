#pragma once
#include "bounded_bernstein.hpp"
namespace ball_bernstein_experiment {
using namespace lcbinint::algebraic_boundary;
namespace exact=lcbinint::algebraic_boundary::exact_support_detail;
using Fixed=bounded_bernstein_experiment::Fixed;
struct Box {double lo=0,hi=0;std::array<Fixed,15>b;unsigned radius=0;int count=0;};
struct Result {bool completed=false;int nodes=0;std::vector<Box> boxes;};
inline int sign(const Fixed& x,unsigned radius){const Fixed r(radius);return x>r?1:x<-r?-1:x==0&&radius==0?0:2;}
inline int variations(const Box& b){int last=0,n=0;for(const auto& x:b.b){const int s=sign(x,b.radius);if(s==2)return -1;if(s){n+=last&&last!=s;last=s;}}return n;}
inline std::pair<Box,Box> split(const Box& box){
 Box a,b;const double mid=.5*(box.lo+box.hi);a.lo=box.lo;a.hi=b.lo=mid;b.hi=box.hi;
 a.radius=b.radius=box.radius+1;
 a.b[0]=box.b[0];b.b[14]=box.b[14];auto work=box.b;
 for(int k=1;k<=14;++k){for(int j=0;j<=14-k;++j)work[j]+=work[j+1];
  a.b[k]=bounded_bernstein_experiment::floor_div(work[0],k);
  b.b[14-k]=bounded_bernstein_experiment::floor_div(work[14-k],k);
 }
 a.count=variations(a);b.count=variations(b);return {std::move(a),std::move(b)};
}
inline Result isolate_box(const exact::Box& source,int precision=128){
 Result out;if(precision<32||precision>224)return out;
 int magnitude=0;for(const auto& x:source.b)if(x!=0)magnitude=std::max(magnitude,int(boost::multiprecision::msb(x<0?-x:x))+1);
 const int drop=std::max(0,magnitude-precision);Box first;first.lo=source.lo;first.hi=source.hi;
 for(int i=0;i<=14;++i){const auto x=source.b[i];const bool negative=x<0;const exact::Integer value=negative?-x:x;const exact::Integer q=value>>drop;first.radius|=(q<<drop)!=value;first.b[i]=negative?-Fixed(q):Fixed(q);}
 first.count=variations(first);const double vmax=first.hi;std::vector<Box> pending;pending.push_back(std::move(first));
 while(!pending.empty()){
  if(++out.nodes>2048)return out;auto b=std::move(pending.back());pending.pop_back();
  if(b.count<0||sign(b.b[0],b.radius)==0||sign(b.b[14],b.radius)==0)return out;
  if(b.count==0)continue;if(b.count==1){out.boxes.push_back(std::move(b));continue;}
  const double mid=.5*(b.lo+b.hi);if(!(mid>b.lo&&mid<b.hi))return out;auto children=split(b);pending.push_back(std::move(children.second));pending.push_back(std::move(children.first));
 }
 std::sort(out.boxes.begin(),out.boxes.end(),[](const Box&a,const Box&b){return a.lo<b.lo;});
 auto refine=[](Box& b){const double mid=.5*(b.lo+b.hi);if(!(mid>b.lo&&mid<b.hi))return false;auto children=split(b);if(children.first.count<0||children.second.count<0||sign(children.first.b[14],children.first.radius)==0)return false;if(children.first.count==1)b=std::move(children.first);else if(children.second.count==1)b=std::move(children.second);else return false;return true;};
 for(std::size_t i=1;i<out.boxes.size();++i)for(int k=0;out.boxes[i-1].hi>=out.boxes[i].lo;++k){if(k==64||!refine(out.boxes[i-1])||!refine(out.boxes[i]))return out;}
 for(auto& b:out.boxes)for(int k=0;b.lo==0||b.hi==vmax;++k)if(k==64||!refine(b))return out;
 for(const auto& b:out.boxes)if(sign(b.b[0],b.radius)==2||sign(b.b[14],b.radius)==2)return out;
 out.completed=true;return out;
}
}
