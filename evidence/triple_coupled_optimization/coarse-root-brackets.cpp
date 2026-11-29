#include "lcbinint/magnification/algebraic_boundary/triple/angular_topology.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/shape_transport.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <chrono>
#include <iostream>
#include <vector>
#ifndef PREDICTION_STRIDE
#define PREDICTION_STRIDE 1
#endif
using namespace lcbinint::algebraic_boundary::triple;
using angular_detail::I;
struct Bracket { double lo,hi; };
// Diagnostic only: the caller must already certify the event-free band's root
// count and supply one prediction per root. Distinct sign-changing intervals
// then exhaust that count. Declining is safe; no point estimate is certified.
static bool brackets(double R,const Geometry& p,const point_polynomial_detail::Cache<double>& tape,const std::vector<double>& predicted,std::vector<Bracket>& out){
 const double pi=std::acos(-1.),period=2*pi; physical_detail::Ray<I<double>> ray{I<double>(R),p};out.clear();
 const auto r2=I<double>(R)*I<double>(R);
 const int s1=(r2-I<double>(p.a)*I<double>(p.a)).sign(),s2=(r2-I<double>(p.bx)*I<double>(p.bx)-I<double>(p.by)*I<double>(p.by)).sign();
 if((s1!=1&&s1!=-1)||(s2!=1&&s2!=-1))return false;
#ifdef BRACKET_POLYNOMIAL
 const auto poly=tape.at(R);
#endif
#ifdef BRACKET_SHARED_CUTS
 std::vector<double> roots=predicted;for(auto& x:roots){x-=period*std::floor(x/period);}std::sort(roots.begin(),roots.end());
 std::vector<double> cuts;std::vector<int> signs;
 for(size_t j=0;j<roots.size();++j){double next=j+1<roots.size()?roots[j+1]:roots[0]+period;double x=.5*(roots[j]+next);double t=std::tan(x*.5);bool chart=std::abs(t)>1;if(chart)t=-1/t;const int sign=poly.sign(t,chart);if(!sign)return false;cuts.push_back(x);signs.push_back(sign);}
 for(size_t j=0;j<roots.size();++j){size_t prev=(j+roots.size()-1)%roots.size();if(signs[prev]*signs[j]!=-1)return false;double l=cuts[prev]-(j==0?period:0),h=cuts[j];out.push_back({l,h});}
 return true;
#endif
 for(double angle:predicted){double t=std::tan(angle*.5);bool chart=std::abs(t)>1;if(chart)t=-1/t;
  double width=1e-5;bool ok=false;
  for(int k=0;k<14;++k,width*=2){double l=t-width,h=t+width;if(l< -3.5||h>3.5)break;
#ifdef BRACKET_POLYNOMIAL
   const int left=poly.sign(l,chart),right=poly.sign(h,chart);
#else
   auto fl=ray.value(I<double>(l),chart),fh=ray.value(I<double>(h),chart);if(!fl||!fh)break;const int left=fl->sign(),right=fh->sign();
#endif
   if(left*right==-1){double a=(chart?pi:0)+2*std::atan(l),b=(chart?pi:0)+2*std::atan(h);double shift=period*std::round((angle-.5*(a+b))/period);a=std::nextafter(a+shift,-INFINITY);b=std::nextafter(b+shift,INFINITY);out.push_back({a,b});ok=true;break;}}
  if(!ok)return false;
 }
 for(size_t i=0;i<out.size();++i)for(size_t j=0;j<i;++j)for(int k=-1;k<=1;++k)if(std::max(out[i].lo,out[j].lo+k*period)<=std::min(out[i].hi,out[j].hi+k*period))return false;
 return true;
}
int main(){int attempted=0,passed=0,declined=0,witness=0,bands=0,predict_fail=0;double bracket_us=0,polish_us=0,predict_us=0,pair_us=0;for(auto p:{Geometry{.1,.15,.15,.2,.08,1.,-.4,.6},Geometry{.1258549239677236,.06379371886791989,.3,.2,.08,1.,-.4,.6}}){PreparedRegularSupport support;auto plan=support.plan(p,1e-4,200000,false);assert(plan.completed);std::vector<double> cuts;for(auto& e:plan.events){assert(refine_event_center(e,p,true));cuts.push_back(e.radius);}std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
 point_polynomial_detail::Cache<double> tape(p);for(size_t i=1;i<cuts.size();++i){double a=cuts[i-1],b=cuts[i];auto t=angular_topology(a+(b-a)/128,p);if(!t.completed||t.arcs.size()<2)continue;++bands;std::vector<double> previous,slopes;double old=a+(b-a)/128;
 for(auto arc:t.arcs)for(double theta:{arc.lo,arc.hi}){shape_gradient_detail::Endpoint end;ShapeGradientResult work;shape_gradient_detail::Ray ray(p,old);if(!shape_gradient_detail::spatial_endpoint(ray,old,p,theta,arc.hi-arc.lo,end,work)){previous.clear();break;}previous.push_back(end.theta);slopes.push_back(end.radial_motion);}if(previous.size()!=t.arcs.size()*2)continue;
 for(int k=1+PREDICTION_STRIDE;k<127;k+=PREDICTION_STRIDE){double R=a+(b-a)*k/128;auto actual=angular_topology(R,p);if(!actual.completed||actual.arcs.size()!=t.arcs.size())break;std::vector<double> predicted;for(size_t j=0;j<previous.size();++j)predicted.push_back(previous[j]+slopes[j]*(R-old));std::vector<Bracket> got;++attempted;
 auto start=std::chrono::steady_clock::now();const bool certified=brackets(R,p,tape,predicted,got);bracket_us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
 if(certified){bool valid=true;std::vector<double> truth;for(auto arc:actual.arcs){truth.push_back(arc.lo);truth.push_back(arc.hi);}for(auto br:got){int hits=0;for(double root:truth){double v=root+2*std::acos(-1.)*std::round((.5*(br.lo+br.hi)-root)/(2*std::acos(-1.)));if(v>br.lo&&v<br.hi)++hits;}valid&=hits==1;}if(!valid){std::cerr<<"bad certificate\n";return 1;}++passed;witness+=got.size();}else ++declined;
 start=std::chrono::steady_clock::now();{shape_gradient_detail::Ray ray(p,R);ShapeGradientResult work;for(size_t j=0;j<predicted.size();++j){shape_gradient_detail::Endpoint end;const auto arc=actual.arcs[j/2];if(!shape_gradient_detail::spatial_endpoint(ray,R,p,predicted[j],arc.hi-arc.lo,end,work))++predict_fail;}}predict_us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
 start=std::chrono::steady_clock::now();{shape_gradient_detail::Ray ray(p,R);ShapeGradientResult work;for(size_t j=0;j<2;++j){shape_gradient_detail::Endpoint end;const auto arc=actual.arcs[0];if(!shape_gradient_detail::spatial_endpoint(ray,R,p,predicted[j],arc.hi-arc.lo,end,work))break;}}pair_us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
 start=std::chrono::steady_clock::now();previous.clear();slopes.clear();for(auto arc:actual.arcs)for(double theta:{arc.lo,arc.hi}){shape_gradient_detail::Endpoint end;ShapeGradientResult work;shape_gradient_detail::Ray ray(p,R);if(!shape_gradient_detail::spatial_endpoint(ray,R,p,theta,arc.hi-arc.lo,end,work)){previous.clear();break;}previous.push_back(end.theta);slopes.push_back(end.radial_motion);}polish_us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();if(previous.size()!=actual.arcs.size()*2)break;old=R;
 }
 }}std::cout<<"bands "<<bands<<" attempts "<<attempted<<" proved "<<passed<<" declined "<<declined<<" root witnesses "<<witness<<" bracket_us "<<bracket_us/attempted<<" exact_seed_polish_us "<<polish_us/attempted<<" predicted_polish_us "<<predict_us/attempted<<" predicted_pair_us "<<pair_us/attempted<<" predicted_polish_fail "<<predict_fail<<'\n';return attempted?0:2;}
