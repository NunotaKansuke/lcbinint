#pragma once
#include "real_resultant.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
#include "lcbinint/math/polynomial_roots.hpp"
namespace lcbinint::algebraic_boundary::triple::projected_trial {
using I=surface_detail::I;using Coefficients=real_resultant_trial::Coefficients;
struct Result {RadialEventPlan plan;int tested=0,candidates=0,solves=0,proofs=0;double coefficient_seconds=0;std::vector<std::pair<double,double>>unresolved;};
inline int variations(const Coefficients&b){int previous=0,count=0;for(auto x:b){int sign=x.sign();if(sign==2)return -1;if(sign){if(previous&&previous!=sign)++count;previous=sign;}}return count;}
inline std::optional<RadialEvent> locate(const Geometry&p,double slo,double shi,double tolerance,Result&stats){
 const double rlo=std::nextafter(std::sqrt(slo),INFINITY),rhi=std::nextafter(std::sqrt(shi),-INFINITY);
 if(!(rhi>rlo&&rlo>0))return {};const double radius=rlo+(rhi-rlo)*.5;
 const auto boundary=boundary_from_radius(radius,p).coefficients;
 struct Seed{double t,score;bool chart;};std::vector<Seed>seeds;
 for(bool chart:{false,true}){
  auto c=chart?reciprocal(boundary):boundary;std::vector<Complex>d(6);for(int i=0;i<6;++i)d[i]=double(i+1)*c[i+1];
  while(d.size()>1&&d.back()==Complex{})d.pop_back();if(d.size()<2)continue;
  lcbinint::math::PolynomialRootSolver solver;++stats.solves;auto roots=solver.solve(d).roots;
  for(auto z:roots)if(std::abs(z.imag())<1e-6*(1+std::abs(z.real()))&&std::abs(z.real())<=1.2){auto f=event_detail::physical(radius,z.real(),p,chart);if(f)seeds.push_back({z.real(),std::abs(f->v),chart});}
 }
 std::sort(seeds.begin(),seeds.end(),[](auto a,auto b){return a.score<b.score;});
 for(auto seed:seeds){double r=radius,t=seed.t;
  for(int step=0;step<24;++step){auto f=event_detail::physical(r,t,p,seed.chart);if(!f)break;double det=f->r*f->tt-f->t*f->rt;if(!std::isfinite(det)||det==0)break;
   double dr=(-f->v*f->tt+f->t*f->t)/det,dt=(-f->r*f->t+f->rt*f->v)/det;bool inside=false;
   for(int backtrack=0;backtrack<24;++backtrack){if(r+dr>rlo&&r+dr<rhi&&std::abs(t+dt)<2){inside=true;break;}dr*=.5;dt*=.5;}if(!inside)break;r+=dr;t+=dt;
   if(std::abs(dr)+std::abs(dt)<8*std::numeric_limits<double>::epsilon()*(1+std::abs(r)+std::abs(t)))break;
  }
  const double eps=std::numeric_limits<double>::epsilon(),goal=tolerance*p.rho*p.rho/(1024*(1+r));
  for(double factor:{64.,256.,1024.}){
   double dr=std::max(goal,factor*eps*(1+std::abs(r))),dt=std::max(goal,factor*eps*(1+std::abs(t)));
   if(!(r-dr>rlo&&r+dr<rhi))continue;event_detail::Box box{r-dr,r+dr,t-dt,t+dt,seed.chart};++stats.proofs;auto q=event_detail::prove_physical(box,p);if(q.kind!=2)continue;
   I squared=q.r*q.r;if(!(squared.lo>slo&&squared.hi<shi))continue;
   return RadialEvent{r,t,q.r.lo,q.r.hi,seed.chart,q.t.lo,q.t.hi};
  }
 }
 return {};
}
inline Result plan(const Geometry&p,double rmin,double rmax,double tolerance){
 Result out;out.plan.rmin=rmin;out.plan.rmax=rmax;out.plan.identity={p.X,p.Y,p.rho,p.m1,p.m2,p.a,p.bx,p.by};
 const double lo=interval_detail::down(rmin*rmin),hi=interval_detail::up(rmax*rmax);
 auto start=std::chrono::steady_clock::now();auto b=real_resultant_trial::bernstein(p,lo,hi);out.coefficient_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
 struct Node{unsigned index;int depth;Coefficients b;};std::vector<Node>pending{{0,0,b}};
 while(!pending.empty()){
  auto n=std::move(pending.back());pending.pop_back();++out.tested;
  if(real_resultant_trial::excludes(n.b))continue;
  const I width=I(hi)-I(lo),left=I(lo)+width*I(std::ldexp(double(n.index),-n.depth)),right=I(lo)+width*I(std::ldexp(double(n.index+1),-n.depth));
  const int count=variations(n.b);
  if(count==1&&n.b[0].sign()!=0&&n.b[28].sign()!=0&&n.depth>=6){++out.candidates;auto event=locate(p,left.hi,right.lo,tolerance,out);if(event){out.plan.events.push_back(*event);continue;}}
  if(n.depth>=12||out.tested>2048){out.unresolved.emplace_back(left.lo,right.hi);continue;}
  auto halves=real_resultant_trial::split(n.b);pending.push_back({2*n.index+1,n.depth+1,halves.second});pending.push_back({2*n.index,n.depth+1,halves.first});
 }
 std::sort(out.plan.events.begin(),out.plan.events.end(),[](auto a,auto b){return a.radius<b.radius;});out.plan.completed=out.unresolved.empty()&&!out.plan.events.empty();out.plan.reason=out.plan.completed?"radial_resultant":"radial_resultant_partial";return out;
}
}
