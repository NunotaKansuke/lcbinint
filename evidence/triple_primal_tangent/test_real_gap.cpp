#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
namespace rp=root_pair_detail;
int main() {
 int models=0,points=0,declined=0;const double pi=std::acos(-1.);
 for(Geometry p:{Geometry{.12,.08,.25,.08,.02,1.25,-.6,.4},Geometry{.123,.078,.255,.08,.02,1.25,-.6,.4},Geometry{.1,.15,.15,.2,.08,1.,-.4,.6},Geometry{.1258549239677236,.06379371886791989,.3,.2,.08,1.,-.4,.6}})
 for(double R:{.3,.5,.7,.85,.9,.95,1.,1.03,1.1,1.3,1.5}) {
  auto topology=angular_topology(R,p);if(!topology.completed || topology.roots.size()!=2*topology.arcs.size() || topology.arcs.empty())continue;
  auto arcs=topology.arcs;std::sort(arcs.begin(),arcs.end(),[](const auto& a,const auto& b){return a.lo<b.lo;});
  for(bool moving:{false,true}) {
   std::array<double,8> velocity{};if(moving)for(int k=0;k<8;++k)velocity[k]=.02*(k+1);
   const rp::RadialCache<8> radial(p);rp::Coefficients<8> cache(R,p,velocity,&radial);ShapeGradientResult work;
   for(std::size_t j=0;j<arcs.size();++j) {
    const double lo=arcs[j].hi,hi=arcs[(j+1)%arcs.size()].lo+(j+1==arcs.size()?2*pi:0);
    if(!(hi-lo>0 && hi-lo<.25*std::max(arcs[j].hi-arcs[j].lo,arcs[(j+1)%arcs.size()].hi-arcs[(j+1)%arcs.size()].lo)))continue;
    auto model=rp::real_gap_model<8>(R,p,lo,hi,velocity,cache,&radial,work);if(!model){++declined;continue;}++models;
    for(double sign:{-1.,1.})for(double u:{.3,1.,2.}) {
     const double delta=sign*model->half_width*std::cosh(u),t=model->pair.mean.value+delta,factor=std::pow(model->half_width*std::sinh(u),2);
     const __float128 theta=__float128(model->center)+2*atanq(__float128(t));const auto q=local_precision::evaluate<true>(__float128(R),theta,p);
     if(!(q.phi>0))continue;
     rp::Jet<8> result;if(!model->critical_density(delta,factor,result))throw std::runtime_error("real gap density");
     const __float128 root=sqrtq(q.phi),jac=2*sqrtq(__float128(factor))/(1+__float128(t)*__float128(t));
     const double value=double(__float128(R)*root*jac);
     if(std::abs(result.value-value)>2e-6*std::abs(value))throw std::runtime_error("real gap value");
     for(int k=0;k<8;++k) {
      const double derivative=double((__float128(velocity[k])*root+__float128(R)*(q.dp[k]+q.dR*__float128(velocity[k]))/(2*root))*jac);
      if(std::abs(result.dp[k]-derivative)>2e-5*(1+std::abs(derivative)))throw std::runtime_error("real gap derivative");
     }
     ++points;
    }
   }
  }
 }
 if(models<4 || points<12)throw std::runtime_error("real gap coverage");
 std::cout<<"PASS "<<models<<" real gap models, "<<points<<" physical eight-parameter jets; declined="<<declined<<"\n";
}
