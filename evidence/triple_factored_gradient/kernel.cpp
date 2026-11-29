#include "lcbinint/magnification/algebraic_boundary/triple/factored_gradient.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/angular_topology.hpp"
#include <iostream>
#include <chrono>
using namespace lcbinint::algebraic_boundary::triple;
int main(){
 int arcs=0,finite=0,total=0;double worst=0;
 const Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};
 const std::array<double,8> motion{.03,-.02,.1,.04,-.03,.02,.01,-.01};
 for(double R:{.2,.82,.89,.93,1.04,1.115,1.19,2.3}) {
  const auto topology=angular_topology(R,p);if(!topology.completed)return 1;
  factored_gradient::Radius radius(R,p,motion);
  for(auto a:topology.arcs) {
   local_precision::Arc<true> q;
   if(!local_precision::endpoint(R,a.lo,p,q.lo)||!local_precision::endpoint(R,a.hi,p,q.hi))continue;
   auto l=local_precision::evaluate<true>(local_precision::Q(R),q.lo,p),h=local_precision::evaluate<true>(local_precision::Q(R),q.hi,p);
   for(int j=0;j<8;++j){q.dlo[j]=-(l.dp[j]+l.dR*local_precision::Q(motion[j]))/l.dtheta;q.dhi[j]=-(h.dp[j]+h.dR*local_precision::Q(motion[j]))/h.dtheta;}
   factored_gradient::Arc arc;if(!arc.initialize(radius,q)){
    bool chart=false;bool eligible=factored_gradient::Arc::chart_eligible(q.lo,q.hi,chart);
    auto offset=chart?acosq(local_precision::Q(-1)):local_precision::Q(0);
    auto tl=tanq((q.lo-offset)/2),th=tanq((q.hi-offset)/2);
    auto bl=factored_gradient::enclose_root(R,tl,chart,p),bh=factored_gradient::enclose_root(R,th,chart,p);
    std::cerr<<"reject "<<R<<" width "<<double(q.hi-q.lo)<<" eligible "<<eligible<<" enclosed "<<bool(bl)<<" "<<bool(bh)<<" t "<<double(tl)<<" "<<double(th)<<"\n";
    if(bl){auto f=factored_gradient::physical(R,*bl,chart,p,motion);std::cerr<<"f "<<f.v.value<<" +- "<<f.v.error<<" ft "<<f.d[8].value<<" +- "<<f.d[8].error<<"\n";}
    continue;}++arcs;
   for(int k=1;k<32;++k) {
    double x=std::cos(std::acos(-1.)*k/32);auto value=arc.evaluate(x,radius);
    using Q=local_precision::Q;
    const Q t=arc.qlo+(arc.qhi-arc.qlo)*(1+Q(x))/2,s=(arc.qhi-arc.qlo)/2,A=1+t*t,jac=2*s/A;
    const Q theta=(arc.chart?acosq(Q(-1)):Q(0))+2*atanq(t),shape=(1-Q(x))*(1+Q(x));
    const auto jet=local_precision::evaluate<true>(Q(R),theta,p);const Q root=sqrtq(jet.phi/shape);
    const Q v=Q(R)*root*jac;
    ++total;
    if(!factored_gradient::finite(value.v))continue;
    ++finite;
    if(fabsq(Q(value.v.value)-v)>Q(value.v.error)+Q(1e-25)*(1+fabsq(v))){std::cerr<<"value "<<R<<" "<<k<<" "<<value.v.value<<" "<<double(v)<<" error "<<value.v.error<<"\n";return 2;}
    for(int j=0;j<8;++j){
     Q tp=(arc.dqlo[j]*(1-Q(x))+arc.dqhi[j]*(1+Q(x)))/2,sp=(arc.dqhi[j]-arc.dqlo[j])/2;
     Q theta_p=2*tp/A,jac_p=2*sp/A-4*s*t*tp/(A*A);
     Q d=Q(motion[j])*root*jac+Q(R)*(jac*(jet.dp[j]+jet.dR*Q(motion[j])+jet.dtheta*theta_p)/(2*root*shape)+root*jac_p);
     if(!factored_gradient::finite(value.d[j]))continue;
     if(fabsq(Q(value.d[j].value)-d)>Q(value.d[j].error)+Q(1e-25)*(1+fabsq(d))){std::cerr<<"derivative "<<R<<" "<<k<<" "<<j<<" "<<value.d[j].value<<" "<<double(d)<<" error "<<value.d[j].error<<"\n";return 3;}
     worst=std::max(worst,std::abs(value.d[j].value-double(d))/(value.d[j].error+1e-25));
    }
   }
  }
 }
 std::cout<<"PASS arcs "<<arcs<<" finite points "<<finite<<"/"<<total<<" worst bound fraction "<<worst<<"\n";
 return arcs?0:4;
}
