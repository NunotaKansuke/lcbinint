#include "lcbinint/magnification/algebraic_boundary/triple/shape_transport.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
namespace f=fused_detail;
int main(){int count=0;double worst=0;Geometry p{.1258549239677236,.06379371886791989,.3,.2,.08,1.,-.4,.6};
 for(int k=0;k<160;++k){const double R=.25+.01*k;const auto topology=angular_topology(R,p);if(!topology.completed)continue;shape_gradient_detail::Ray ray(p,R);ShapeGradientResult work;
  for(const auto& arc:topology.arcs){auto chart=shape_gradient_detail::complex_arc_geometry(ray,R,p,arc.lo,arc.hi,true,work);if(!chart)continue;
   for(const auto& minimum:chart->minima){std::array<double,8> velocity{},slope{};for(int j=0;j<8;++j){velocity[j]=.01*(j+1);slope[j]=.002*(j+1);}const double lo=minimum.center-minimum.scale,hi=minimum.center+minimum.scale;
    f::MixedPair base;if(!base.initialize(R,p,lo,hi,velocity,slope,nullptr,minimum.scale))continue;
    const double step=1e-6;auto vp=velocity,vm=velocity;for(int j=0;j<8;++j){vp[j]+=step*slope[j];vm[j]-=step*slope[j];}
    f::MixedPair ap,am;if(!ap.initialize(R+step,p,lo,hi,vp,slope,nullptr,minimum.scale)||!am.initialize(R-step,p,lo,hi,vm,slope,nullptr,minimum.scale))return 2;
    auto close=[&](double x,double y){const double d=std::abs(x-y)/(1+std::abs(y));worst=std::max(worst,d);if(d>4e-5){std::cerr<<R<<" "<<x<<" "<<y<<" "<<d<<"\n";throw std::runtime_error("critical mixed FD");}};
    for(double u:{-.75,0.,.75}){f::Mixed q,a,b;if(!base.critical_density(f::Mixed(u),q)||!ap.critical_density(f::Mixed(u),a)||!am.critical_density(f::Mixed(u),b))return 3;close(q.r,(a.value-b.value)/(2*step));for(int j=0;j<8;++j)close(q.rp[j],(a.p[j]-b.p[j])/(2*step));
     for(int j=0;j<8;++j){Geometry pp=p,pm=p;auto shift=[&](Geometry& g,double h){switch(j){case 0:g.X+=h;break;case 1:g.Y+=h;break;case 2:g.rho+=h;break;case 3:g.m1+=h;break;case 4:g.m2+=h;break;case 5:g.a+=h;break;case 6:g.bx+=h;break;case 7:g.by+=h;break;}};shift(pp,step);shift(pm,-step);f::MixedPair bp,bm;if(!bp.initialize(R+step*velocity[j],pp,lo,hi,velocity,slope,nullptr,minimum.scale)||!bm.initialize(R-step*velocity[j],pm,lo,hi,velocity,slope,nullptr,minimum.scale))return 4;f::Mixed x,y;if(!bp.critical_density(f::Mixed(u),x)||!bm.critical_density(f::Mixed(u),y))return 5;close(q.p[j],(x.value-y.value)/(2*step));}
    }++count;
   }
  }
 }std::cout<<"PASS "<<count<<" complex pairs, maximum scaled FD difference "<<worst<<"\n";return count>3?0:1;
}
