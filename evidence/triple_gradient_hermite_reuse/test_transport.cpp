#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){
 Geometry p{.1,.15,.3,.2,.08,1.,-.4,.6};int checked=0;
 for(double R:{.3,.5,.7,.9,1.1,1.3,1.5}) {
  std::array<double,8> v{},s{};for(int k=0;k<8;++k){v[k]=.02*(k+1);s[k]=.005*(k+1);}
  const auto topo=angular_topology(R,p);if(!topo.completed || topo.arcs.empty())continue;
  ShapeGradientResult work;shape_gradient_detail::HermiteRadius a;
  if(!shape_gradient_detail::uniform_hermite_radius(R,p,topo,v,s,a,work,true,8))continue;
  for(double h:{1e-5,3e-6}) {
   const auto tp=angular_topology(R+h,p),tm=angular_topology(R-h,p);auto vp=v,vm=v;
   for(int k=0;k<8;++k){vp[k]+=h*s[k];vm[k]-=h*s[k];}
   shape_gradient_detail::HermiteRadius plus,minus;
   if(!shape_gradient_detail::uniform_hermite_radius(R+h,p,tp,vp,s,plus,work,true,8) || !shape_gradient_detail::uniform_hermite_radius(R-h,p,tm,vm,s,minus,work,true,8))throw std::runtime_error("transport FD sample");
   auto close=[](double a,double b){if(std::abs(a-b)>2e-5*(1+std::abs(b))){std::cerr<<a<<" vs "<<b<<"\n";throw std::runtime_error("transport radial derivative");}};
   close(a.radial_flux,(plus.flux-minus.flux)/(2*h));close(a.radial_limb_flux,(plus.limb_flux-minus.limb_flux)/(2*h));
   for(int k=0;k<8;++k){close(a.radial_gradient[k],(plus.gradient[k]-minus.gradient[k])/(2*h));close(a.radial_limb_gradient[k],(plus.limb_gradient[k]-minus.limb_gradient[k])/(2*h));}
  }
  ++checked;
 }
 if(checked<2)throw std::runtime_error("transport test coverage");std::cout<<"PASS transport at "<<checked<<" radii\n";
}
