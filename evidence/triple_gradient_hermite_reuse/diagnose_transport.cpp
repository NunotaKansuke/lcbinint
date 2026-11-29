#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <iostream>
#include <iomanip>
using namespace lcbinint::algebraic_boundary::triple;
int main(){Geometry p{.12,.08,.25,.08,.02,1.25,-.6,.4};double R=.9;std::array<double,8>v{},s{};for(int k=0;k<8;++k){v[k]=.02*(k+1);s[k]=.005*(k+1);}auto t=angular_topology(R,p);ShapeGradientResult work;shape_gradient_detail::HermiteRadius a;shape_gradient_detail::hermite_radius(R,p,t,v,s,a,work,true,8);std::cout<<std::setprecision(17)<<"hermite "<<a.limb_flux<<" FR "<<a.radial_limb_flux<<"\n";
 for(auto arc:t.arcs){shape_gradient_detail::Ray ray(p,R);auto chart=shape_gradient_detail::complex_arc_geometry(ray,R,p,arc.lo,arc.hi,!t.roots.empty(),work);std::cout<<"arc "<<arc.lo<<" "<<arc.hi<<" chart "<<bool(chart)<<" nodes "<<(chart?chart->nodes.size():0)<<"\n";}
 auto ref=[&](double r){RadiusWorkspace<false>w;bool ok=w.initialize(r,p,{},false,1e-12)&&w.refine_local(10,1e-12,0);if(w.result().angular_error>1e-11)ok=w.repair(1e-11)&&ok;std::cout<<"value "<<r<<" "<<w.result().fh<<" error "<<w.result().angular_error<<" ok "<<ok<<"\n";return w.result().fh;};
 ref(R);for(double h:{1e-3,1e-4,1e-5,3e-6,1e-6}){const auto fp=ref(R+h),fm=ref(R-h);std::cout<<"FD "<<h<<" "<<(fp-fm)/(2*h)<<"\n";}
}
