#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include "lcbinint/magnification/finite_source_magnifier.hpp"
using namespace lcbinint;
int main(){std::ifstream in("evidence/algebraic_lom_profile_20261019/geometry.txt");double s,q,x,y;const double rho=.0012494568390355699;long n=0,rebuilt=0,inside=0,segments=0; magnification::FiniteSourceSettings settings;settings.finite_source_tol=settings.finite_source_reltol=1e-3;magnification::FiniteSourceMagnifier finite(settings);magnification::AlgebraicBoundarySettings opts;opts.absolute_tolerance=opts.relative_tolerance=1e-3;finite.clear_binary_epoch_caches();std::cout<<"index,s,q,x,y,vertex_rho,segment_rho,inside_vertices\n"<<std::setprecision(17);
while(in>>s>>q>>x>>y){const bool before=finite.has_binary_caustic_geometry(s,q);magnification::FiniteSourceResult result;finite.algebraic_boundary_binary_mag(s,q,{x,y},rho,opts,&result,nullptr,true);if(!before && finite.has_binary_caustic_geometry(s,q)){double dv=INFINITY,ds=INFINITY;long vi=0;for(const auto& curve:finite.binary_caustic_branches(s,q)){if(curve.empty())continue;auto p=curve.back();for(auto z:curve){double d=std::hypot(z.x-x,z.y-y);dv=std::min(dv,d);vi+=d<rho;double dx=z.x-p.x,dy=z.y-p.y,norm=dx*dx+dy*dy;double t=norm>0?std::clamp(((x-p.x)*dx+(y-p.y)*dy)/norm,0.,1.):0.;ds=std::min(ds,std::hypot(p.x+t*dx-x,p.y+t*dy-y));p=z;}}rebuilt++;inside+=dv<rho;segments+=ds<rho;std::cout<<n<<','<<s<<','<<q<<','<<x<<','<<y<<','<<dv/rho<<','<<ds/rho<<','<<vi<<'\n';}n++;}
std::cerr<<"n "<<n<<" builds "<<rebuilt<<" vertex_inside "<<inside<<" segment_inside "<<segments<<'\n';}
