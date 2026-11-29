#include "lcbinint/magnification/finite_source_magnifier.hpp"
using namespace lcbinint;
extern "C" void screen(const double*p,double u,double tol,double*out){
 magnification::FiniteSourceSettings settings;settings.limb_darkening_c=u;settings.finite_source_tol=0;settings.finite_source_reltol=tol;
 magnification::FiniteSourceMagnifier finite(settings);magnification::PointSourceMagnifier point;
 auto ps=point.binary_mag0(p[4],p[3],{p[0],p[1]});
 auto r=finite.binary_mag(p[4],p[3],{p[0],p[1]},p[2],ps.magnification,nullptr,true,&point,true,0,tol,false,true);
 out[0]=int(r.decision.method);out[1]=ps.magnification;
}
