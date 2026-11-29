#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include <string>
using namespace lcbinint;
struct State {model::TripleLensGeometry geometry;magnification::FiniteSourceMagnifier finite;magnification::PointSourceMagnifier point;State(double*g,double limb,double rtol):finite([&]{magnification::FiniteSourceSettings s;s.limb_darkening_c=limb;s.finite_source_tol=0;s.finite_source_reltol=rtol;return s;}()){for(int j=0;j<3;++j){geometry.lens_positions[j]={g[3*j],g[3*j+1]};geometry.masses[j]=g[3*j+2];}}};
thread_local std::string message;
extern "C" void* create(double*g,double limb,double rtol){return new State(g,limb,rtol);}
extern "C" void destroy(void*p){delete static_cast<State*>(p);}
extern "C" const char* reason(){return message.c_str();}
extern "C" void evaluate(void*p,double x,double y,double rho,double*out){auto&s=*static_cast<State*>(p);try{auto point=s.point.triple_mag0(s.geometry,{x,y});auto r=s.finite.triple_mag(s.geometry,{x,y},rho,point.magnification,&s.point);out[0]=int(r.decision.method);out[1]=r.magnification;out[2]=r.error_estimate;out[3]=r.converged;out[4]=point.magnification;out[5]=r.decision.estimated_evaluations;message=r.decision.reason;}catch(const std::exception&e){out[0]=-1;out[1]=NAN;out[3]=0;message=e.what();}}
