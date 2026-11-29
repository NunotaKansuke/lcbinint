#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <chrono>
namespace tr=lcbinint::algebraic_boundary::triple;
using Clock=std::chrono::steady_clock;
struct State {std::array<tr::Complex,3> lenses;double m1,m2;tr::PreparedRegularSupport prepared;};
extern "C" void* create(double*g){auto*s=new State;for(int j=0;j<3;++j)s->lenses[j]={g[3*j],g[3*j+1]};s->m1=g[5];s->m2=g[8];return s;}
extern "C" void destroy(void*p){delete static_cast<State*>(p);}
template<bool G> void run(State&s,double x,double y,double rho,double limb,double tol,double*out,bool moving=true,bool value_mesh=false,bool radial_only=false){
 auto p=tr::primary_frame(s.lenses,{x,y},rho,s.m1,s.m2).geometry;
 tr::IntegrationOptions opt;opt.absolute_tolerance=0;opt.relative_tolerance=tol;opt.moving_radial_gradients=moving;opt.gradient_value_mesh=value_mesh;
 auto t0=Clock::now();tr::RadialEventPlan plan;
 if constexpr(G){plan=s.prepared.plan(p,tol,opt.event_box_budget,false);if(!plan.completed)plan=tr::radial_event_plan(p,opt.event_box_budget,0); }
 else {plan=s.prepared.plan(p,tol);if(!plan.completed)plan=tr::radial_event_plan(p,opt.event_box_budget,tol*.1);}
 if(radial_only)plan.component_images.clear();
 auto t1=Clock::now();auto r=tr::integrate<G>(p,limb,opt,&plan);auto t2=Clock::now();
 out[0]=std::chrono::duration<double>(t1-t0).count();out[1]=std::chrono::duration<double>(t2-t1).count();
 out[2]=r.magnification;out[3]=r.error_estimate;out[4]=r.converged;out[5]=value_mesh?r.gradient_valid:r.gradient_reliable;out[6]=r.value_evaluations;out[7]=r.parameter_derivative_evaluations;out[8]=r.quad_samples;out[9]=r.refinements;out[10]=r.support.boxes;out[11]=r.support.events.size();
 if constexpr(G)for(int j=0;j<8;++j){out[12+j]=r.normalized.df0[j];out[21+j]=r.normalized.gradient_error[j];}
 out[20]=r.moving_radial_panels;out[29]=r.support_complete;
}
extern "C" void stages(void*p,int gradient,double x,double y,double rho,double limb,double tol,double*out){auto&s=*static_cast<State*>(p);if(gradient)run<true>(s,x,y,rho,limb,tol,out,gradient!=2,gradient==3);else run<false>(s,x,y,rho,limb,tol,out);}
extern "C" void reference(void*ptr,double x,double y,double rho,double limb,double*out){
 auto&s=*static_cast<State*>(ptr);auto p=tr::primary_frame(s.lenses,{x,y},rho,s.m1,s.m2).geometry;
 auto plan=tr::radial_event_plan(p,1000000,0);bool valid=plan.completed;
 for(auto&e:plan.events)valid=tr::refine_event_center(e,p)&&valid;
 tr::IntegrationOptions opt;opt.absolute_tolerance=1e-10;opt.relative_tolerance=1e-9;opt.maximum_refinements=512;
 auto r=tr::integrate(p,limb,opt,&plan);out[0]=r.magnification;out[1]=r.error_estimate;out[2]=valid&&r.converged;
}

extern "C" void radial_only(void*p,int gradient,double x,double y,double rho,double limb,double tol,double*out){auto&s=*static_cast<State*>(p);if(gradient)run<true>(s,x,y,rho,limb,tol,out,true,true,true);else run<false>(s,x,y,rho,limb,tol,out,true,false,true);}
