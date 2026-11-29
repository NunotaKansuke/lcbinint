#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <chrono>
namespace tr=lcbinint::algebraic_boundary::triple;
struct State{std::array<tr::Complex,3> lenses;double m1,m2;tr::PreparedRegularSupport prepared;};
extern "C" void* create(double*g){auto*s=new State;for(int j=0;j<3;++j)s->lenses[j]={g[3*j],g[3*j+1]};s->m1=g[5];s->m2=g[8];return s;}
extern "C" void destroy(void*p){delete static_cast<State*>(p);}
extern "C" void evaluate(void*ptr,double x,double y,double rho,double limb,double tol,double*out){
 auto&s=*static_cast<State*>(ptr);auto p=tr::primary_frame(s.lenses,{x,y},rho,s.m1,s.m2).geometry;
 tr::IntegrationOptions opt;opt.absolute_tolerance=0;opt.relative_tolerance=tol;
 auto t0=std::chrono::steady_clock::now();auto plan=s.prepared.plan(p,tol);
 if(!plan.completed)plan=tr::radial_event_plan(p,opt.event_box_budget,tol*.1);
 auto t1=std::chrono::steady_clock::now();auto r=tr::integrate(p,limb,opt,&plan);auto t2=std::chrono::steady_clock::now();
 out[0]=std::chrono::duration<double,std::milli>(t1-t0).count();out[1]=std::chrono::duration<double,std::milli>(t2-t1).count();
 out[2]=r.magnification;out[3]=r.error_estimate;out[4]=r.converged&&r.support_complete;
 out[5]=r.continued_radii;out[6]=r.global_radii;out[7]=r.value_evaluations;out[8]=r.quad_samples;
 out[9]=r.refinements;out[10]=r.support.events.size();out[11]=r.support.resultant_nodes;out[12]=r.support.resultant_solves;
 out[13]=r.support.boxes;out[14]=r.h_splits;out[15]=r.component_domains;out[16]=r.normalized.angular_error;out[17]=r.normalized.endpoint_error;out[18]=r.diagnostic_difference;out[19]=r.diagnostic_detail;out[20]=r.diagnostic_inner;out[21]=r.diagnostic_repair;out[22]=r.diagnostic_repair_quad;
}
