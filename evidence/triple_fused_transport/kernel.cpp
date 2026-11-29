#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include <chrono>
#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/gradient_replay.hpp"
namespace tr=lcbinint::algebraic_boundary::triple;
struct State {tr::PreparedRegularSupport prepared;std::string reason;};
extern "C" void* create(){return new State;}
extern "C" void destroy(void*p){delete static_cast<State*>(p);}
template<bool G> void run(State&s,const double*p,double u,double tol,int mode,double*out){
 tr::Geometry g{p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]};
 tr::IntegrationOptions o;o.absolute_tolerance=0;o.relative_tolerance=tol;o.gradient_value_mesh=mode==2;o.maximum_refinements=tol<1e-6?1000:160;
 const auto t0=std::chrono::steady_clock::now();
 auto plan=s.prepared.plan(g,tol,o.event_box_budget,!G);const auto t1=std::chrono::steady_clock::now();
 auto r=mode==2?tr::integrate_coupled<G>(g,u,o,plan.completed?&plan:nullptr):tr::integrate<G>(g,u,o,plan.completed?&plan:nullptr);const auto t2=std::chrono::steady_clock::now();
 out[20]=std::chrono::duration<double,std::milli>(t1-t0).count();out[21]=std::chrono::duration<double,std::milli>(t2-t1).count();
 s.reason=r.reason;out[0]=r.magnification;out[1]=r.error_estimate;out[2]=r.converged;out[3]=r.support_complete;
 out[4]=r.gradient_valid;out[5]=r.value_evaluations;out[6]=r.parameter_derivative_evaluations;out[7]=r.quad_samples;
 out[8]=r.refinements;out[9]=r.global_radii;out[10]=r.continued_radii;
 if constexpr(G)for(int j=0;j<8;++j)out[12+j]=r.normalized.df0[j];
}
extern "C" void evaluate(void*p,const double*g,double u,double tol,int mode,double*out){if(mode)run<true>(*static_cast<State*>(p),g,u,tol,mode,out);else run<false>(*static_cast<State*>(p),g,u,tol,mode,out);}
extern "C" void replay_tuned(void*ptr,const double*p,double u,double tol,int radial,int angular,double*out){
 auto&s=*static_cast<State*>(ptr);tr::Geometry g{p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]};
 tr::IntegrationOptions o;o.absolute_tolerance=0;o.relative_tolerance=tol;
 const auto t0=std::chrono::steady_clock::now();
 auto plan=s.prepared.plan(g,tol,o.event_box_budget,false);const auto t1=std::chrono::steady_clock::now();tr::ValueIntegralTrace trace;
 auto r=tr::integrate<false>(g,u,o,plan.completed?&plan:nullptr,&trace);
 const auto t2=std::chrono::steady_clock::now();
 const auto d=tr::replay_shape_gradient(g,u,trace,r.support,radial,angular);const auto t3=std::chrono::steady_clock::now();
 out[22]=d.paired_arcs;out[23]=d.paired_declines;
 out[9]=d.reused_gradient_panels;out[10]=d.reused_gradient_radii;out[11]=d.geometry_checked_panels;
 out[6]=std::chrono::duration<double,std::milli>(t1-t0).count();out[7]=std::chrono::duration<double,std::milli>(t2-t1).count();out[8]=std::chrono::duration<double,std::milli>(t3-t2).count();
 out[0]=r.magnification;out[1]=r.error_estimate;out[2]=r.converged;out[3]=d.completed;out[4]=d.evaluations;out[5]=d.quad_samples;
 const double den=std::acos(-1.)*g.rho*g.rho*(1-u/3);
 for(int j=0;j<8;++j)out[12+j]=((1-u)*d.uniform[j]+u*d.limb[j])/den;
 out[14]-=2*((1-u)*d.uniform_flux+u*d.limb_flux)/den/g.rho;
}

extern "C" const char* reason(void*p){return static_cast<State*>(p)->reason.c_str();}

#ifdef LCBININT_TRIPLE_REPLAY_PROFILE
extern "C" void replay_profile(void*ptr,const double*p,double u,double tol,double*out){
 tr::shape_gradient_detail::complex_search_ns=0;tr::shape_gradient_detail::complex_search_calls=0;
 replay_tuned(ptr,p,u,tol,6,4,out);
 out[24]=tr::shape_gradient_detail::complex_search_ns/1e6;out[25]=tr::shape_gradient_detail::complex_search_calls;
}
#endif
