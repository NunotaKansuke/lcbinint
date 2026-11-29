#include "lcbinint/magnification/algebraic_boundary/seeded_radial_frontier.hpp"
#include "lcbinint/magnification/algebraic_boundary/fused_gradient.hpp"
namespace ab=lcbinint::algebraic_boundary;
extern "C" void evaluate(const double*p,const double*images,int count,double u,double tol,int mode,double*out){
 ab::LensParams params{p[0],p[1],p[2],p[3],p[4],false};std::vector<std::array<double,2>> gs;std::vector<ab::Cplx<double>> vs;
 for(int j=0;j<count;++j){gs.push_back({images[2*j],images[2*j+1]});vs.push_back({images[2*j],images[2*j+1]});}
 if(mode){ab::FusedGradientOptions options;options.mu_atol=0;options.mu_rtol=tol;auto r=ab::epoch_fused_gradient(params,u,gs,options);out[0]=r.mu;out[1]=r.value_error_estimate;out[2]=r.value_converged;out[4]=r.node_evaluations;out[5]=std::all_of(r.gradient_valid.begin(),r.gradient_valid.end(),[](bool v){return v;});for(int k=0;k<5;++k)out[10+k]=r.grad_mu[k];}
 else {ab::AdaptiveConfig cfg;cfg.tol.mu_atol=0;cfg.tol.mu_rtol=tol;cfg.with_jacobian=false;cfg.gradient_policy=ab::GradientPolicy::None;ab::AdaptiveWorkspace workspace;auto r=ab::epoch_seeded_radial_frontier(params,u,vs,cfg,workspace);out[0]=r.integral.mu;out[1]=r.integral.estimated_abs_error_mu;out[2]=r.integral.value_converged;out[4]=r.integral.stats.node_evaluations;}
}
