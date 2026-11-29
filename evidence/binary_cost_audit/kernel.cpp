#include "lcbinint/magnification/algebraic_boundary/seeded_radial_frontier_value.hpp"
#include "lcbinint/magnification/algebraic_boundary/fused_gradient.hpp"
namespace ab=lcbinint::algebraic_boundary;
struct State {ab::LensParams p;std::vector<ab::Cplx<double>> value_seeds;std::vector<std::array<double,2>> gradient_seeds;ab::RadialSupportPlan plan;};
extern "C" void* binary_create(const double*p,int frame){auto s=new State;s->p={frame?p[0]-p[3]/(1+p[3])*p[4]:p[0],p[1],p[2],p[3],p[4],bool(frame)};const auto pf=ab::PrimaryFrame::from(s->p);auto seeds=ab::exact_support_detail::seeds(pf);if(!seeds.completed){delete s;return nullptr;}s->gradient_seeds=std::move(seeds.seeds);for(auto z:s->gradient_seeds)s->value_seeds.push_back({z[0],z[1]});s->plan=ab::exact_support_detail::radial_plan(pf);return s;}
extern "C" void binary_destroy(void*p){delete static_cast<State*>(p);}
extern "C" void binary_evaluate(void*p,double limb,double tol,int gradient,double*out){auto&s=*static_cast<State*>(p);out[9]=s.plan.completed;
 if(gradient==2){const auto r=ab::epoch_precise_value(s.p,limb,s.gradient_seeds,0,tol);out[0]=r.mu;out[1]=r.value_error_estimate;out[2]=r.value_converged;out[3]=r.support_certified;out[4]=r.node_evaluations;}
 else if(gradient){ab::FusedGradientOptions o;o.mu_atol=0;o.mu_rtol=tol;const auto r=ab::epoch_fused_gradient(s.p,limb,s.gradient_seeds,o,s.plan.completed?&s.plan:nullptr);out[0]=r.mu;out[1]=r.value_error_estimate;out[2]=r.value_converged;out[3]=r.support_certified;out[4]=r.node_evaluations;for(int j=0;j<5;++j)out[10+j]=r.grad_mu[j];out[5]=std::all_of(r.gradient_valid.begin(),r.gradient_valid.end(),[](bool x){return x;});}
 else{ab::AdaptiveWorkspace workspace;const auto r=ab::epoch_seeded_radial_frontier_value(s.p,limb,s.value_seeds,0,tol,workspace,s.plan.completed?&s.plan:nullptr);out[0]=r.integral.mu;out[1]=r.integral.estimated_abs_error_mu;out[2]=r.integral.value_converged;out[3]=r.frontier.coverage_certified;out[4]=r.integral.stats.node_evaluations;}}

extern "C" void public_evaluate(const double*p,double u,double tol,int gradient,double*out){
 lcbinint::magnification::FiniteSourceSettings settings;settings.limb_darkening_c=u;settings.finite_source_tol=0;settings.finite_source_reltol=tol;
 lcbinint::magnification::FiniteSourceMagnifier finite(settings);lcbinint::magnification::FiniteSourceResult r;
 lcbinint::magnification::AlgebraicBoundarySettings options;options.absolute_tolerance=0;options.relative_tolerance=tol;
 lcbinint::SourcePosition source{p[0]-p[3]/(1+p[3])*p[4],p[1]};
 if(gradient){auto j=finite.algebraic_boundary_binary_jacobian(p[4],p[3],source,p[2],options,&r,nullptr,true);for(int k=0;k<5;++k)out[10+k]=j.jacobian[k];out[5]=j.grad_reliable;}
 else finite.algebraic_boundary_binary_mag(p[4],p[3],source,p[2],options,&r,nullptr,true);
 out[0]=r.magnification;out[1]=r.error_estimate;out[2]=r.converged;out[3]=int(r.decision.method);out[4]=r.decision.estimated_evaluations;
}
