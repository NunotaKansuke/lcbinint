#include "lcbinint/magnification/algebraic_boundary/source_disk_gradient.hpp"
#include "lcbinint/magnification/algebraic_boundary/seeded_radial_frontier_value.hpp"
#include <ctime>
namespace ab=lcbinint::algebraic_boundary;
using namespace lcbinint;
double cpu(){timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
struct State {magnification::FiniteSourceMagnifier finite{magnification::FiniteSourceSettings{}};magnification::PointSourceMagnifier point;ab::AdaptiveWorkspace workspace;};
extern "C" void* create(){return new State;}
extern "C" void destroy(void*p){delete static_cast<State*>(p);}
void run(void* ptr,int mode,double X,double Y,double rho,double q,double separation,double limb,double rtol,double*out){
 auto&s=*static_cast<State*>(ptr);ab::LensParams p{X-q/(1+q)*separation,Y,rho,q,separation,true};
 ab::FusedGradientOptions opt{0,rtol};double start=cpu();
 ab::source_disk_detail::diagnostic_value_only=mode==4;
 if(mode<=1 || mode==4){ab::FusedGradientResult r;int images=0;bool used=ab::source_disk_detail::evaluate(p,limb,opt,s.finite,s.point,r,images,mode==1 || mode==4);
  out[0]=0;out[1]=cpu()-start;out[2]=used?r.mu:NAN;out[3]=r.value_error_estimate;out[4]=used&&r.value_converged;out[5]=used;out[6]=r.node_evaluations;out[7]=images;out[8]=used&&mode!=4&&std::all_of(r.gradient_valid.begin(),r.gradient_valid.end(),[](bool x){return x;});for(int j=0;j<5;++j)out[10+j]=r.grad_mu[j];return;}
 auto seeds=ab::make_caustic_aware_binary_seeds(s.finite,s.point,separation,q,{p.xs,p.ys},rho);double ready=cpu();out[0]=ready-start;out[7]=seeds.support_proven;
 if(mode==2){std::vector<std::array<double,2>> positions;for(auto z:seeds.radial_seeds)positions.push_back({z.re,z.im});auto r=ab::epoch_fused_gradient(p,limb,positions,opt,{},&seeds.support_plan);
  out[1]=cpu()-ready;out[2]=r.mu;out[3]=r.value_error_estimate;out[4]=r.value_converged;out[5]=0;out[6]=r.node_evaluations;out[8]=std::all_of(r.gradient_valid.begin(),r.gradient_valid.end(),[](bool x){return x;});for(int j=0;j<5;++j)out[10+j]=r.grad_mu[j];}
 else {auto r=ab::epoch_seeded_radial_frontier_value(p,limb,seeds.radial_seeds,0,rtol,s.workspace,&seeds.support_plan);out[1]=cpu()-ready;out[2]=r.integral.mu;out[3]=r.integral.estimated_abs_error_mu;out[4]=r.integral.value_converged;out[5]=0;out[6]=r.integral.stats.node_evaluations;out[8]=0;out[9]=int(r.integral.value_stop_reason);}
}

thread_local std::string error;
extern "C" const char* last_error(){return error.c_str();}
extern "C" void evaluate(void* ptr,int mode,double X,double Y,double rho,double q,double separation,double limb,double rtol,double*out){
 error.clear();try{run(ptr,mode,X,Y,rho,q,separation,limb,rtol,out);}catch(const std::exception&e){error=e.what();out[2]=NAN;out[4]=out[8]=0;out[9]=-1;}catch(...){error="unknown exception";out[2]=NAN;out[4]=out[8]=0;out[9]=-2;}
}
