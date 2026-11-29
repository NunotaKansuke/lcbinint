#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "lcbinint/magnification/algebraic_boundary/seeded_radial_frontier_value.hpp"
#include <chrono>
namespace py=pybind11;
py::dict forced(py::array_t<double,py::array::c_style|py::array::forcecast> x,py::array_t<double,py::array::c_style|py::array::forcecast> y,double s,double q,double rho,double ld,double tol){
 if(x.ndim()!=1||y.ndim()!=1||x.size()!=y.size())throw std::invalid_argument("matching vectors required");
 auto n=x.size();py::array_t<double> stages({n,py::ssize_t(12)});auto kk=stages.mutable_unchecked<2>();py::array_t<double> mu(n),err(n),seconds(n);py::array_t<bool> conv(n),coverage(n);py::array_t<long long> nodes(n);auto a=x.unchecked<1>(),b=y.unchecked<1>();auto mm=mu.mutable_unchecked<1>(),ee=err.mutable_unchecked<1>(),tt=seconds.mutable_unchecked<1>();auto cc=conv.mutable_unchecked<1>(),ss=coverage.mutable_unchecked<1>();auto nn=nodes.mutable_unchecked<1>();
 lcbinint::magnification::FiniteSourceSettings settings;settings.limb_darkening_c=ld;settings.finite_source_tol=tol;settings.finite_source_reltol=tol;
 lcbinint::magnification::FiniteSourceMagnifier finite(settings);finite.clear_binary_epoch_caches();
 {
 py::gil_scoped_release release;
 for(py::ssize_t i=0;i<n;++i){
  auto start=std::chrono::steady_clock::now();lcbinint::magnification::PointSourceMagnifier point;lcbinint::SourcePosition source{a(i),b(i)};
  auto seeds=lcbinint::algebraic_boundary::make_caustic_aware_binary_seeds(finite,point,s,q,source,rho);
  auto seed_end=std::chrono::steady_clock::now();lcbinint::algebraic_boundary::LensParams params{a(i),b(i),rho,q,s,true};lcbinint::algebraic_boundary::AdaptiveWorkspace workspace;
  auto result=lcbinint::algebraic_boundary::epoch_seeded_radial_frontier_value(params,ld,seeds.radial_seeds,tol,tol,workspace);
  kk(i,0)=std::chrono::duration<double>(seed_end-start).count();kk(i,1)=result.frontier.planning_ms/1000.;kk(i,2)=result.frontier.integration_ms/1000.;kk(i,3)=result.frontier.seeds;kk(i,4)=result.frontier.radius_probes;kk(i,5)=result.frontier.bands;kk(i,6)=result.integral.stats.reused_nodes;kk(i,7)=result.integral.stats.unique_nodes;kk(i,8)=result.integral.stats.root_anchors;kk(i,9)=result.integral.stats.panels;kk(i,10)=result.frontier.invariant_count_probes;kk(i,11)=result.frontier.sturm_count_probes;tt(i)=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();mm(i)=result.integral.mu;ee(i)=result.integral.estimated_abs_error_mu;cc(i)=result.integral.value_converged;ss(i)=result.frontier.coverage_certified;nn(i)=result.integral.stats.node_evaluations;
 }
 }
 py::dict out;out["mu"]=mu;out["error"]=err;out["seconds"]=seconds;out["value_converged"]=conv;out["coverage_certified"]=coverage;out["nodes"]=nodes;out["stages"]=stages;return out;
}
PYBIND11_MODULE(_boundary_integral_bench,m){m.def("forced",&forced);}
