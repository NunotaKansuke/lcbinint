#include <bits/stdc++.h>
#define private public
#include "lcbinint/model/lens_model.hpp"
#undef private
#include "lcbinint/magnification/binary_caustic_enclosure.hpp"
using namespace lcbinint;
int main(){model::LensParameters p;
#include "params.inc"
p.orbital_motion_mode=LCBI_ORBIT_KEPLER;
model::ComputationOptions o;o.parallax_mode=1;o.vbm_compatible=1;o.finite_source_tol=o.finite_source_reltol=1e-3;
model::LensModel m(p,o);model::MagnificationExecutionPlan plan;plan.method=magnification::FiniteSourceMethod::algebraic_boundary_auto;plan.algebraic_boundary_atol=plan.algebraic_boundary_rtol=1e-3;plan.clear_binary_epoch_caches_before=true;
std::ifstream in("evidence/algebraic_lom_profile_20261019/times.txt");std::ofstream values("evidence/algebraic_lom_profile_20261019/driver-values.txt");values<<std::setprecision(17);
long n=0,cover=0,detail=0,reuse=0,disabled=0;double total=0,cover_time=0,detail_time=0;double t;
while(in>>t){auto& f=*m.finite_magnifier_;double a=f.caustic_enclosure_separation_,b=f.caustic_cache_separation_;bool va=f.caustic_enclosure_attempted_,vb=f.caustic_cache_valid_;auto start=std::chrono::steady_clock::now();auto r=m.magnification(t,plan);double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();total+=elapsed;n++;bool ca=f.caustic_enclosure_attempted_&&(!va||f.caustic_enclosure_separation_!=a),cb=f.caustic_cache_valid_&&(!vb||f.caustic_cache_separation_!=b);if(ca){cover++;cover_time+=elapsed;}else reuse++;if(cb){detail++;detail_time+=elapsed;}disabled+=f.caustic_interval_disabled_;values<<r.magnification<<'\n';}
std::cout<<"n "<<n<<" total "<<total<<" enclosure_rebuild_epochs "<<cover<<" seconds_in_those_epochs "<<cover_time<<" detailed_rebuild_epochs "<<detail<<" seconds_in_those_epochs "<<detail_time<<" interval_disabled_epochs "<<disabled<<" final_width "<<m.finite_magnifier_->caustic_enclosure_half_width_<<'\n';
for(double w:{0.,.25*p.rho,.025*p.rho,.0025*p.rho}){auto start=std::chrono::steady_clock::now();auto disks=magnification::detail::build_binary_caustic_enclosure(p.sep,1/p.q,4,32,w);std::cout<<"width "<<w<<" disks "<<disks.size()<<" seconds "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';}
}
