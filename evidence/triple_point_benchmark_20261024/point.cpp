#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
using namespace lcbinint;
namespace tr=lcbinint::algebraic_boundary::triple;
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){
 if(argc!=6)return 2;
 std::string engine=argv[1];int bins=std::stoi(argv[2]);double limb=std::stod(argv[3]),tol=std::stod(argv[4]);int repeats=std::stoi(argv[5]);
 model::TripleLensGeometry g;SourcePosition s;double rho;std::cin>>s.x>>s.y>>rho;
 std::array<Complex,3> z;for(int i=0;i<3;++i){std::cin>>g.lens_positions[i].x>>g.lens_positions[i].y>>g.masses[i];z[i]={g.lens_positions[i].x,g.lens_positions[i].y};}
 auto p=tr::primary_frame(z,{s.x,s.y},rho,g.masses[1],g.masses[2]).geometry;
 magnification::FiniteSourceSettings cfg;cfg.finite_mode=1;cfg.automatic_source_bins=false;cfg.source_bins=bins;cfg.max_source_bins=bins;cfg.adaptive_hex_threshold=0;cfg.finite_source_tol=tol;cfg.finite_source_reltol=0;cfg.limb_darkening_c=limb;
 magnification::FiniteSourceMagnifier flood(cfg);magnification::PointSourceMagnifier point;
 tr::IntegrationOptions opt;opt.absolute_tolerance=tol;opt.relative_tolerance=0;
 tr::RadialEventPlan plan;double prep=0;
 if(engine=="prepared"){auto t=Clock::now();plan=tr::radial_event_plan(p,opt.event_box_budget);prep=std::chrono::duration<double>(Clock::now()-t).count();}
 std::cout<<std::setprecision(17);
 auto num=[](double v){if(std::isfinite(v))std::cout<<v;else std::cout<<"null";};
 for(int i=0;i<repeats;++i){auto t=Clock::now();double mu,err;bool ok;std::string stop;int method=-1;size_t nodes=0,quad=0,boxes=0;
 if(engine=="flood"){auto ps=point.triple_mag0(g,s);auto r=flood.triple_mag(g,s,rho,ps.magnification,&point);mu=r.magnification;err=r.error_estimate;ok=r.converged;stop=r.decision.reason;method=int(r.decision.method);}
 else {auto r=tr::integrate(p,limb,opt,engine=="prepared"?&plan:nullptr);mu=r.magnification;err=r.error_estimate;ok=r.converged&&r.support_complete;stop=r.reason;nodes=r.value_evaluations;quad=r.quad_samples;boxes=r.support.boxes;}
 double dt=std::chrono::duration<double>(Clock::now()-t).count();std::cout<<"{\"repeat\":"<<i<<",\"seconds\":"<<dt<<",\"preparation_seconds\":"<<prep<<",\"mu\":";num(mu);std::cout<<",\"error_estimate\":";num(err);std::cout<<",\"converged\":"<<(ok?"true":"false")<<",\"method\":"<<method<<",\"stop\":\""<<stop<<"\",\"nodes\":"<<nodes<<",\"quad\":"<<quad<<",\"boxes\":"<<boxes<<"}"<<std::endl;
 }
}
