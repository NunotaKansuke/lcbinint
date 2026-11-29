#include "regular_cache.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
using namespace lcbinint;
namespace tr=lcbinint::algebraic_boundary::triple;
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){if(argc!=6)return 2;std::string engine=argv[1];double limb=std::stod(argv[3]),tol=std::stod(argv[4]);int repeats=std::stoi(argv[5]);SourcePosition s;double rho;std::cin>>s.x>>s.y>>rho;std::array<Complex,3>z;std::array<double,3>m;for(int j=0;j<3;++j){double x,y;std::cin>>x>>y>>m[j];z[j]={x,y};}auto p=tr::primary_frame(z,{s.x,s.y},rho,m[1],m[2]).geometry;regular_cache_probe::Tree tree(p);magnification::PointSourceMagnifier point;tr::IntegrationOptions options;options.absolute_tolerance=0;options.relative_tolerance=tol;model::TripleLensGeometry g;auto lenses=p.lenses();for(int j=0;j<3;++j)g.lens_positions[j]={lenses[j].real(),lenses[j].imag()};g.masses=p.masses();std::cout<<std::setprecision(17);
 for(int k=0;k<repeats;++k){auto start=Clock::now();int count=tree.count({p.X,p.Y},p.rho);tr::RadialEventDomain domain;std::vector<Complex>proposals;if(count>0){auto images=point.triple_images(g,{p.X,p.Y});for(auto i:images)proposals.push_back({i.position.x,i.position.y});if(proposals.size()==size_t(count)){auto bs=regular_cache_probe::boundary_disks(p,proposals);domain=regular_cache_probe::polar_domain(p,bs,proposals);}}
 double prep=std::chrono::duration<double>(Clock::now()-start).count();auto r=tr::integrate(p,limb,options,nullptr,domain.completed?&domain:nullptr,engine!="tensor");double dt=std::chrono::duration<double>(Clock::now()-start).count();std::cout<<"{\"repeat\":"<<k<<",\"seconds\":"<<dt<<",\"preparation_seconds\":"<<prep<<",\"domain\":"<<domain.completed<<",\"domain_boxes\":"<<domain.boxes.size()<<",\"mu\":"<<r.magnification<<",\"error_estimate\":"<<r.error_estimate<<",\"converged\":"<<(r.converged&&r.support_complete?"true":"false")<<",\"stop\":\""<<r.reason<<"\",\"nodes\":"<<r.value_evaluations<<",\"quad\":"<<r.quad_samples<<",\"boxes\":"<<r.support.boxes<<",\"events\":"<<r.support.events.size()<<"}"<<std::endl;}}
