#include "lcbinint/magnification/algebraic_boundary/triple/angular_sector_certificate.hpp"
#include "sector-certificate-before-optimization.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/shape_transport.hpp"
#include <iostream>
#include <cassert>
#include <time.h>
#include <sched.h>
using namespace lcbinint::algebraic_boundary::triple;
struct Band{Geometry p;AngularTopology topology;shape_gradient_detail::RadiusAnchor anchor;double a,b,sa,sb;std::shared_ptr<point_polynomial_detail::Cache<double>> tape;std::vector<RadialEvent> events;};
double clock_ns(){timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return 1e9*t.tv_sec+t.tv_nsec;}
int main(){cpu_set_t cpus;CPU_ZERO(&cpus);CPU_SET(0,&cpus);sched_setaffinity(0,sizeof(cpus),&cpus);std::vector<Band> bands;
for(auto p:{Geometry{.1,.15,.15,.2,.08,1.,-.4,.6},Geometry{.1258549239677236,.06379371886791989,.3,.2,.08,1.,-.4,.6}}){PreparedRegularSupport support;auto plan=support.plan(p,1e-4,200000,false);assert(plan.completed);auto tape=std::make_shared<point_polynomial_detail::Cache<double>>(p);std::vector<double> radii{plan.rmin,plan.rmax};for(auto& e:plan.events){assert(refine_event_center(e,p,true,nullptr,true));radii.push_back(e.radius);}std::sort(radii.begin(),radii.end());radii.erase(std::unique(radii.begin(),radii.end()),radii.end());for(std::size_t i=1;i<radii.size();++i){double a=radii[i-1],b=radii[i],R=.5*(a+b),sa=a,sb=b;for(auto e:plan.events){if(e.radius==a)sa=std::max(sa,e.radius_hi);if(e.radius==b)sb=std::min(sb,e.radius_lo);}auto t=angular_topology(R,p);if(!t.completed||t.arcs.size()<2)continue;shape_gradient_detail::RadiusAnchor anchor;anchor.radius=R;shape_gradient_detail::Ray ray(p,R);for(auto arc:t.arcs){double unused=0;auto l=ray.sample<false>(arc.lo,unused),h=ray.sample<false>(arc.hi,unused);anchor.arcs[anchor.count++]={arc.lo,arc.hi,-l.dR/l.dtheta,-h.dR/h.dtheta};}bands.push_back({p,t,anchor,a,b,sa,sb,tape,plan.events});}}
const auto run=[&](bool optimized){int count=0;for(auto& f:bands)for(bool positive:{false,true}){if(optimized)count+=bool(sector_certificate_detail::certify_following_folds(f.p,f.topology,f.anchor,f.a,f.b,f.sa,f.sb,*f.tape,positive,f.events));else count+=bool(sector_certificate_baseline_detail::certify_following_folds(f.p,f.topology,f.anchor,f.a,f.b,f.sa,f.sb,*f.tape,positive,f.events));}return count;};const int old=run(false),now=run(true);std::cout<<"proof counts "<<old<<" "<<now<<'\n';assert(old==now);std::array<std::vector<double>,2> times;
for(int k=0;k<28;++k)for(int j=0;j<2;++j){const int which=(k+j)%2;const double t=clock_ns();assert(run(which)==old);const double elapsed=(clock_ns()-t)/1e6;if(k>=4)times[which].push_back(elapsed);}
for(int j=0;j<2;++j){std::cout<<(j?"optimized":"before");for(double x:times[j])std::cout<<" "<<x;std::cout<<'\n';std::sort(times[j].begin(),times[j].end());}std::cout<<"median proof-only ms "<<.5*(times[0][11]+times[0][12])<<" -> "<<.5*(times[1][11]+times[1][12])<<'\n';}
