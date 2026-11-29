#include "lcbinint/magnification/algebraic_boundary/triple/smooth_source.hpp"
#include <ctime>
#include <vector>
#include <algorithm>
namespace tr=lcbinint::algebraic_boundary::triple;
namespace ss=tr::smooth_source;
double cpu(){timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
extern "C" void check(double X,double Y,double rho,double limb,int level,int angles,double*out){
 tr::Geometry p{X,Y,rho,.2,.08,1.,-.4,.6};tr::PreparedRegularSupport prepared;
 auto plan=prepared.plan(p,1e-4,1000000,false);out[0]=plan.completed;out[1]=plan.expected_images;out[2]=plan.component_images.size();
 if(!plan.completed || plan.expected_images<4 || plan.component_images.size()!=std::size_t(plan.expected_images) || !plan.excluded_images.empty())return;
 lcbinint::model::TripleLensGeometry geom;geom.masses=p.masses();auto lens=p.lenses();for(int j=0;j<3;++j)geom.lens_positions[j]={lens[j].real(),lens[j].imag()};
 lcbinint::magnification::PointSourceMagnifier all;
 // General degree-ten candidate solve at every sample. This path may
 // warm-start all ten roots; it does not use the certified four-image list.
 std::vector<tr::Complex> sources;std::vector<double>w;auto weights=ss::weights(level,limb);double norm=0;for(double x:weights)norm+=x;
 for(int k=1;k<(1<<level);++k){double z=(1+lcbinint::algebraic_boundary::fejer_node(level,k))*.5,r=std::sqrt((1-z)*(1+z));
  for(int j=0;j<angles;++j){double t=2*acos(-1.)*j/angles;sources.emplace_back(X+rho*r*cos(t),Y+rho*r*sin(t));w.push_back(weights[k-1]/(norm*angles));}}
 double tracked=0,general=0,maxrel=0;int wrong=0,failed=0;std::vector<double>mu;
 for(std::size_t i=0;i<sources.size();++i){auto s=sources[i];auto fast=ss::point(s,1e-14,p,plan.component_images,true);if(!fast.ok)++failed;
  auto images=all.triple_images(geom,{s.real(),s.imag()});wrong+=images.size()!=plan.component_images.size();double m=0;for(auto image:images)m+=1/std::abs(image.jacobian_determinant);
  maxrel=std::max(maxrel,std::abs(fast.mu.value-m)/m);tracked+=w[i]*fast.mu.value;general+=w[i]*m;mu.push_back(m);}
 out[3]=sources.size();out[4]=tracked;out[5]=general;out[6]=maxrel;out[7]=wrong;out[8]=failed;
 volatile double sink=0;int repeats=level<=3?32:1;double start=cpu();
 for(int repeat=0;repeat<repeats;++repeat)for(auto s:sources){auto v=ss::point(s,1e-14,p,plan.component_images,true);sink+=v.mu.value;}
 out[9]=(cpu()-start)/repeats;
 start=cpu();for(int repeat=0;repeat<repeats;++repeat)for(auto s:sources){auto images=all.triple_images(geom,{s.real(),s.imag()});for(auto image:images)sink+=1/std::abs(image.jacobian_determinant);}
 out[10]=(cpu()-start)/repeats;
 start=cpu();for(int repeat=0;repeat<(level<=3?8:1);++repeat)for(auto s:sources){lcbinint::magnification::PointSourceMagnifier cold;auto images=cold.triple_images(geom,{s.real(),s.imag()});for(auto image:images)sink+=1/std::abs(image.jacobian_determinant);}
 out[12]=(cpu()-start)/(level<=3?8:1);out[11]=sink;
}
