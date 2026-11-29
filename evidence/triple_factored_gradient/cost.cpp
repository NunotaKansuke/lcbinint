#include "lcbinint/magnification/algebraic_boundary/triple/factored_gradient.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/angular_topology.hpp"
#include <chrono>
#include <iostream>
#include <sched.h>
using namespace lcbinint::algebraic_boundary::triple;
volatile double sink=0;
template<class F> double time_us(int n,F f){auto a=std::chrono::steady_clock::now();for(int k=0;k<n;++k)f(k);return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a).count()/n;}
int main(){cpu_set_t cpu;CPU_ZERO(&cpu);CPU_SET(0,&cpu);sched_setaffinity(0,sizeof(cpu),&cpu);Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};double R=.93;std::array<double,8> motion{};auto top=angular_topology(R,p);auto a=top.arcs[0];local_precision::Arc<true> q;local_precision::endpoint(R,a.lo,p,q.lo);local_precision::endpoint(R,a.hi,p,q.hi);auto l=local_precision::evaluate<true>(local_precision::Q(R),q.lo,p),h=local_precision::evaluate<true>(local_precision::Q(R),q.hi,p);for(int j=0;j<8;++j){q.dlo[j]=-l.dp[j]/l.dtheta;q.dhi[j]=-h.dp[j]/h.dtheta;}factored_gradient::Radius radius(R,p,motion);factored_gradient::Arc arc;arc.initialize(radius,q);std::cout<<"coefficient_us "<<time_us(1000,[&](int k){factored_gradient::Radius r(R+k*1e-9,p,motion);sink=r.coefficients[0].v.value;})<<"\n";std::cout<<"arc_setup_us "<<time_us(1000,[&](int){factored_gradient::Arc aa;aa.initialize(radius,q);sink=aa.lo.v.value;})<<"\n";std::cout<<"factored_sample_us "<<time_us(10000,[&](int k){auto v=arc.evaluate(.5+k*1e-6,radius);sink=v.d[2].value;})<<"\n";local_precision::GradientRay qr(R,p);std::cout<<"quad_jet_us "<<time_us(10000,[&](int k){auto v=qr.evaluate(q.lo+(q.hi-q.lo)*local_precision::Q(.5+k*1e-6));sink=double(v.dp[2]);})<<"\n";}
