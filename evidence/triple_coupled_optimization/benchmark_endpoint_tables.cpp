#include "lcbinint/magnification/algebraic_boundary/triple/patterson_stream.hpp"
#include <ctime>
#include <iostream>
namespace tr=lcbinint::algebraic_boundary::triple;
volatile double sink;
double now(){timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec+1e-9*t.tv_nsec;}
int main(){tr::Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};constexpr int n=1000;double t=now();for(int i=0;i<n;++i){p.X=.1+i*1e-9;tr::root_pair_detail::RadialCache<0> c(p);double v=0;for(auto& q:c.coefficients)for(auto a:q.c)v+=a.value;for(auto& q:c.harmonics)for(auto a:q.c)v+=a.value;sink=v;}std::cout<<"scalar table constructor us "<<(now()-t)*1e6/n<<'\n';t=now();for(int i=0;i<n;++i){p.X=.1+i*1e-9;tr::point_polynomial_detail::Cache<double> c(p);double v=0;for(auto& q:c.coefficients)for(auto a:q.c)v+=a.value+a.error;sink=v;}std::cout<<"ball table constructor us "<<(now()-t)*1e6/n<<'\n';tr::root_pair_detail::RadialCache<0> c(p);tr::point_polynomial_detail::Cache<double> b(p);t=now();for(int i=0;i<100000;++i){auto a=c.at(.8+i*1e-6,{});double v=0;for(auto q:a)v+=q.value;sink=v;}std::cout<<"scalar table at ns "<<(now()-t)*1e9/100000<<'\n';t=now();for(int i=0;i<100000;++i){auto a=b.at(.8+i*1e-6);double v=0;for(auto q:a.c)v+=q.value+q.error;sink=v;}std::cout<<"ball table at ns "<<(now()-t)*1e9/100000<<'\n';}
