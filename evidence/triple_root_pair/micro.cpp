#include "lcbinint/magnification/algebraic_boundary/triple/root_pair.hpp"
#include <iostream>
#include <time.h>
#include <sched.h>
using namespace lcbinint::algebraic_boundary::triple;
double now(){timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(){cpu_set_t cpus;CPU_ZERO(&cpus);CPU_SET(0,&cpus);sched_setaffinity(0,sizeof(cpus),&cpus);Geometry p{.12,.08,.25,.08,.02,1.25,-.6,.4};std::array<double,8> v{};volatile double sink=0;double begin=now();for(int i=0;i<1000;++i){root_pair_detail::Coefficients<8> c(1+i*1e-7,p,v);sink+=c.coefficients[0].value+c.coefficients[4].dp[3];}std::cout<<"coefficient8 us "<<(now()-begin)*1e3<<"\n";begin=now();for(int i=0;i<1000;++i){root_pair_detail::Coefficients<0> c(1+i*1e-7,p,{});sink+=c.coefficients[0].value;}std::cout<<"coefficient0 us "<<(now()-begin)*1e3<<" sink "<<sink<<"\n";}
