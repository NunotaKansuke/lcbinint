#include "polynomial_sign.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/angular_topology.hpp"
#include <chrono>
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
using Clock=std::chrono::steady_clock;
template<class T> void run(const Geometry&p) {
 auto start=Clock::now();point_polynomial_detail::Cache<T> cache(p);auto built=Clock::now();int good=0,bad=0,total=0;double formation=0;
 for(int i=0;i<100;++i){double R=.5+i*.01;auto topology=angular_topology(R,p);if(!topology.completed)continue;auto b=Clock::now();auto q=cache.at(R);formation+=std::chrono::duration<double>(Clock::now()-b).count();
 for(auto root:topology.roots){double theta=(root.lo+root.hi)*.5,t=std::tan(theta*.5);bool chart=std::abs(t)>1;if(chart)t=-1/t;for(double eps:{1e-6,1e-12})for(int s:{-1,1}){double x=t+s*eps;int sign=q.sign(x,chart);auto v=physical_detail::Ray<__float128>(__float128(R),p).value(__float128(x),chart);++total;if(sign){++good;if(!v || (sign>0)!=(*v>0))++bad;}}}}
 auto r=cache.at(.93);volatile int sink=0;auto t=Clock::now();for(int i=0;i<100000;++i)sink+=r.sign(-.5+double(i%100)*.01,false);auto e=Clock::now();
 std::cout<<sizeof(T)<<" construct="<<std::chrono::duration<double>(built-start).count()<<" radius_total="<<formation<<" signs="<<good<<"/"<<total<<" bad="<<bad<<" point_seconds="<<std::chrono::duration<double>(e-t).count()<<"\n";
 if(bad)throw std::logic_error("sign mismatch");
}
int main(){Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};run<double>(p);run<long double>(p);}
