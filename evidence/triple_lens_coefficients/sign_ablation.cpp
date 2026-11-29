#include "lcbinint/magnification/algebraic_boundary/triple/angular_topology.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
template<class T> void run(){Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};point_polynomial_detail::LensCache<T> lens(p);int direct[4]{},factored[4]{},total[4]{};double steps[]={1e-6,1e-8,1e-10,1e-12};
 for(int source=0;source<5;++source){p.X=.1+.005*source;p.Y=.15-.003*source;point_polynomial_detail::Cache<T> a(p);auto b=lens.query(p);
 for(int i=0;i<100;++i){double R=.5+i*.01;auto top=angular_topology(R,p);if(!top.completed)continue;auto ac=a.at(R),bc=b.at(R);for(auto root:top.roots){double t=std::tan((root.lo+(root.hi-root.lo)*.5)*.5);bool chart=std::abs(t)>1;if(chart)t=-1/t;for(int k=0;k<4;++k)for(int s:{-1,1}){double point=t+s*steps[k];++total[k];if(ac.sign(point,chart))++direct[k];if(bc.sign(point,chart))++factored[k];}}}}
 for(int k=0;k<4;++k)std::cout<<sizeof(T)<<" step="<<steps[k]<<" direct="<<direct[k]<<" factored="<<factored[k]<<" total="<<total[k]<<"\n";
}
int main(){run<double>();run<long double>();}
