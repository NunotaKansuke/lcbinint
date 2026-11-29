#include "lcbinint/types.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <iostream>
#include <chrono>
using namespace lcbinint;namespace tr=algebraic_boundary::triple;
int main(int argc,char**argv){if(argc!=4)return 2;double u=std::stod(argv[1]),tol=std::stod(argv[2]);int n=std::stoi(argv[3]);SourcePosition source;double rho;std::cin>>source.x>>source.y>>rho;std::array<Complex,3> lenses;std::array<double,3> mass;for(int i=0;i<3;++i){double x,y;std::cin>>x>>y>>mass[i];lenses[i]={x,y};}auto base=tr::primary_frame(lenses,{source.x,source.y},rho,mass[1],mass[2]).geometry;tr::PreparedRegularSupport prepared;tr::IntegrationOptions options;options.relative_tolerance=tol;options.absolute_tolerance=0;double checksum=0;int failed=0;auto start=std::chrono::steady_clock::now();for(int i=-9;i<n;++i){auto p=base;p.X+=rho*.02*std::sin(i*.7);p.Y+=rho*.02*std::cos(i*.9);auto plan=prepared.plan(p,tol);auto value=tr::integrate(p,u,options,plan.completed?&plan:nullptr);checksum+=value.magnification;if(!value.converged || !value.support_complete)++failed;}std::cout<<"calls "<<n<<" failed "<<failed<<" checksum "<<checksum<<" seconds "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";return failed?1:0;}
