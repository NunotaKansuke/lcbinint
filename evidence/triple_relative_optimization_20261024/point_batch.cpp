#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
using namespace lcbinint;
namespace tr=algebraic_boundary::triple;
int main(int argc,char**argv){if(argc!=4)return 2;double tolerance=std::stod(argv[1]),limb=std::stod(argv[2]);int count=std::stoi(argv[3]);double x,y,rho;std::cin>>x>>y>>rho;std::array<Complex,3>lenses;std::array<double,3>masses;for(int j=0;j<3;++j){double a,b;std::cin>>a>>b>>masses[j];lenses[j]={a,b};}std::vector<Complex> sources{{x,y}};for(int i=0;i<count;++i){std::cin>>x>>y;sources.emplace_back(x,y);}tr::PreparedRegularSupport prepared;tr::IntegrationOptions options;options.absolute_tolerance=0;options.relative_tolerance=tolerance;std::cout<<std::setprecision(17);
 for(int i=0;i<=count;++i){auto p=tr::primary_frame(lenses,sources[i],rho,masses[1],masses[2]).geometry;auto start=std::chrono::steady_clock::now();auto plan=prepared.plan(p,tolerance);auto result=tr::integrate(p,limb,options,plan.completed?&plan:nullptr);double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();std::cout<<"{\"index\":"<<i-1<<",\"seconds\":"<<seconds<<",\"mu\":"<<result.magnification<<",\"error_estimate\":"<<result.error_estimate<<",\"converged\":"<<(result.converged&&result.support_complete?"true":"false")<<",\"support_route\":\""<<result.support.reason<<"\",\"bounded_components\":"<<result.support.excluded_images.size()<<"}"<<std::endl;}}
