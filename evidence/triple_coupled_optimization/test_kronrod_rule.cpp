#include "lcbinint/magnification/algebraic_boundary/triple/gauss_kronrod_rule.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){int count=0;double worst=0;for(int level:{1,2,3}){const auto& q=gradient_kronrod_rule(level);const int degree=level==1?5:level==2?13:23;for(int k=0;k<=degree;++k){long double sum=0;for(size_t j=0;j<q.x.size();++j)sum+=(long double)q.w[j]*std::pow((long double)q.x[j],k);const long double expected=k%2?0:2.L/(k+1);worst=std::max(worst,double(std::abs(sum-expected)));++count;}}
 const auto& fine=gradient_kronrod_rule(3);const auto& coarse=gradient_kronrod_rule(2);for(size_t j=0;j<coarse.x.size();++j)if(coarse.x[j]!=fine.x[2*j+1])return 2;
 for(int k=0;k<15;k+=2)for(int d=0;d<=6;++d){double predicted=0;for(int j=0;j<7;++j)predicted+=fine.interp[(k/2)*7+j]*std::pow(coarse.x[j],d);worst=std::max(worst,std::abs(predicted-std::pow(fine.x[k],d)));}
 std::cout<<count<<" Gaussian/Kronrod moments plus interpolation/nesting maximum error "<<worst<<"\n";return worst<1e-12?0:1;}
