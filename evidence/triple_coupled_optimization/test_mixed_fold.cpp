#include "lcbinint/magnification/algebraic_boundary/triple/mixed_fold_rule.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){double worst=0;for(int mode:{0,1})for(int k=0;k<=2;++k){const auto& q=mixed_fold_rule(3);double sum=0;for(size_t j=0;j<q.x.size();++j)sum+=q.w[j]*std::pow(q.x[j],k)*(mode?std::sqrt((1-q.x[j])*(1+q.x[j])):1);const double exact=k%2?0:mode?(k==0?std::acos(-1.)/2:std::acos(-1.)/8):2./(k+1);worst=std::max(worst,std::abs(sum-exact));}std::cout<<"mixed polynomial/fold moments maximum error "<<worst<<"\n";return worst<1e-13?0:1;}
