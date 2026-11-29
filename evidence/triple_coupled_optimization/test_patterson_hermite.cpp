#include "lcbinint/magnification/algebraic_boundary/triple/patterson_hermite_rule.hpp"
#include <iostream>
#include <cassert>
int main(){using namespace lcbinint::algebraic_boundary::triple::fused_detail;double worst=0;int count=0;for(int level=1;level<=4;++level){const auto& q=patterson_hermite_rule(level);const int n=q.x.size();for(int degree=0;degree<2*n;++degree){long double sum=0;for(int i=0;i<n;++i)sum+=q.value[i]*powl(q.x[i],degree)+(degree?q.derivative[i]*degree*powl(q.x[i],degree-1):0);const double exact=degree%2?0:2./(degree+1);worst=std::max(worst,std::abs(double(sum)-exact));++count;}}std::cout<<count<<" moments max "<<worst<<'\n';assert(worst<2e-13);}
