#include "lcbinint/magnification/algebraic_boundary/triple/gauss_kronrod_rule.hpp"
#include <cassert>
#include <iostream>
int main(){using namespace lcbinint::algebraic_boundary::triple;int count=0;double worst=0;for(int l=1;l<=3;++l){const auto& q=gradient_kronrod_rule(l);const int degree=l==1?3:l==2?13:23;for(int p=0;p<=degree;++p){long double total=0;for(unsigned k=0;k<q.x.size();++k){assert(q.w[k]>0);total+=q.w[k]*powl(q.x[k],p);}worst=std::max(worst,std::abs(double(total)-(p%2?0:2./(p+1))));++count;}if(l>1){const auto& old=gradient_kronrod_rule(l-1);for(unsigned k=0;k<old.x.size();++k)assert(q.x[2*k+1]==old.x[k]);}}std::cout<<count<<" nested positive-rule moments max "<<worst<<'\n';assert(worst<2e-14);}
