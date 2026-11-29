#include "lcbinint/magnification/algebraic_boundary/triple/patterson_rule.hpp"
#include <cassert>
#include <iostream>
int main(){using namespace lcbinint::algebraic_boundary::triple;const auto& q=patterson_rule(6);const auto& old=patterson_rule(5);for(int k=0;k<31;++k)assert(q.x[2*k+1]==old.x[k]);double worst=0;for(int p=0;p<=95;++p){long double total=0;for(int k=0;k<63;++k){assert(q.w[k]>0);total+=q.w[k]*powl(q.x[k],p);}worst=std::max(worst,std::abs(double(total)-(p%2?0:2./(p+1))));}assert(worst<2e-14);std::cout<<"96 moments max "<<worst<<"; positive63, bitwise nested31\n";}
