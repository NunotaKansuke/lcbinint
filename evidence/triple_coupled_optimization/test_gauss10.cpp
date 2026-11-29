#include "lcbinint/magnification/algebraic_boundary/triple/gradient_quadrature.hpp"
#include <cassert>
#include <iostream>
int main(){using namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail;const auto& q=gauss_rule(10);double worst=0;for(int p=0;p<20;++p){long double sum=0;for(int k=0;k<10;++k){assert(q.w[k]>0);sum+=q.w[k]*powl(q.x[k],p);}worst=std::max(worst,std::abs(double(sum)-(p%2?0:2./(p+1))));}const double bound=4*std::pow(7./3,3)*std::exp(6.25)*std::pow(4.,-20)/.75;assert(worst<2e-14&&bound<1e-6);std::cout<<"20 Gauss10 moments max "<<worst<<" scalar tail bound "<<bound<<'\n';}
