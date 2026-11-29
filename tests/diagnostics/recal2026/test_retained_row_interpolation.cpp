#include "lcbinint/magnification/retained_row_interpolation.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace lcbinint::magnification::detail;
int main() {
    for(int degree=0;degree<=4;++degree) {
        std::array<double,6> v;
        for(int j=0;j<6;++j)v[j]=std::pow(j-2,degree);
        const auto r=retained_row_midpoint(v);
        const double actual=std::abs(r[0]-std::pow(.5,degree));
        if(degree<=3){assert(actual<1e-14);assert(r[1]<1e-14);}
        else assert(std::abs(actual-r[1])<1e-14);
    }
    std::array<double,6> linear{1,3,5,7,9,11};
    const auto r=retained_row_midpoint(linear);assert(r[0]==6 && r[1]==0);
    for(int degree=0;degree<=6;++degree) {
        std::array<double,7> v;
        for(int j=0;j<7;++j)v[j]=std::pow(j-3,degree);
        const auto d=retained_core_derivatives(v,1);
        assert(std::abs(d[0]-(degree==1?1:0))<1e-12);
        assert(std::abs(d[1]-(degree==3?6:0))<1e-12);
    }
    // Euler-Maclaurin differences exactly reproduce the finer trapezoid
    // for polynomial cores through degree five, without finer core samples.
    for(int degree=0;degree<=5;++degree) {
        auto f=[&](double x){return std::pow(x,degree);};
        double coarse=0,fine=0;
        for(int j=0;j<=8;++j)coarse+=(j==0||j==8?.5:1)*f(j);
        for(int j=0;j<=16;++j)fine+=(j==0||j==16?.5:1)*f(j*.5)*.5;
        auto derivative=[&](double x,int order){if(degree<order)return 0.;double a=1;for(int k=0;k<order;++k)a*=degree-k;return a*std::pow(x,degree-order);};
        RetainedRowCore c;c.spacing=1;c.trapezoid_area=coarse;
        c.derivative1=derivative(8,1)-derivative(0,1);c.derivative3=derivative(8,3)-derivative(0,3);
        assert(std::abs(retained_core_fine_equivalent(c,.5)[0]-fine)<1e-10);
    }
    std::cout<<"cubic exactness and quartic leading defect: PASS\n";
}
