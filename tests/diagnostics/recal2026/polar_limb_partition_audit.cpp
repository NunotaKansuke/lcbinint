// Independent known-root and full-solver checks of the fast limb partition.
#include "lcbinint/magnification/adaptive_polar_roots.hpp"
#include "lcbinint/magnification/adaptive_polar_polynomial.hpp"
#include <random>
#include <iostream>
using namespace lcbinint::magnification::detail;
int main() {
    std::mt19937_64 rng(202610140701);std::uniform_real_distribution<long double> unit(0,1);
    unsigned accepted=0,fallback=0,failures=0,constructed_accepted=0;
    const auto check=[&](const std::array<long double,7>& c,double upper,const PolarRealRoots& cuts,
                         const PolarRealRoots& truth,bool constructed) {
        std::array<int,18> counts{};
        if(!polar_checked_limb_partition(c,upper,cuts,counts)) {++fallback;return;}
        ++accepted;if(constructed) ++constructed_accepted;
        long double lo=0;
        for(std::size_t j=0;j<=cuts.size();++j) {
            const long double hi=j<cuts.size() ? static_cast<double>(cuts[j]) : upper;
            int actual=0;for(long double r:truth) if(r>lo && r<hi) ++actual;
            if(actual!=counts[j]) ++failures;
            lo=hi;
        }
    };
    for(unsigned n=0;n<10000;++n) {
        std::array<long double,7> c{};c[0]=1;PolarRealRoots truth,cuts;
        for(int j=0;j<6;++j) {
            const long double r=.2L+j+.2L*unit(rng);truth.push_back(r);
            for(int k=j+1;k>0;--k) c[k]=c[k-1]-r*c[k];
            c[0]*=-r;
        }
        for(int j=0;j<5;++j) cuts.push_back(.5L*(truth[j]+truth[j+1])+(.1L*unit(rng)-.05L));
        check(c,8,cuts,truth,true);
    }
    for(unsigned n=0;n<12000;++n) {
        const long double s=std::pow(10.L,-.7L+1.3L*unit(rng));
        const long double q=std::pow(10.L,-5.L+5.L*unit(rng));
        const long double rho=std::pow(10.L,-6.L+6.L*unit(rng));
        const long double x=(2*unit(rng)-1)*(s+1),y=(2*unit(rng)-1)*rho;
        const double phi=6.283185307179586*static_cast<double>(unit(rng));
        const double old_phi=phi+static_cast<double>((2*unit(rng)-1)*.03L);
        const double upper=static_cast<double>(s+std::hypot(x,y)+rho+4);
        PolarLimbPolynomial model(s,1/(1+q),q/(1+q),x,y,rho*rho);
        const auto old=model.coefficients(std::cos(old_phi),std::sin(old_phi));
        const auto c=model.coefficients(std::cos(phi),std::sin(phi));
        std::array<long double,7> derivative{};
        for(int j=1;j<=6;++j) derivative[j-1]=j*old[j];
        PolarRealRoots cuts,truth;
        polar_real_polynomial_roots(derivative,5,0,upper,cuts);
        polar_real_polynomial_roots(c,6,0,upper,truth);
        check(c,upper,cuts,truth,false);
    }
    std::cout<<"{\"conditions\":22000,\"accepted\":"<<accepted<<",\"constructed_accepted\":"<<constructed_accepted
        <<",\"fallback\":"<<fallback<<",\"failures\":"<<failures<<"}\n";
    return failures ? 1 : 0;
}
