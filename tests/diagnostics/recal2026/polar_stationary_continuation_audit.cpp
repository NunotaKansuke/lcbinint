// Root-count and continuation checks; does not evaluate magnification.
#include "lcbinint/magnification/adaptive_polar_roots.hpp"
#include "lcbinint/magnification/adaptive_polar_polynomial.hpp"
#include <random>
#include <iostream>
#include <vector>
using namespace lcbinint::magnification::detail;
int main() {
    std::mt19937_64 rng(202610140501ULL);
    std::uniform_real_distribution<long double> unit(0,1);
    unsigned accepted=0, fallback=0, failures=0;
    long double maximum=0;
    auto check=[&](const std::array<long double,7>& c,long double upper,const PolarRealRoots& old) {
        PolarRealRoots reference, candidate;
        polar_real_polynomial_roots(c,5,0,upper,reference);
        if (!polar_continue_stationary_roots(c,upper,old,candidate)) { ++fallback;return; }
        ++accepted;
        if (reference.size()!=candidate.size()) { ++failures;return; }
        for (std::size_t i=0;i<candidate.size();++i) {
            long double d=std::abs(reference[i]-candidate[i])/std::max(1.0L,std::abs(reference[i]));
            maximum=std::max(maximum,d);
            if (d>1e-11L) ++failures;
        }
    };
    // Exact constructed roots, including an empty
    // continuation proposal. Multiple-root partitions must fall back.
    for (unsigned n=0;n<20000;++n) {
        std::array<long double,7> c{};c[0]=1;
        PolarRealRoots old;
        std::vector<long double> expected;
        for (int j=0;j<5;++j) expected.push_back(.1L+1.5L*j+.1L*unit(rng));
        for (int j=0;j<5;++j) {
            const long double root=expected[j];
            for (int k=j+1;k>0;--k) c[k]=c[k-1]-root*c[k];
            c[0]*=-root;
            old.push_back(root+(.02L*unit(rng)-.01L));
        }
        PolarRealRoots candidate;
        if (polar_continue_stationary_roots(c,10,old,candidate)) {
            if (candidate.size()!=expected.size()) ++failures;
            else for (std::size_t i=0;i<expected.size();++i)
                if (std::abs(candidate[i]-expected[i])>1e-11L) ++failures;
        }
        check(c,10,old);
        if (n%10==0) check(c,10,PolarRealRoots{});
    }
    for (unsigned n=0;n<20000;++n) {
        const long double s=.1L+3*unit(rng),q=std::pow(10.0L,-5*unit(rng));
        PolarLimbPolynomial p(s,1/(1+q),q/(1+q),-2+4*unit(rng),-2+4*unit(rng),std::pow(10.0L,-2-8*unit(rng)));
        const long double phi=6.2831853071795864769L*unit(rng),next=phi+(.02L*unit(rng)-.01L);
        auto c=p.coefficients(std::cos(phi),std::sin(phi));
        std::array<long double,7> d{};
        for (int j=1;j<=6;++j) d[j-1]=j*c[j];
        PolarRealRoots old;polar_real_polynomial_roots(d,5,0,12,old);
        c=p.coefficients(std::cos(next),std::sin(next));
        for (int j=1;j<=6;++j) d[j-1]=j*c[j];
        check(d,12,old);
    }
    std::cout << "{\"accepted\":"<<accepted<<",\"fallback\":"<<fallback
              <<",\"failures\":"<<failures<<",\"max_relative_root_difference\":"
              <<static_cast<double>(maximum)<<"}\n";
    return failures ? 1 : 0;
}
