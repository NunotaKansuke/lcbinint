#include "lcbinint/magnification/adaptive_polar_polynomial.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>

int main()
{
    std::mt19937_64 rng(20261014103);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    long double maximum = 0.0L;
    int failures = 0;
    for (int sample = 0; sample < 100000; ++sample) {
        const long double a = (unit(rng) - 0.5) * 7.0;
        const double q = std::pow(10.0, -4.0 * unit(rng));
        const long double m1 = 1.0 / (1.0 + q), m2 = q * static_cast<double>(m1);
        const long double x = (unit(rng) - 0.5) * 20.0, y = (unit(rng) - 0.5) * 20.0;
        const long double rho2 = std::pow(10.0, -12.0 * unit(rng));
        const double phi = unit(rng) * 2.0 * std::acos(-1.0);
        const long double ux = sample % 2 ? std::cos(phi) : (unit(rng) - 0.5) * 2.0;
        const long double uy = sample % 2 ? std::sin(phi) : (unit(rng) - 0.5) * 2.0;
        using Complex = std::complex<long double>;
        const Complex u{ux, uy}, v = std::conj(u), src{x,y};
        const std::array<Complex,3> d{0.0L, -a*v, v*v};
        const std::array<Complex,4> n{m2*a,-src*d[1]-(m1+m2)*v,u*d[1]-src*d[2],u*d[2]};
        std::array<long double,7> expected{};
        for(int i=0;i<4;++i)for(int j=0;j<4;++j)
            expected[i+j]+=(n[i]*std::conj(n[j])).real();
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)
            expected[i+j]-=rho2*(d[i]*std::conj(d[j])).real();
        const auto got = lcbinint::magnification::detail::PolarLimbPolynomial(a,m1,m2,x,y,rho2).coefficients(ux,uy);
        long double scale = 1.0L, difference = 0.0L;
        for(std::size_t i=0;i<expected.size();++i) {
            scale=std::max(scale,std::abs(expected[i]));
            difference=std::max(difference,std::abs(expected[i]-got[i]));
        }
        const long double relative = difference / scale;
        maximum=std::max(maximum,relative);
        failures+=relative>128.0L*std::numeric_limits<long double>::epsilon();
    }
    std::cout<<std::setprecision(20)<<"{\"samples\":100000,\"failures\":"<<failures
        <<",\"maximum_scaled_coefficient_difference\":"<<maximum<<"}\n";
    return failures!=0;
}
