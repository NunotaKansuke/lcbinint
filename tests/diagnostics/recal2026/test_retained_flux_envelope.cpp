#include "lcbinint/magnification/retained_flux_envelope.hpp"
#include <cassert>
#include <random>
using lcbinint::magnification::detail::shift_retained_flux_envelope;
int main() {
    std::mt19937_64 rng(64031);
    std::uniform_real_distribution<double> d(-1.,1.);
    for(int i=0;i<10000;++i) {
        const double s=d(rng),r=std::abs(d(rng)),delta=d(rng),u=std::abs(d(rng))*1e-12;
        const auto result=shift_retained_flux_envelope(s,r,delta,u);
        assert(result.valid);
        const long double lo=(long double)s-r-delta-u,hi=(long double)s+r-delta+u;
        assert((long double)result.signed_error-result.remainder<=lo);
        assert((long double)result.signed_error+result.remainder>=hi);
        assert((long double)result.indicator()>=std::max(std::abs(lo),std::abs(hi)));
    }
    assert(!shift_retained_flux_envelope(0,-1,0).valid);
    assert(!shift_retained_flux_envelope(0,0,std::numeric_limits<double>::infinity()).valid);
    assert(!shift_retained_flux_envelope(0,0,0,-1).valid);
    const auto cancelled=shift_retained_flux_envelope(1e-3,1e-6,1e-3);
    assert(cancelled.valid && cancelled.indicator()<1.00000001e-6);
}
