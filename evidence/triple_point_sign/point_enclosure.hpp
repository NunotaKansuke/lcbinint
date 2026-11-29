#pragma once
#include "lcbinint/magnification/algebraic_boundary/triple/coefficient_ball.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/physical_jet.hpp"
#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif
namespace lcbinint::algebraic_boundary::triple::coefficient_ball_detail {
// These ADL overloads instantiate the same physical Ray expression with
// round-to-nearest error balls for exact represented endpoints only.
// They are not interval boxes and cannot establish monotonicity or counts.
inline bool positive_value(Ball<double> a) {
    return std::isfinite(a.value) && std::isfinite(a.error) && a.error>=0 && a.value>a.error;
}
inline Ball<double> reciprocal_value(Ball<double> a) {
    const double v=std::abs(a.value),eps=std::numeric_limits<double>::epsilon(),tiny=std::numeric_limits<double>::min();
    if(!std::isfinite(v) || !std::isfinite(a.error) || a.error<0 || !(v>a.error))return {0,INFINITY};
    const double lower=std::nextafter(v-a.error,-INFINITY),inverse=1/a.value;
    if(!(lower>0) || !std::isfinite(inverse))return {0,INFINITY};
    // |1/x-1/c| <= (1/|c|)*e/(|c|-e). Bound 1/|c| and
    // every positive rounding in the radius expression, including underflow.
    const double inv_upper=std::nextafter(std::abs(inverse),INFINITY);
    const double radius=(inv_upper*(a.error/lower)*(1+32*eps)+eps*std::abs(inverse)+8*tiny)*(1+32*eps);
    return {inverse,radius};
}
}
namespace lcbinint::algebraic_boundary::triple::point_enclosure_detail {
using B=coefficient_ball_detail::Ball<double>;
using Ray=physical_detail::Ray<B>;
inline int sign(const std::optional<B>& v) {
    if(!v || !std::isfinite(v->value) || !std::isfinite(v->error) || v->error<0)return 0;
    if(v->value>v->error)return 1;
    if(v->value<-v->error)return -1;
    return 0;
}
}
#if defined(__GNUC__)
#pragma GCC pop_options
#endif
