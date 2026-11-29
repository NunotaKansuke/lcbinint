#include "experiments/boundary-support-overlay/src/lcbinint/magnification/outer_endpoint_model.hpp"
#include <cassert>

// Analytic regular caps, independent of the microlensing reference cohort.
int main() {
    using lcbinint::magnification::detail::outer_endpoint_cubic_model;
    for (double eta : {.1, .5, .9, 1.05, 1.25}) {
        for (double cubic : {-.0001, 0., .0001}) {
            std::array<double, 4> widths;
            for (int k = 0; k < 4; ++k) {
                const double t = eta + k;
                widths[k] = std::sqrt(2*t + .02*t*t + cubic*t*t*t);
            }
            const auto model = outer_endpoint_cubic_model(widths);
            assert(model.resolved);
            assert(std::abs(model.eta - eta) < 1e-11);
            assert(std::abs(model.leading_coefficient - std::sqrt(2.)) < 1e-11);
            assert(std::abs(model.next_coefficient - .02/(2*std::sqrt(2.))) < 1e-11);
            assert(std::abs(model.squared_cubic_coefficient-cubic) < 1e-11);
        }
    }
    assert(!outer_endpoint_cubic_model({0, 0, 0, 0}).resolved);
    assert(!outer_endpoint_cubic_model({1, 1, 1, 1}).resolved);
    assert(!outer_endpoint_cubic_model({1, 2, 3, std::numeric_limits<double>::infinity()}).resolved);
}
