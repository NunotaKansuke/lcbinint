#include "lcbinint/magnification/astrometry.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace {
template<int N, int L>
py::tuple batch(const double* x, py::ssize_t size, double limb, double tol, bool exact) {
    using namespace lcbinint::astrometry;
    constexpr int columns = L == 2 ? 5 : 8;
    py::array_t<double> data({size, py::ssize_t(N + 1), py::ssize_t(3)});
    py::array_t<double> error({size, py::ssize_t(N + 1), py::ssize_t(3)});
    py::array_t<int> status({size, py::ssize_t(4)});
    auto* values = data.mutable_data();
    auto* errors = error.mutable_data();
    auto* info = status.mutable_data();
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < size; ++i) {
            Work work;
            try {
                const auto packet = evaluate<N,L>(x + i * columns, limb, tol, work, exact);
                bool value_ok = true, gradient_ok = work.regular;
                for (size_t j = 0; j < packet.v.size(); ++j) {
                    const double v = packet.v[j], e = packet.error[j];
                    *values++ = v;
                    *errors++ = e;
                    if (!std::isfinite(v) || !(e <= tol * (1 + std::abs(v)))) {
                        if (j < 3) value_ok = false;
                        else gradient_ok = false;
                    }
                }
                *info++ = value_ok;
                *info++ = N && value_ok && gradient_ok;
                *info++ = static_cast<int>(work.method);
                *info++ = work.nodes;
            } catch (const std::runtime_error&) {
                // A singular or unresolved epoch must not erase valid neighbours.
                for (int j = 0; j < 3 * (N + 1); ++j) {
                    *values++ = std::numeric_limits<double>::quiet_NaN();
                    *errors++ = std::numeric_limits<double>::infinity();
                }
                *info++ = 0;
                *info++ = 0;
                *info++ = -1;
                *info++ = work.nodes;
            }
        }
    }
    return py::make_tuple(data, error, status);
}
}

void register_astrometry(py::module_& m) {
    m.def("_astrometry", [](py::array_t<double, py::array::c_style | py::array::forcecast> geometry,
                             double limb, double tol, bool gradient, bool exact) {
        if (geometry.ndim() != 2 || (geometry.shape(1) != 5 && geometry.shape(1) != 8))
            throw py::value_error("expected geometry of shape (n,5) or (n,8)");
        if (!(limb >= 0 && limb <= 1 && tol > 0 && std::isfinite(tol)))
            throw py::value_error("expected 0 <= limb <= 1 and positive finite tolerance");
        const auto* x = geometry.data();
        auto n = geometry.shape(0);
        if (geometry.shape(1) == 5)
            return gradient ? batch<5,2>(x,n,limb,tol,exact) : batch<0,2>(x,n,limb,tol,exact);
        return gradient ? batch<8,3>(x,n,limb,tol,exact) : batch<0,3>(x,n,limb,tol,exact);
    });
}
