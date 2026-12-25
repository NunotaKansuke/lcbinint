#include "lcbinint/magnification/astrometry.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#ifdef LCBININT_HAS_JAX_FFI
#include "xla/ffi/api/ffi.h"
#endif

namespace py = pybind11;

namespace {
template<int N, int L, int D = 3>
void fill_batch(const double* x, int64_t size, double limb, double tol, bool exact,
                double* values, double* errors, int* info, bool full_error) {
    using namespace lcbinint::astrometry;
    constexpr int columns = L == 2 ? 5 : 8;
    ImageSeeds seeds;
    for (int64_t i = 0; i < size; ++i) {
        Work work;
        work.seeds = &seeds;
        try {
            const auto packet = evaluate<N,L,D>(x + i * columns, limb, tol, work, exact);
            bool value_ok = true, gradient_ok = work.regular;
            for (size_t j = 0; j < packet.v.size(); ++j) {
                const double v = packet.v[j], e = packet.error[j];
                *values++ = v;
                if (full_error || j < D) *errors++ = e;
                if (!std::isfinite(v) || !(e <= tol * (1 + std::abs(v)))) {
                    if (j < D) value_ok = false;
                    else gradient_ok = false;
                }
            }
            *info++ = value_ok;
            *info++ = N && value_ok && gradient_ok;
            *info++ = static_cast<int>(work.method);
            *info++ = work.nodes;
        } catch (const std::runtime_error&) {
            // A singular or unresolved epoch must not erase valid neighbours.
            for (int j = 0; j < D * (N + 1); ++j) {
                *values++ = std::numeric_limits<double>::quiet_NaN();
                if (full_error || j < D) *errors++ = std::numeric_limits<double>::infinity();
            }
            *info++ = 0;
            *info++ = 0;
            *info++ = -1;
            *info++ = work.nodes;
        }
    }
}

#ifdef LCBININT_HAS_JAX_FFI
namespace ffi = xla::ffi;

// The custom JVP needs derivatives of the values, but only the explicit
// Jacobian API requests estimates of the errors of those derivatives.
ffi::Error astrometry_ffi(ffi::BufferR2<ffi::F64> x,
                          double limb, double tol, bool exact,
                          ffi::ResultBufferR3<ffi::F64> data,
                          ffi::ResultBufferR3<ffi::F64> error,
                          ffi::ResultBufferR2<ffi::S32> status) {
    const auto n = x.dimensions()[0], k = x.dimensions()[1];
    const auto shape = data->dimensions(), err = error->dimensions();
    const auto rows = shape[1], width = shape[2];
    if ((k != 5 && k != 8) || (width != 3 && !(width == 6 && k == 5)) ||
        (rows != 1 && rows != k + 1) || shape[0] != n || err[0] != n ||
        (err[1] != rows && err[1] != 1) || err[2] != width ||
        status->dimensions()[0] != n || status->dimensions()[1] != 4 ||
        !(limb >= 0 && limb <= 1 && tol > 0 && std::isfinite(tol)))
        return ffi::Error::InvalidArgument("invalid astrometry buffers or settings");
    auto fill = k == 8 ? (rows > 1 ? fill_batch<8,3> : fill_batch<0,3>)
              : width == 6 ? (rows > 1 ? fill_batch<5,2,6> : fill_batch<0,2,6>)
                           : (rows > 1 ? fill_batch<5,2> : fill_batch<0,2>);
    try {
        fill(x.typed_data(), n, limb, tol, exact, data->typed_data(),
             error->typed_data(), status->typed_data(), err[1] == rows);
    } catch (const std::exception& e) {
        return ffi::Error::InvalidArgument(e.what());
    }
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER(
    astrometry_handler, astrometry_ffi,
    ffi::Ffi::Bind()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Attr<double>("limb").Attr<double>("tol").Attr<bool>("exact")
        .Ret<ffi::BufferR3<ffi::F64>>()
        .Ret<ffi::BufferR3<ffi::F64>>()
        .Ret<ffi::BufferR2<ffi::S32>>());
#endif

template<int N, int L, int D = 3>
py::tuple batch(const double* x, py::ssize_t size, double limb, double tol, bool exact) {
    py::array_t<double> data({size, py::ssize_t(N + 1), py::ssize_t(D)});
    py::array_t<double> error({size, py::ssize_t(N + 1), py::ssize_t(D)});
    py::array_t<int> status({size, py::ssize_t(4)});
    auto* values = data.mutable_data();
    auto* errors = error.mutable_data();
    auto* info = status.mutable_data();
    {
        py::gil_scoped_release release;
        fill_batch<N,L,D>(x, size, limb, tol, exact, values, errors, info, true);
    }
    return py::make_tuple(data, error, status);
}
}

void register_astrometry(py::module_& m) {
#ifdef LCBININT_HAS_JAX_FFI
    m.def("_astrometry_ffi", [] {
        return py::capsule(reinterpret_cast<void*>(astrometry_handler));
    });
#endif
    m.def("_astrometry", [](py::array_t<double, py::array::c_style | py::array::forcecast> geometry,
                             double limb, double tol, bool gradient, bool exact, int order) {
        if (geometry.ndim() != 2 || (geometry.shape(1) != 5 && geometry.shape(1) != 8))
            throw py::value_error("expected geometry of shape (n,5) or (n,8)");
        if (!(limb >= 0 && limb <= 1 && tol > 0 && std::isfinite(tol)))
            throw py::value_error("expected 0 <= limb <= 1 and positive finite tolerance");
        const auto* x = geometry.data();
        auto n = geometry.shape(0);
        if (order == 2 && geometry.shape(1) == 5)
            return gradient ? batch<5,2,6>(x,n,limb,tol,exact) : batch<0,2,6>(x,n,limb,tol,exact);
        if (order != 1)
            throw py::value_error("moment_order must be 1, or 2 for binary lenses");
        if (geometry.shape(1) == 5)
            return gradient ? batch<5,2>(x,n,limb,tol,exact) : batch<0,2>(x,n,limb,tol,exact);
        return gradient ? batch<8,3>(x,n,limb,tol,exact) : batch<0,3>(x,n,limb,tol,exact);
    }, py::arg("geometry"), py::arg("limb"), py::arg("tol"), py::arg("gradient"),
       py::arg("exact"), py::arg("moment_order") = 1);
}
