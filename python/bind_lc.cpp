#include <string_view>
#include "bind_lc.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "lcbinint/lcbinint.h"
#include "lcbinint/lc/model.hpp"
#include "lcbinint/lc/light_curve.hpp"
#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include "lcbinint/magnification/algebraic_boundary_autodiff.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "lcbinint/magnification/binary_quadrupole.hpp"
#include "lcbinint/obs/coordinates.hpp"
#include "lcbinint/model/lens_parameters.hpp"
#include "lcbinint/model/orbital_motion.hpp"
#include "lcbinint/model/trajectory.hpp"
#include "lcbinint/model/triple_lens_geometry.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <array>
#include <limits>
#include <memory>
#include <stdexcept>
#include <optional>
#include <vector>

namespace py = pybind11;

struct PyLimbDarkening {
    double c = 0.0;
    double d = 0.0;
};

struct PyLightCurveInfo {
    std::vector<double> times;
    std::vector<double> magnifications;
    std::vector<double> point_source_magnifications;
    std::vector<double> finite_source_magnifications;
    std::vector<double> source_x;
    std::vector<double> source_y;
    std::vector<int> image_counts;
    std::vector<int> finite_source_methods;
    std::vector<std::string> finite_source_method_names;
    std::vector<double> finite_source_error_estimates;
    std::vector<int> finite_source_refinement_levels;
    std::vector<bool> finite_source_converged;
    std::vector<std::string> statuses;
    std::vector<int> root_candidate_counts;
    std::vector<int> root_duplicate_counts;
    std::vector<int> root_polish_failure_counts;
    std::vector<int> root_used_warm_start;
    std::vector<int> root_used_cold_retry;
    std::vector<int> root_used_high_precision;
    std::vector<int> root_needs_high_precision;
    std::vector<double> root_max_residuals;
    std::vector<double> point_source_quadrupole_indicators;
    std::vector<double> point_source_cusp_indicators;
    std::vector<double> point_source_ghost_indicators;
    std::vector<double> point_source_planetary_distances2;
    std::vector<double> point_source_safety_tolerances;
    std::vector<int> point_source_ghost_counts;
    std::vector<int> point_source_safety_flags;
    std::vector<double> separations;
    std::vector<double> mass_ratios;
    std::vector<double> caustic_distances;
    bool all_converged = true;
    std::vector<int> unconverged_indices;
};

struct PySourceTrajectory {
    std::vector<double> times;
    std::vector<double> x;
    std::vector<double> y;
};

struct PyBinarySourceComponent {
    std::vector<double> magnification;
    PySourceTrajectory trajectory;
};

struct PyBinarySourceComponents {
    PyBinarySourceComponent source1;
    PyBinarySourceComponent source2;
    std::vector<double> total;
    double flux_ratio = 1.0;
};

struct PyFiniteSourceGeometry {
    std::vector<double> separation;
    std::vector<double> mass_ratio;
    std::vector<double> source_x;
    std::vector<double> source_y;
    std::vector<double> source_radius;
    std::vector<double> limb_darkening_c;
    std::vector<double> limb_darkening_d;
    std::vector<double> absolute_tolerance;
    std::vector<double> relative_tolerance;
};

struct PyGeometryBranches {
    std::vector<std::vector<double>> x;
    std::vector<std::vector<double>> y;
};

struct PyImagePoint {
    double x = 0.0;
    double y = 0.0;
    double jacobian_determinant = 0.0;
    double magnification = 0.0;
    int parity = 0;
};

namespace {

// Map param_type string → vbm_compatible + center_of_mass (same logic as old API).
void apply_param_type(lcbi_options& o, const std::string& pt)
{
    if (pt == "auto" || pt == "vbm" || pt == "vbbl" || pt == "standard") {
        o.vbm_compatible = 1; o.center_of_mass = 0;
    } else if (pt == "lcbinint" || pt == "original" || pt == "legacy") {
        o.vbm_compatible = 0; o.center_of_mass = 0;
    } else if (pt == "center_of_mass") {
        o.vbm_compatible = 0; o.center_of_mass = 1;
    } else if (pt == "vbm_center_of_mass") {
        o.vbm_compatible = 1; o.center_of_mass = 1;
    } else {
        throw std::invalid_argument(
            "param_type must be 'vbm', 'lcbinint', 'center_of_mass', or 'vbm_center_of_mass'");
    }
}

void apply_inverse_ray_grid(lcbi_options& o, const std::string& grid)
{
    if (grid == "cartesian") {
        o.mode = 1;
    } else if (grid == "polar") {
        o.mode = 2;
    } else if (grid == "auto") {
        o.mode = 4;
    } else {
        throw std::invalid_argument("inverse_ray_grid must be 'cartesian', 'polar', or 'auto'");
    }
}

void apply_nbin(lcbi_options& o, const py::object& value)
{
    if (py::isinstance<py::str>(value)) {
        const auto mode = value.cast<std::string>();
        if (mode != "auto") {
            throw std::invalid_argument("nbin must be a positive integer or 'auto'");
        }
        o.automatic_source_bins = 1;
        return;
    }
    const int bins = value.cast<int>();
    if (bins <= 0) {
        throw std::invalid_argument("nbin must be a positive integer or 'auto'");
    }
    o.source_bins = bins;
    o.automatic_source_bins = 0;
}

std::string inverse_ray_grid_from_mode(int mode)
{
    if (mode == 1) return "cartesian";
    if (mode == 2) return "polar";
    if (mode == 4) return "auto";
    return "mode_" + std::to_string(mode);
}

// Build lcbi_params from a Python dict (or py::kwargs).
// Supports both canonical names (umin, theta, sep) and friendly aliases (u0, alpha, s).
lcbi_params params_from_dict(const py::dict& d)
{
    auto p = lcbi_default_params();
    for (auto item : d) {
        // Borrow UTF-8 storage from ordinary Python keys. Keep pybind's
        // string conversion for the bytes keys accepted by older callers.
        std::string converted;
        std::string_view key;
        if (PyUnicode_Check(item.first.ptr())) {
            Py_ssize_t size;
            const char* data = PyUnicode_AsUTF8AndSize(item.first.ptr(), &size);
            if (!data) throw py::error_already_set();
            key = {data, static_cast<std::size_t>(size)};
        } else {
            converted = item.first.cast<std::string>();
            key = converted;
        }
        if (key == "orbital_motion_mode") {
            p.orbital_motion_mode = item.second.cast<lcbi_orbital_motion_mode>();
            continue;
        }
        const double val = PyFloat_CheckExact(item.second.ptr())
            ? PyFloat_AS_DOUBLE(item.second.ptr()) : item.second.cast<double>();
        if      (key == "t0"   || key == "t_0")  p.t0    = val;
        else if (key == "tE"   || key == "t_E")  p.tE    = val;
        else if (key == "u0"   || key == "umin")  p.umin  = val;
        else if (key == "alpha"|| key == "theta") p.theta = val;
        else if (key == "s"    || key == "sep")   p.sep   = val;
        else if (key == "q")                       p.q     = val;
        else if (key == "rho" || key == "rho1")  p.rho   = val;
        else if (key == "piEN")                    p.piEN  = val;
        else if (key == "piEE")                    p.piEE  = val;
        else if (key == "q2")                      p.q2    = val;
        else if (key == "sep2")                    p.sep2  = val;
        else if (key == "ang")                     p.ang   = val;
        else if (key == "ra")                      p.ra    = val;
        else if (key == "dec")                     p.dec   = val;
        else if (key == "tfix")                    p.tfix  = val;
        else if (key == "obs_lat")                 p.obs_lat = val;
        else if (key == "obs_lon")                 p.obs_lon = val;
        else if (key == "limb_darkening_c")        p.limb_darkening_c = val;
        else if (key == "limb_darkening_d")        p.limb_darkening_d = val;
        else if (key == "g1")                      p.g1    = val;
        else if (key == "g2")                      p.g2    = val;
        else if (key == "g3")                      p.g3    = val;
        else if (key == "lom_szs")                 p.lom_szs = val;
        else if (key == "lom_ar")                  p.lom_ar  = val;
        else if (key == "v_sep")                   p.v_sep = val;
        // xallarap amplitude/position (all modes)
        else if (key == "xi_1")                    p.xi_1  = val;
        else if (key == "xi_2")                    p.xi_2  = val;
        // orbital_elements / circular_elements: period-based orbit params
        else if (key == "period_xa")               p.period_xa = val;
        else if (key == "ecc_xa")                  p.ecc_xa    = val;
        else if (key == "peri_xa")                 p.peri_xa   = val;
        else if (key == "inc_xa")                  p.inc_xa    = val;
        // circular_velocity / kepler_velocity: w1/w2/w3 (mapped to omega/inc/phi fields)
        else if (key == "w1" || key == "omega_xa") p.omega_xa = val;
        else if (key == "w2" || key == "inc_xa")   p.inc_xa   = val;
        else if (key == "w3" || key == "phi_xa")   p.phi_xa   = val;
        // kepler_velocity: xa_szs/xa_ar (mapped to piEN_xa/piEE_xa fields)
        else if (key == "xa_szs")                  p.piEN_xa = val;
        else if (key == "xa_ar")                   p.piEE_xa = val;
        // Binary-source parameters are handled by binary_source_parameter_row.
        else if (key == "t0_2" || key == "u0_2" || key == "rho2" ||
                 key == "flux_ratio" || key == "source_mass_ratio") { /* skip */ }
        else {
            throw py::key_error("lcbinint: unknown parameter '" + std::string(key) + "'");
        }
    }
    return p;
}

// Return a numpy array from a vector, transferring ownership via capsule.
template <typename T>
py::array_t<T> vec_to_numpy(std::vector<T> mags)
{
    auto* heap = new std::vector<T>(std::move(mags));
    py::capsule cap(heap, [](void* p) {
        delete static_cast<std::vector<T>*>(p);
    });
    return py::array_t<T>(
        {static_cast<py::ssize_t>(heap->size())},
        {sizeof(T)},
        heap->data(),
        cap);
}

py::array_t<double> matrix_to_numpy(
    std::vector<double> values, py::ssize_t rows, py::ssize_t columns)
{
    auto* heap = new std::vector<double>(std::move(values));
    py::capsule cap(heap, [](void* p) {
        delete static_cast<std::vector<double>*>(p);
    });
    return py::array_t<double>(
        {rows, columns},
        {static_cast<py::ssize_t>(sizeof(double) * columns),
         static_cast<py::ssize_t>(sizeof(double))},
        heap->data(), cap);
}

// Core dispatch: build times vector, release GIL, compute, return numpy array.
using TimesArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Solve the relative Kepler equation in eccentric-anomaly increment D.
// b = e cos(E0), c = e sin(E0). Implicit differentiation costs one
// division per parameter regardless of the number of Newton iterations.
template<class Jet>
bool anomaly_increment(const Jet& mean, const Jet& b, const Jet& c, Jet& delta)
{
    const double anomaly = lcbinint::model::kepler_increment(mean.value, b.value, c.value);
    if (!std::isfinite(anomaly)) return false;
    const double sn = std::sin(anomaly), cs = std::cos(anomaly);
    const double half = std::sin(.5 * anomaly), one_minus_cos = 2.*half*half;
    const double slope = (b.value > .9 ? (1.-b.value) + b.value*one_minus_cos
                                       : 1.-b.value*cs) + c.value*sn;
    if (!(slope > 0.)) return false;
    delta = Jet(anomaly);
    for (size_t j = 0; j < delta.derivative.size(); ++j)
        delta.derivative[j] = (mean.derivative[j] + sn*b.derivative[j]
                              - one_minus_cos*c.derivative[j])/slope;
    return true;
}

// Both lens and source velocity modes use the same projected reference state.
template<class Jet>
struct ProjectedOrbit {
    bool kepler = false, inclined = false;
    Jet frequency, ar, b, c, g1, g2;

    bool prepare(const Jet* velocity, bool elliptical) {
        kepler = elliptical;
        g1 = velocity[0];
        g2 = velocity[1];
        const Jet& g3 = velocity[2];
        const Jet transverse = g1*g1 + g3*g3;
        inclined = transverse.value > 1.e-16;
        if (kepler) {
            const Jet& sz = velocity[3];
            const Jet& axis = velocity[4];
            if (!lcbinint::model::kepler_orbit_is_valid(
                    g1.value, g2.value, g3.value, sz.value, axis.value)) return false;
            ar = axis + 1.e-8;
            const Jet r2 = 1. + sz*sz;
            frequency = scalar_sqrt((transverse + g2*g2) / ((2.*ar-1.)*r2))/ar;
            b = 1. - 1./ar;
            c = (g1 + sz*g3)/(frequency*ar*ar*r2);
        } else {
            if (inclined && g3.value <= 1.e-8) return false;
            frequency = inclined ? g3 * scalar_sqrt(1. + g2*g2/transverse) : g2;
        }
        return true;
    }

    bool project(const Jet& dt, Jet& x, Jet& y) const {
        const Jet phase = frequency*dt;
        if (kepler) {
            Jet delta;
            if (!anomaly_increment(phase, b, c, delta)) return false;
            const Jet half_sine = scalar_sin(.5 * delta);
            const Jet versine = 2.*half_sine*half_sine;
            const Jet g = ((1.-b)*scalar_sin(delta) + c*versine)/frequency;
            x = 1. - ar*versine + g*g1;
            y = g*g2;
        } else {
            x = scalar_cos(phase);
            y = scalar_sin(phase);
            if (inclined) {
                const Jet displacement = y / frequency;
                x = x + g1 * displacement;
                y = g2 * displacement;
            }
        }
        return true;
    }
};

template<class Jet>
struct SourceElements {
    Jet e0, b, c, minor, inclination, dx0, dy0;
    static constexpr double step = 1.e-7;

    bool offset(const Jet& cycles, Jet& x, Jet& y) const {
        Jet delta;
        if (!anomaly_increment((2.*std::acos(-1.))*cycles, b, c, delta)) return false;
        const Jet half = .5*delta, chord = 2.*scalar_sin(half);
        x = -chord*scalar_sin(e0+half);
        y = minor*chord*scalar_cos(e0+half);
        return true;
    }

    bool prepare(const Jet& inc, const Jet& ecc, const Jet& peri) {
        if (std::abs(ecc.value)>=1. || !anomaly_increment(peri,ecc,Jet(0.),e0)) return false;
        b = ecc*scalar_cos(e0);
        c = ecc*scalar_sin(e0);
        minor = scalar_sqrt((1.-ecc)*(1.+ecc));
        inclination = scalar_sin(inc);
        // Match the forward secant in the primal trajectory.
        return offset(Jet(step),dx0,dy0);
    }
};

template<std::size_t N>
py::object project_gradient_rows(const lcbinint::lc::LightCurve& curve,
                                 const TimesArray& epochs, const TimesArray& input,
                                 const TimesArray& local, const std::optional<py::dict>& budget,
                                 const std::optional<TimesArray>& parallax_basis)
{
    using Jet = lcbinint::magnification::autodiff::ForwardJet<N>;
    const bool kepler = curve.orbital_motion() == LCBI_ORBIT_KEPLER;
    const bool moving = curve.orbital_motion() != LCBI_ORBIT_STATIC;
    constexpr bool source_motion = N == 21;
    const int columns = source_motion ? 21 : (kepler || parallax_basis ? 12 : 10);
    if (parallax_basis && ((!source_motion && kepler) || parallax_basis->ndim() != 2 ||
        parallax_basis->shape(0) != epochs.size() || parallax_basis->shape(1) != 4))
        throw std::invalid_argument("unexpected orbital parallax basis shape");
    if (input.ndim() != 1 || input.size() != columns || epochs.ndim() != 1 ||
        local.ndim() != 2 || local.shape(0) != epochs.size() || local.shape(1) != 5)
        throw std::invalid_argument("unexpected orbital trajectory gradient shape");
    std::array<Jet, N> p{};
    for (int j = 0; j < columns; ++j)
        p[j] = Jet::variable(input.data()[j], j);
    const Jet &t0=p[0], &impact=p[1], &timescale=p[2], &angle=p[3],
              &radius=p[4], &q=p[5], &sep=p[6];
    ProjectedOrbit<Jet> lens, source;
    SourceElements<Jet> elements;
    if (moving && !lens.prepare(p.data()+7,kepler)) return py::none();
    const auto mode = curve.model().xallarap;
    const bool by_elements = mode == LCBI_XALLARAP_ORBITAL_ELEMENTS ||
                             mode == LCBI_XALLARAP_CIRCULAR_ELEMENTS;
    if constexpr (source_motion) {
        if (by_elements) {
            const Jet ecc = mode == LCBI_XALLARAP_CIRCULAR_ELEMENTS ? Jet(0.) : p[18];
            if (!(p[16].value>0.) || !elements.prepare(p[17],ecc,p[19])) return py::none();
        } else if ((p[14].value==0. && p[15].value==0.) ||
                   !source.prepare(p.data()+16,mode==LCBI_XALLARAP_KEPLER_VEL)) {
            return py::none();
        }
    }
    const auto reference = curve.t_ref().value_or(0.);
    const Jet epoch0 = reference == 0. ? t0 : Jet(reference);
    const bool vbm = curve.options().vbm_compatible;
    const bool wide_offset = !vbm && !curve.options().center_of_mass;
    const Jet mass_ratio = vbm ? 1./q : q;
    const Jet ca = scalar_cos(angle), sa = scalar_sin(angle);
    py::array_t<double> result(std::array<py::ssize_t,2>{epochs.size(), columns});
    // The input epochs may be unsorted. Budget rows use original epoch
    // indices, while errors keep the order of the integration pass.
    std::vector<py::ssize_t> budget_slot;
    std::optional<TimesArray> errors;
    std::optional<py::array_t<double>> propagated;
    if (budget) {
        using RowArray = py::array_t<std::size_t, py::array::c_style | py::array::forcecast>;
        const auto rows = (*budget)["rows"].cast<RowArray>();
        errors = (*budget)["errors"].cast<TimesArray>();
        if (rows.ndim() != 1 || errors->ndim() != 2 ||
            errors->shape(0) != rows.size() || errors->shape(1) != 5)
            throw std::invalid_argument("unexpected orbital error budget shape");
        budget_slot.assign(epochs.size(), -1);
        for (py::ssize_t slot = 0; slot < rows.size(); ++slot) {
            const auto epoch = rows.data()[slot];
            if (epoch >= budget_slot.size() || budget_slot[epoch] >= 0)
                throw std::invalid_argument("invalid orbital error budget row");
            budget_slot[epoch] = slot;
        }
        propagated.emplace(std::array<py::ssize_t,2>{rows.size(), columns});
    }
    for (py::ssize_t i = 0; i < epochs.size(); ++i) {
        const Jet dt = epochs.data()[i] - epoch0;
        Jet x(1.), y;
        if (moving && !lens.project(dt,x,y)) return py::none();
        const Jet norm = kepler || lens.inclined ? scalar_sqrt(x*x + y*y) : Jet(1.);
        if (!(norm.value > 1.e-8)) return py::none();
        const Jet cosine = (ca*x - sa*y)/norm;
        const Jet sine = (sa*x + ca*y)/norm;
        Jet tau = (epochs.data()[i] - t0)/timescale;
        Jet beta = impact;
        if (parallax_basis) {
            // North/east displacements and their reference-epoch derivatives.
            const double* basis = parallax_basis->data(i,0);
            Jet north(basis[0]), east(basis[1]);
            north.derivative[0] = basis[2];
            east.derivative[0] = basis[3];
            const Jet& pi_en = p[source_motion ? 12 : 10];
            const Jet& pi_ee = p[source_motion ? 13 : 11];
            tau = tau + pi_en*north + pi_ee*east;
            beta = beta + pi_en*east - pi_ee*north;
        }
        if constexpr (source_motion) {
            const Jet &xi1=p[14], &xi2=p[15];
            Jet dx,dy;
            if (by_elements) {
                const Jet cycles=dt/p[16], scale=cycles/elements.step;
                if (!elements.offset(cycles,dx,dy)) return py::none();
                dx = elements.inclination*(dx-scale*elements.dx0);
                dy = dy-scale*elements.dy0;
                tau = tau + xi1*dx + xi2*dy;
                beta = beta + xi2*dx - xi1*dy;
            } else {
                if (!source.project(dt,dx,dy) || !(dx.value*dx.value+dy.value*dy.value>1.e-16))
                    return py::none();
                tau = tau + xi1*dx - xi2*dy;
                beta = beta + xi2*dx + xi1*dy;
            }
        }
        const Jet separation = sep * norm;
        Jet sx = tau*cosine + (vbm ? -beta : beta)*sine;
        const Jet sy = beta*cosine + (vbm ? tau : -tau)*sine;
        // At the origin switch use the same one-sided branch as the element model.
        if (wide_offset && std::abs(separation.value - 1.) < 8.*std::numeric_limits<double>::epsilon())
            return py::none();
        if (wide_offset && separation.value > 1.)
            sx = sx - q/(1.+q)*(separation - 1./separation);
        const double* g = local.data(i,0);
        for (int j = 0; j < columns; ++j)
            result.mutable_data(i,0)[j] = g[0]*sx.derivative[j] + g[1]*sy.derivative[j]
                + g[2]*radius.derivative[j] + g[3]*mass_ratio.derivative[j] + g[4]*separation.derivative[j];
        if (budget && budget_slot[i] >= 0) {
            const auto slot = budget_slot[i];
            std::array<double,5> e{};
            constexpr double eps = 16 * std::numeric_limits<double>::epsilon();
            for (size_t k = 0; k < e.size(); ++k)
                e[k] = errors->data(slot,0)[k] + eps * std::abs(g[k]);
            for (int j = 0; j < columns; ++j)
                propagated->mutable_data(slot,0)[j] =
                    e[0]*std::abs(sx.derivative[j]) + e[1]*std::abs(sy.derivative[j]) +
                    e[2]*std::abs(radius.derivative[j]) + e[3]*std::abs(mass_ratio.derivative[j]) +
                    e[4]*std::abs(separation.derivative[j]);
        }
    }
    if (propagated) return py::make_tuple(result, *propagated);
    return result;
}

py::object orbital_gradient_rows(const lcbinint::lc::LightCurve& curve,
                                 const TimesArray& epochs, const TimesArray& input,
                                 const TimesArray& local, const std::optional<py::dict>& budget,
                                 const std::optional<TimesArray>& parallax_basis)
{
    if (curve.model().xallarap != LCBI_XALLARAP_NONE)
        return project_gradient_rows<21>(curve,epochs,input,local,budget,parallax_basis);
    return project_gradient_rows<12>(curve,epochs,input,local,budget,parallax_basis);
}

std::vector<double> times_from_array(const TimesArray& times)
{
    if (times.ndim() == 0) {
        return {*times.data()};
    }
    if (times.ndim() != 1) {
        throw std::invalid_argument("times must be one-dimensional");
    }
    return {times.data(), times.data() + times.size()};
}

py::array_t<double> compute(
    const lcbinint::lc::LightCurve& lc,
    const TimesArray&               times,
    const lcbi_params&              params)
{
    const std::vector<double> tv = times_from_array(times);
    std::vector<double> mags;
    {
        py::gil_scoped_release release;
        mags = lc.magnification(tv, params);
    }
    return vec_to_numpy(std::move(mags));
}

std::vector<lcbinint::model::MagnificationExecutionPlan> execution_plan_from(
    const std::vector<int>& methods,
    const std::vector<int>& resolutions)
{
    if (methods.size() != resolutions.size()) {
        throw std::invalid_argument(
            "warm-up methods and resolutions must have equal length");
    }
    using Method = lcbinint::magnification::FiniteSourceMethod;
    std::vector<lcbinint::model::MagnificationExecutionPlan> plan;
    plan.reserve(methods.size());
    for (std::size_t i = 0; i < methods.size(); ++i) {
        if (methods[i] < 0 ||
            methods[i] > static_cast<int>(Method::algebraic_boundary_auto) ||
            (methods[i] > static_cast<int>(Method::source_plane_quadrature) &&
             methods[i] != static_cast<int>(Method::algebraic_boundary_auto))) {
            throw std::invalid_argument("invalid warm-up finite-source method");
        }
        plan.push_back({
            static_cast<Method>(methods[i]),
            resolutions[i],
        });
    }
    return plan;
}

std::vector<std::size_t> orbital_epoch_order(
    const lcbinint::lc::LightCurve& lc, const std::vector<double>& times)
{
    if (lc.orbital_motion() == LCBI_ORBIT_STATIC ||
        std::is_sorted(times.begin(), times.end())) return {};
    std::vector<std::size_t> order(times.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](auto lhs, auto rhs) {
        return times[lhs] < times[rhs];
    });
    return order;
}

template <typename T>
void restore_epoch_order(std::vector<T>& values,
    const std::vector<std::size_t>& order, std::size_t stride = 1)
{
    if (order.empty() || values.empty()) return;
    std::vector<T> restored(values.size());
    for (std::size_t i = 0; i < order.size(); ++i)
        for (std::size_t j = 0; j < stride; ++j)
            restored[order[i]*stride+j] = std::move(values[i*stride+j]);
    values = std::move(restored);
}

lcbinint::model::MagnificationExecutionPlan algebraic_boundary_execution_plan(
    double mu_atol, double mu_rtol)
{
    if (!(std::isfinite(mu_atol) && mu_atol >= 0.0 &&
          std::isfinite(mu_rtol) && mu_rtol >= 0.0)) {
        throw std::invalid_argument(
            "algebraic-boundary tolerances must be finite and nonnegative");
    }
    lcbinint::model::MagnificationExecutionPlan entry{};
    entry.method = lcbinint::magnification::FiniteSourceMethod::algebraic_boundary_auto;
    entry.algebraic_boundary_atol = mu_atol;
    entry.algebraic_boundary_rtol = mu_rtol;
    return entry;
}

// Owned NumPy arrays for the ordinary LightCurveInfo result. Fill in caller
// order while the GIL is released, including the status and finiteness checks.
struct AlgebraicCurveArrays {
    py::array_t<double> mu;
    py::array_t<int8_t> status;
    py::array_t<bool> value_ok, support, seeds, discovery, integrated;
    std::optional<py::array_t<double>> gradients;
    std::optional<py::array_t<bool>> valid;
    const int columns;
    const py::tuple& keys;

    AlgebraicCurveArrays(py::ssize_t rows, int ncols, const py::tuple& result_keys)
        : mu(rows), status(rows), value_ok(rows), support(rows), seeds(rows),
          discovery(rows), integrated(rows), columns(ncols), keys(result_keys) {
        if (columns) {
            gradients.emplace(std::array<py::ssize_t,2>{rows, ncols});
            valid.emplace(rows);
        }
    }

    void value(std::size_t i, double estimate, bool value_converged,
               bool fully_converged, bool certified, bool proven,
               bool discovered, bool used_integrator) {
        if (!std::isfinite(estimate))
            throw std::runtime_error("algebraic_boundary: no finite mu candidate");
        mu.mutable_data()[i] = estimate;
        value_ok.mutable_data()[i] = value_converged;
        support.mutable_data()[i] = certified;
        seeds.mutable_data()[i] = proven;
        discovery.mutable_data()[i] = discovered;
        integrated.mutable_data()[i] = used_integrator;
        // LightCurveInfo status precedence, also used by the diagnostic path.
        status.mutable_data()[i] = !value_converged ? 1 :
            used_integrator && !proven ? 2 : used_integrator && !certified ? 3 :
            fully_converged ? 0 : 1;
    }

    template<std::size_t N>
    void gradient(std::size_t i, const std::array<double,N>& row, bool reliable) {
        for (double d : row)
            if (!std::isfinite(d))
                throw std::runtime_error("algebraic_boundary: no finite gradients candidate");
        std::copy(row.begin(), row.end(), gradients->mutable_data() + i * N);
        valid->mutable_data()[i] = reliable;
    }

    py::dict result() const {
        py::dict out;
        std::size_t index = 0;
        auto put = [&](py::handle value) {
            if (PyDict_SetItem(out.ptr(), PyTuple_GET_ITEM(keys.ptr(), index++), value.ptr()) < 0)
                throw py::error_already_set();
        };
        put(mu);
        put(status);
        put(value_ok);
        put(support);
        put(seeds);
        put(discovery);
        put(integrated);
        if (columns) {
            put(*gradients);
            put(*valid);
        }
        return out;
    }
};

using lcbinint::BinaryIntegrationChart;

BinaryIntegrationChart binary_chart_from(
    const lcbinint::lc::LightCurve& lc, const lcbi_params& params,
    const std::optional<std::string>& chart)
{
    if (lc.model().lens != lcbinint::lc::LensKind::binary || params.q2 > 0 ||
        lc.model().source != lcbinint::lc::SourceKind::single ||
        (lc.model().xallarap != LCBI_XALLARAP_NONE && !lc.options().vbm_compatible) ||
        !(lc.options().vbm_compatible || lc.options().center_of_mass)) {
        if (!chart) return BinaryIntegrationChart::automatic;
        throw std::invalid_argument(
            "binary_integration_chart requires a single-source binary lens in COM/VBM coordinates");
    }
    if (!chart || *chart == "angular") return BinaryIntegrationChart::angular;
    if (*chart == "radial") return BinaryIntegrationChart::radial;

    throw std::invalid_argument("binary_integration_chart must be None, 'angular', or 'radial'");
}

std::vector<std::string> algebraic_backend_names(
    const std::vector<std::string>& methods, const std::vector<std::string>& stops)
{
    auto names=methods;
    for(size_t i=0;i<methods.size();++i) {
        if(methods[i]=="algebraic_boundary")
            names[i]=stops[i].find("angular_ray")!=std::string::npos ?
                "fixed_angle_ray" : "seeded_radial_frontier_nested_fejer";
    }
    return names;
}

py::dict compute_algebraic_boundary_diagnostic(
    const lcbinint::lc::LightCurve& lc, const TimesArray& times,
    const lcbi_params& params, double mu_atol, double mu_rtol,
    bool with_diagnostics = true, AlgebraicCurveArrays* compact = nullptr,
    BinaryIntegrationChart chart = BinaryIntegrationChart::automatic);

py::array_t<double> compute_algebraic_boundary_magnification(
    const lcbinint::lc::LightCurve& lc, const TimesArray& times,
    const lcbi_params& params, double mu_atol, double mu_rtol, BinaryIntegrationChart chart)
{
    return compute_algebraic_boundary_diagnostic(lc, times, params, mu_atol, mu_rtol, true, nullptr, chart)
        ["mu"].cast<py::array_t<double>>();
}

py::dict compute_algebraic_boundary_diagnostic(
    const lcbinint::lc::LightCurve& lc, const TimesArray& times,
    const lcbi_params& params, double mu_atol, double mu_rtol,
    bool with_diagnostics, AlgebraicCurveArrays* compact, BinaryIntegrationChart chart)
{
    const auto tv = times_from_array(times);
    const auto order = orbital_epoch_order(lc, tv);
    auto entry = algebraic_boundary_execution_plan(mu_atol, mu_rtol);
    entry.allow_far_field_value = true;
    using Method = lcbinint::magnification::FiniteSourceMethod;
    if (!with_diagnostics) {
        const auto resolved = lc.apply_coords(params);
        const auto cpp_params = lcbinint::model::from_c_params(resolved);
        if (!cpp_params.is_valid()) throw std::runtime_error("invalid argument");
        const auto options = lc.runtime_options();
        auto model_options = lcbinint::model::from_c_options(&options);
        model_options.binary_integration_chart = chart;
        lcbinint::model::LensModel model(cpp_params, model_options, lc.site());
        const auto count = tv.size();
        auto evaluate = [&](auto&& record) {
            py::gil_scoped_release release;
            for (std::size_t position = 0; position < count; ++position) {
                const auto i = order.empty() ? position : order[position];
                entry.clear_binary_epoch_caches_before = position == 0;
                const auto result = model.magnification(tv[i], entry);
                const bool integral = result.finite_source_method ==
                    static_cast<int>(Method::algebraic_boundary);
                const bool converged = result.status == lcbinint::EvaluationStatus::ok &&
                    result.finite_source_converged;
                const double estimate = std::isfinite(result.magnification)
                    ? result.magnification : result.finite_source_magnification;
                record(i, result, estimate, integral, converged);
            }
        };
        if (compact) {
            evaluate([&](auto i, const auto& result, double estimate, bool integral, bool converged) {
                compact->value(i, estimate, integral ? result.finite_source_value_converged : converged,
                    converged, result.integral_support_certified, result.seed_support_proven,
                    result.frontier_discovery_completed, integral);
            });
            return compact->result();
        }
        py::array_t<double> mu(count), point_mu(count);
        py::array_t<bool> values_ok(count), fully_ok(count), support(count);
        py::array_t<bool> seeds(count), discovery(count);
        py::array_t<int> methods(count);
        auto* mu_data = mu.mutable_data();
        auto* point_data = point_mu.mutable_data();
        auto* values_data = values_ok.mutable_data();
        auto* fully_data = fully_ok.mutable_data();
        auto* support_data = support.mutable_data();
        auto* seeds_data = seeds.mutable_data();
        auto* discovery_data = discovery.mutable_data();
        auto* methods_data = methods.mutable_data();
        evaluate([&](auto i, const auto& result, double estimate, bool integral, bool converged) {
            mu_data[i] = estimate;
            point_data[i] = result.point_source_magnification;
            values_data[i] = integral
                ? result.finite_source_value_converged : converged;
            fully_data[i] = converged;
            support_data[i] = result.integral_support_certified;
            seeds_data[i] = result.seed_support_proven;
            discovery_data[i] = result.frontier_discovery_completed;
            methods_data[i] = result.finite_source_method;
        });
        py::dict output;
        output["mu"] = std::move(mu);
        output["point_source_magnification"] = std::move(point_mu);
        output["value_converged"] = std::move(values_ok);
        output["fully_converged"] = std::move(fully_ok);
        output["support_certified"] = std::move(support);
        output["seed_support_proven"] = std::move(seeds);
        output["frontier_discovery_completed"] = std::move(discovery);
        output["finite_source_method"] = std::move(methods);
        return output;
    }
    std::vector<lcbinint::MagnificationResult> results;
    std::vector<double> epoch_seconds;
    {
        py::gil_scoped_release release;
        auto ordered_times = tv;
        if (!order.empty())
            for (std::size_t i = 0; i < order.size(); ++i) ordered_times[i] = tv[order[i]];
        std::vector<lcbinint::model::MagnificationExecutionPlan> plan(tv.size(), entry);
        if (!plan.empty()) plan.front().clear_binary_epoch_caches_before = true;
        results = lc.evaluate_preplanned_diagnostic(ordered_times, params, plan, &epoch_seconds, chart);
        restore_epoch_order(results, order);
        restore_epoch_order(epoch_seconds, order);
    }
    std::vector<double> magnifications, point_source_magnifications, errors;
    std::vector<int> converged, value_converged, support_certified;
    std::vector<int> frontier_discovery_completed, seed_support_proven;
    std::vector<int> center_image_count, augmented_seed_count, node_evaluations;
    std::vector<int> methods, safety_flags;
    std::vector<double> caustic_distances;
    std::vector<double> source_x, source_y;
    std::vector<std::string> method_names, stops;
    const auto count = results.size();
    magnifications.reserve(count); point_source_magnifications.reserve(count);
    errors.reserve(count); converged.reserve(count);
    value_converged.reserve(count); support_certified.reserve(count);
    frontier_discovery_completed.reserve(count); seed_support_proven.reserve(count);
    center_image_count.reserve(count); augmented_seed_count.reserve(count);
    node_evaluations.reserve(count); methods.reserve(count);
    method_names.reserve(count); stops.reserve(count);
    for (const auto& result : results) {
        const double estimate = std::isfinite(result.magnification)
            ? result.magnification : result.finite_source_magnification;
        source_x.push_back(result.source.x);
        source_y.push_back(result.source.y);
        magnifications.push_back(estimate);
        point_source_magnifications.push_back(result.point_source_magnification);
        errors.push_back(result.finite_source_error_estimate);
        const bool integral_route = result.finite_source_method ==
            static_cast<int>(Method::algebraic_boundary);
        value_converged.push_back(integral_route
            ? result.finite_source_value_converged
            : result.status == lcbinint::EvaluationStatus::ok &&
                  result.finite_source_converged);
        converged.push_back(result.status == lcbinint::EvaluationStatus::ok &&
                            result.finite_source_converged);
        support_certified.push_back(result.integral_support_certified);
        seed_support_proven.push_back(result.seed_support_proven);
        frontier_discovery_completed.push_back(
            result.frontier_discovery_completed);
        center_image_count.push_back(result.center_image_count);
        augmented_seed_count.push_back(result.augmented_seed_count);
        node_evaluations.push_back(result.finite_source_evaluations);
        methods.push_back(result.finite_source_method);
        safety_flags.push_back(result.point_source_safety_flags);
        caustic_distances.push_back(result.caustic_distance);
        method_names.emplace_back(lcbinint::magnification::finite_source_method_name(
            static_cast<Method>(result.finite_source_method)));
        stops.push_back(result.finite_source_stop.empty()
            ? "not_integrated" : result.finite_source_stop);
    }
    py::dict output;
    output["source_x"] = vec_to_numpy(std::move(source_x));
    output["source_y"] = vec_to_numpy(std::move(source_y));
    output["mu"] = vec_to_numpy(std::move(magnifications));
    output["point_source_magnification"] =
        vec_to_numpy(std::move(point_source_magnifications));
    output["error_estimate"] = vec_to_numpy(std::move(errors));
    output["value_converged"] = vec_to_numpy(std::move(value_converged));
    output["fully_converged"] = vec_to_numpy(std::move(converged));
    output["support_certified"] = vec_to_numpy(std::move(support_certified));
    output["frontier_discovery_completed"] =
        vec_to_numpy(std::move(frontier_discovery_completed));
    output["seed_support_proven"] = vec_to_numpy(std::move(seed_support_proven));
    output["center_image_count"] = vec_to_numpy(std::move(center_image_count));
    output["augmented_seed_count"] = vec_to_numpy(std::move(augmented_seed_count));
    output["node_evaluations"] = vec_to_numpy(std::move(node_evaluations));
    output["finite_source_method"] = vec_to_numpy(std::move(methods));
    output["integrator_backend"] = algebraic_backend_names(method_names,stops);
    output["finite_source_method_name"] = py::cast(std::move(method_names));
    output["stop"] = py::cast(std::move(stops));
    output["seconds"] = vec_to_numpy(std::move(epoch_seconds));
    output["point_source_safety_flags"] = vec_to_numpy(std::move(safety_flags));
    output["caustic_distances"] = vec_to_numpy(std::move(caustic_distances));
    return output;
}

lcbinint::magnification::FiniteSourceSettings finite_source_settings_from(
    const lcbi_params& params,
    const lcbi_options& options);

bool same_finite_source_settings(
    const lcbinint::magnification::FiniteSourceSettings& lhs,
    const lcbinint::magnification::FiniteSourceSettings& rhs)
{
    return lhs.source_bins == rhs.source_bins &&
        lhs.caustic_bins == rhs.caustic_bins &&
        lhs.grid_ratio == rhs.grid_ratio &&
        lhs.polar_source_bins == rhs.polar_source_bins &&
        lhs.polar_grid_ratio == rhs.polar_grid_ratio &&
        lhs.finite_mode == rhs.finite_mode &&
        lhs.kinji_threshold == rhs.kinji_threshold &&
        lhs.hex_threshold == rhs.hex_threshold &&
        lhs.adaptive_hex_threshold == rhs.adaptive_hex_threshold &&
        lhs.limb_darkening_c == rhs.limb_darkening_c &&
        lhs.limb_darkening_d == rhs.limb_darkening_d &&
        lhs.automatic_source_bins == rhs.automatic_source_bins &&
        lhs.max_source_bins == rhs.max_source_bins &&
        lhs.finite_source_tol == rhs.finite_source_tol &&
        lhs.finite_source_reltol == rhs.finite_source_reltol &&
        lhs.varying_projected_separation == rhs.varying_projected_separation &&
        lhs.source_orbit == rhs.source_orbit &&
        lhs.binary_integration_chart == rhs.binary_integration_chart;
}

lcbinint::magnification::FiniteSourceMagnifier&
cached_binding_finite_source_magnifier(
    const lcbinint::magnification::FiniteSourceSettings& settings)
{
    using Magnifier = lcbinint::magnification::FiniteSourceMagnifier;
    struct Entry {
        lcbinint::magnification::FiniteSourceSettings settings;
        std::unique_ptr<Magnifier> magnifier;
    };
    thread_local std::vector<Entry> entries;
    constexpr std::size_t kMaximumEntries = 4;
    for (auto& entry : entries) {
        if (same_finite_source_settings(entry.settings, settings))
            return *entry.magnifier;
    }
    if (entries.size() >= kMaximumEntries) entries.erase(entries.begin());
    entries.push_back({settings, std::make_unique<Magnifier>(settings)});
    return *entries.back().magnifier;
}

py::dict compute_algebraic_boundary_value_gradient(
    const lcbinint::lc::LightCurve& lc, const TimesArray& times,
    const lcbi_params& params, AlgebraicCurveArrays* compact, BinaryIntegrationChart chart)
{
    using Method = lcbinint::magnification::FiniteSourceMethod;
    const auto tv = times_from_array(times);
    const auto order = orbital_epoch_order(lc, tv);
    const auto resolved_params = lc.apply_coords(params);
    const auto geometry = lc.finite_source_geometry(tv, params);
    auto settings = finite_source_settings_from(params, lc.options());
    settings.source_orbit = lc.model().xallarap != LCBI_XALLARAP_NONE;
    settings.varying_projected_separation = lcbinint::model::projected_separation_varies(
        lcbinint::model::from_c_params(resolved_params));
    settings.binary_integration_chart = chart;
    if (!geometry.empty()) {
        settings.limb_darkening_c = geometry.front().limb_darkening_c;
        settings.limb_darkening_d = geometry.front().limb_darkening_d;
    }
    const double absolute_tolerance = settings.finite_source_tol > 0.0 ||
            settings.finite_source_reltol > 0.0
        ? settings.finite_source_tol : 1.0e-4;
    const double relative_tolerance = settings.finite_source_tol > 0.0 ||
            settings.finite_source_reltol > 0.0
        ? settings.finite_source_reltol : 1.0e-3;

    std::vector<double> magnifications, point_source_magnifications, errors;
    std::vector<int> value_converged, converged, support_certified;
    std::vector<int> frontier_discovery_completed, seed_support_proven;
    std::vector<int> center_image_count, augmented_seed_count, node_evaluations;
    std::vector<int> methods, gradient_valid, safety_flags;
    std::vector<double> caustic_distances;
    std::vector<double> gradients, local_gradients, epoch_seconds, source_x, source_y;
    std::vector<std::size_t> angular_error_rows;
    std::vector<double> angular_errors;
    const bool dynamic = lc.orbital_motion() != LCBI_ORBIT_STATIC || lc.model().parallax ||
        lc.model().xallarap != LCBI_XALLARAP_NONE;
    std::vector<std::string> method_names, stops, gradient_stops;
    const auto count = geometry.size();
    if (!compact) {
        magnifications.reserve(count); point_source_magnifications.reserve(count);
        errors.reserve(count); value_converged.reserve(count); converged.reserve(count);
        support_certified.reserve(count); frontier_discovery_completed.reserve(count);
        seed_support_proven.reserve(count); center_image_count.reserve(count);
        augmented_seed_count.reserve(count); node_evaluations.reserve(count);
        methods.reserve(count); gradient_valid.reserve(count);
        gradients.reserve(count * 7); epoch_seconds.reserve(count);
        method_names.reserve(count); stops.reserve(count);

    }
    const bool vbm = lc.options().vbm_compatible != 0;
    const bool center_of_mass = lc.options().center_of_mass != 0;
    const double t0 = resolved_params.t0;
    const double u0 = resolved_params.umin;
    const double tE = resolved_params.tE;
    const double alpha = resolved_params.theta;
    const double q = resolved_params.q;
    const double separation = resolved_params.sep;
    const double cosine = std::cos(alpha);
    const double sine = std::sin(alpha);
    double offset_q = 0.0;
    double offset_s = 0.0;
    if (!vbm && !center_of_mass && separation > 1.0) {
        offset_q = (separation - 1.0 / separation) /
            ((1.0 + q) * (1.0 + q));
        offset_s = q / (1.0 + q) *
            (1.0 + 1.0 / (separation * separation));
    }
    auto& magnifier = cached_binding_finite_source_magnifier(settings);
    magnifier.clear_binary_epoch_caches();
    lcbinint::magnification::PointSourceMagnifier point;
    const bool barycentric = lc.options().vbm_compatible != 0 ||
        lc.options().center_of_mass != 0;
    {
        py::gil_scoped_release release;
        for (std::size_t position = 0; position < count; ++position) {
            const auto i = order.empty() ? position : order[position];
            const auto started = compact ? std::chrono::steady_clock::time_point{} : std::chrono::steady_clock::now();
            lcbinint::magnification::AlgebraicBoundarySettings ad_settings;
            ad_settings.absolute_tolerance = absolute_tolerance;
            ad_settings.relative_tolerance = relative_tolerance;

            lcbinint::magnification::FiniteSourceResult value;
            double point_magnification = std::numeric_limits<double>::quiet_NaN();
            const auto jacobian = magnifier.algebraic_boundary_binary_jacobian(
                geometry[i].separation,
                geometry[i].mass_ratio,
                geometry[i].source,
                geometry[i].source_radius,
                ad_settings,
                &value,
                &point_magnification, barycentric, &point);

            const bool integral_route = value.decision.method == Method::algebraic_boundary;
            if (!compact) {
                source_x.push_back(geometry[i].source.x);
                source_y.push_back(geometry[i].source.y);
                local_gradients.insert(local_gradients.end(), jacobian.jacobian.begin(),
                                       jacobian.jacobian.end());
                const double estimate = value.magnification;
                magnifications.push_back(estimate);
                point_source_magnifications.push_back(point_magnification);
                errors.push_back(value.error_estimate);
                value_converged.push_back(integral_route
                    ? value.value_converged : value.converged);
                converged.push_back(value.converged);
                support_certified.push_back(value.integral_support_certified);
                frontier_discovery_completed.push_back(value.frontier_discovery_completed);
                seed_support_proven.push_back(value.seed_support_proven);
                center_image_count.push_back(value.center_image_count != 0
                    ? value.center_image_count : value.image_count);
                augmented_seed_count.push_back(value.augmented_seed_count);
                node_evaluations.push_back(value.decision.estimated_evaluations);
                methods.push_back(static_cast<int>(value.decision.method));
                safety_flags.push_back(value.point_source_safety_flags);
                caustic_distances.push_back(value.caustic_distance);
                method_names.emplace_back(
                    lcbinint::magnification::finite_source_method_name(value.decision.method));
                stops.push_back(value.diagnostic_stop.empty()
                    ? "not_integrated" : value.diagnostic_stop);

            }
            bool valid = (integral_route ? value.value_converged : value.converged) &&
                jacobian.success && jacobian.grad_reliable;
            bool candidate_available = true;
            for (const auto derivative : jacobian.jacobian)
                candidate_available = candidate_available && std::isfinite(derivative);
            if (!compact) {
                gradient_stops.push_back(jacobian.grad_reliable
                    ? "usable_uncertified" : jacobian.unsafe_reason);
            }
            if (dynamic) {
                if (value.converged && jacobian.success && jacobian.angular_gradient_errors) {
                    angular_error_rows.push_back(i);  // original input epoch
                    const auto& errors = *jacobian.angular_gradient_errors;
                    angular_errors.insert(angular_errors.end(), errors.begin(), errors.end());
                }
                if (!candidate_available)
                    throw std::runtime_error("algebraic_boundary: no finite local derivative candidate");
                if (compact) {
                    compact->value(i, value.magnification, integral_route ? value.value_converged : value.converged,
                        value.converged, value.integral_support_certified, value.seed_support_proven,
                        value.frontier_discovery_completed, integral_route);
                    compact->gradient(i, jacobian.jacobian, valid && candidate_available);
                    continue;
                }
                gradient_valid.push_back(valid ? 1 : 0);
                epoch_seconds.push_back(std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - started).count());
                continue;
            }
            const double tau = (tv[i] - t0) / tE;
            double dx_dt0, dy_dt0, dx_du0, dy_du0;
            double dx_dtE, dy_dtE, dx_dalpha, dy_dalpha;
            if (vbm) {
                dx_dt0 = -cosine / tE;
                dy_dt0 = -sine / tE;
                dx_du0 = -sine;
                dy_du0 = cosine;
                dx_dtE = -tau * cosine / tE;
                dy_dtE = -tau * sine / tE;
                dx_dalpha = -tau * sine - u0 * cosine;
                dy_dalpha = tau * cosine - u0 * sine;
            } else {
                dx_dt0 = -cosine / tE;
                dy_dt0 = sine / tE;
                dx_du0 = sine;
                dy_du0 = cosine;
                dx_dtE = -tau * cosine / tE;
                dy_dtE = tau * sine / tE;
                dx_dalpha = -tau * sine + u0 * cosine;
                dy_dalpha = -u0 * sine - tau * cosine;
            }
            const double gx = candidate_available ? jacobian.jacobian[0] : 0.0;
            const double gy = candidate_available ? jacobian.jacobian[1] : 0.0;
            const double grho = candidate_available ? jacobian.jacobian[2] : 0.0;
            const double gq = candidate_available ? jacobian.jacobian[3] : 0.0;
            const double gs = candidate_available ? jacobian.jacobian[4] : 0.0;
            std::array<double, 7> mapped{
                gx * dx_dt0 + gy * dy_dt0,
                gx * dx_du0 + gy * dy_du0,
                gx * dx_dtE + gy * dy_dtE,
                gx * dx_dalpha + gy * dy_dalpha,
                grho,
                gq * (vbm ? -1.0 / (q * q) : 1.0) - gx * offset_q,
                gs - gx * offset_s,
            };
            if(jacobian.angular_gradient_errors) {
                const auto& e=*jacobian.angular_gradient_errors;
                // Retain the contributions before cancellation as a roundoff
                // scale when pulling the local estimates into trajectory space.
                constexpr double eps=16*std::numeric_limits<double>::epsilon();
                const double ex=e[0]+eps*std::abs(gx),ey=e[1]+eps*std::abs(gy);
                const auto xy=[&](double dx,double dy){return std::abs(dx)*ex+std::abs(dy)*ey;};
                const std::array<double,7> error{xy(dx_dt0,dy_dt0),xy(dx_du0,dy_du0),
                    xy(dx_dtE,dy_dtE),xy(dx_dalpha,dy_dalpha),e[2],
                    (vbm ? (e[3]+eps*std::abs(gq))/q/q : e[3])+std::abs(offset_q)*ex,
                    e[4]+eps*std::abs(gs)+std::abs(offset_s)*ex};
                valid=value.converged && jacobian.success;
                for(size_t j=0;j<mapped.size();++j) {
                    const double budget=std::max(absolute_tolerance,
                        relative_tolerance*std::max(1.,std::abs(mapped[j])));
                    valid=valid && std::isfinite(error[j]) && error[j]<=budget;
                }
                if(!compact)gradient_stops.back()=valid ? "angular_gradient_within_budget" :
                    "angular_gradient_accuracy_limited";
            }
            bool mapped_finite = candidate_available;
            for (const auto derivative : mapped)
                mapped_finite = mapped_finite && std::isfinite(derivative);

            if (!mapped_finite)
                throw std::runtime_error("algebraic_boundary: no finite mapped derivative candidate");
            if (compact) {
                compact->value(i, value.magnification, integral_route ? value.value_converged : value.converged,
                    value.converged, value.integral_support_certified, value.seed_support_proven,
                    value.frontier_discovery_completed, integral_route);
                compact->gradient(i, mapped, valid);
                continue;
            }
            gradient_valid.push_back(valid && mapped_finite ? 1 : 0);
            for (const auto derivative : mapped)
                gradients.push_back(derivative);
            const auto elapsed = std::chrono::steady_clock::now() - started;
            epoch_seconds.push_back(std::chrono::duration<double>(elapsed).count());
        }
    }

    const auto add_angular_budget = [&](py::dict& output) {
        if (!angular_error_rows.empty()) {
            py::dict budget;
            budget["errors"] = matrix_to_numpy(std::move(angular_errors), angular_error_rows.size(), 5);
            budget["rows"] = vec_to_numpy(std::move(angular_error_rows));
            budget["atol"] = absolute_tolerance;
            budget["rtol"] = relative_tolerance;
            output["angular_gradient_budget"] = std::move(budget);
        }
    };
    if (compact) {
        auto output = compact->result();
        if (dynamic) {
            output["local_gradients"] = output.attr("pop")("gradients");
            add_angular_budget(output);
        }
        return output;
    }
    for (auto* values : {&magnifications, &point_source_magnifications, &errors,
                        &epoch_seconds, &source_x, &source_y, &caustic_distances})
        restore_epoch_order(*values, order);
    for (auto* values : {&value_converged, &converged, &support_certified,
                        &frontier_discovery_completed, &seed_support_proven,
                        &center_image_count, &augmented_seed_count, &node_evaluations,
                        &methods, &gradient_valid, &safety_flags})
        restore_epoch_order(*values, order);
    for (auto* values : {&method_names, &stops, &gradient_stops})
        restore_epoch_order(*values, order);
    restore_epoch_order(gradients, order, 7);
    restore_epoch_order(local_gradients, order, 5);
    py::dict output;
    output["source_x"] = vec_to_numpy(std::move(source_x));
    output["source_y"] = vec_to_numpy(std::move(source_y));
    output["mu"] = vec_to_numpy(std::move(magnifications));
    output["point_source_magnification"] =
        vec_to_numpy(std::move(point_source_magnifications));
    output["error_estimate"] = vec_to_numpy(std::move(errors));
    output["value_converged"] = vec_to_numpy(std::move(value_converged));
    output["fully_converged"] = vec_to_numpy(std::move(converged));
    output["support_certified"] = vec_to_numpy(std::move(support_certified));
    output["frontier_discovery_completed"] =
        vec_to_numpy(std::move(frontier_discovery_completed));
    output["seed_support_proven"] = vec_to_numpy(std::move(seed_support_proven));
    output["center_image_count"] = vec_to_numpy(std::move(center_image_count));
    output["augmented_seed_count"] = vec_to_numpy(std::move(augmented_seed_count));
    output["node_evaluations"] = vec_to_numpy(std::move(node_evaluations));
    output["finite_source_method"] = vec_to_numpy(std::move(methods));
    output["integrator_backend"] = algebraic_backend_names(method_names,stops);
    output["finite_source_method_name"] = py::cast(std::move(method_names));
    output["stop"] = py::cast(std::move(stops));
    output["seconds"] = vec_to_numpy(std::move(epoch_seconds));
    if (!dynamic) output["gradients"] = matrix_to_numpy(
        std::move(gradients), static_cast<py::ssize_t>(count), 7);
    add_angular_budget(output);
    output["local_gradients"] = matrix_to_numpy(
        std::move(local_gradients), static_cast<py::ssize_t>(count), 5);
    output["gradient_valid"] = vec_to_numpy(std::move(gradient_valid));
    output["gradient_stop"] = py::cast(std::move(gradient_stops));
    output["point_source_safety_flags"] = vec_to_numpy(std::move(safety_flags));
    output["caustic_distances"] = vec_to_numpy(std::move(caustic_distances));
    return output;
}

py::dict compute_algebraic_boundary_jacobian(
    const lcbinint::lc::LightCurve& lc, const TimesArray& times,
    const lcbi_params& params,
    const std::vector<int>& route_methods,
    const std::vector<double>& authoritative_magnifications)
{
    const auto tv = times_from_array(times);
    const auto geometry = lc.finite_source_geometry(tv, params);
    if (route_methods.size() != geometry.size() ||
        authoritative_magnifications.size() != geometry.size()) {
        throw std::invalid_argument(
            "algebraic-boundary gradient route hints must match times");
    }
    const auto settings = finite_source_settings_from(params, lc.options());
    double absolute_tolerance = settings.finite_source_tol;
    double relative_tolerance = settings.finite_source_reltol;
    if (absolute_tolerance == 0.0 && relative_tolerance == 0.0) {
        absolute_tolerance = 1.0e-4;
        relative_tolerance = 1.0e-3;
    }

    constexpr std::size_t kJacobianSize = 5;
    std::vector<double> jacobians(
        geometry.size() * kJacobianSize,
        std::numeric_limits<double>::quiet_NaN());
    std::vector<int> gradient_valid(geometry.size(), 0);
    lcbinint::magnification::FiniteSourceMagnifier magnifier(settings);
    {
        py::gil_scoped_release release;
        for (std::size_t i = 0; i < geometry.size(); ++i) {
            lcbinint::magnification::AlgebraicBoundarySettings ad_settings;
            ad_settings.absolute_tolerance = absolute_tolerance;
            ad_settings.relative_tolerance = relative_tolerance;

            lcbinint::magnification::autodiff::AlgebraicBoundaryJacobian row;
            const auto method = static_cast<
                lcbinint::magnification::FiniteSourceMethod>(route_methods[i]);
            if (method == lcbinint::magnification::FiniteSourceMethod::quadrupole) {
                const auto& g = geometry[i];
                lcbinint::magnification::PointSourceMagnifier point;
                lcbinint::magnification::BinaryQuadrupoleImages center;
                point.binary_safety_diagnostic_cached(g.separation, g.mass_ratio, g.source, &center);
                row = lcbinint::magnification::autodiff::binary_quadrupole_jacobian(
                    g.separation, g.mass_ratio, g.source_radius, settings.limb_darkening_c,
                    center);
            } else if (method == lcbinint::magnification::FiniteSourceMethod::point_source ||
                method == lcbinint::magnification::FiniteSourceMethod::hexadecapole) {
                lcbinint::magnification::autodiff::FrozenLensBranch branch;
                branch.separation_sign = geometry[i].separation < 0.0 ? -1.0 : 1.0;
                branch.q_below_one = std::abs(geometry[i].mass_ratio) < 1.0;
                const std::array<double, 5> local_params{
                    geometry[i].source.x,
                    geometry[i].source.y,
                    geometry[i].source_radius,
                    std::abs(geometry[i].mass_ratio),
                    std::abs(geometry[i].separation),
                };
                row = lcbinint::magnification::autodiff::
                    algebraic_boundary_multipole_jacobian(
                        local_params, branch,
                        settings.limb_darkening_c,
                        settings.limb_darkening_d,
                        method == lcbinint::magnification::FiniteSourceMethod::hexadecapole,
                        authoritative_magnifications[i]);
            } else {
                row = magnifier.algebraic_boundary_binary_jacobian(
                    geometry[i].separation,
                    geometry[i].mass_ratio,
                    geometry[i].source,
                    geometry[i].source_radius,
                    ad_settings, nullptr, nullptr,
                    lc.options().vbm_compatible != 0 || lc.options().center_of_mass != 0);
            }
            bool candidate_available = true;
            for (const double derivative : row.jacobian)
                candidate_available = candidate_available && std::isfinite(derivative);
            if (!candidate_available)
                throw std::runtime_error("algebraic_boundary: no finite derivative candidate");
            gradient_valid[i] = row.grad_reliable ? 1 : 0;
            std::copy(row.jacobian.begin(), row.jacobian.end(),
                      jacobians.begin() + i * kJacobianSize);
        }
    }

    py::dict output;
    output["jacobian"] = matrix_to_numpy(
        std::move(jacobians), static_cast<py::ssize_t>(geometry.size()),
        static_cast<py::ssize_t>(kJacobianSize));
    output["gradient_valid"] = vec_to_numpy(std::move(gradient_valid));
    return output;
}

py::array_t<double> compute_preplanned(
    const lcbinint::lc::LightCurve& lc,
    const TimesArray& times,
    const lcbi_params& params,
    const std::vector<int>& methods,
    const std::vector<int>& resolutions)
{
    const std::vector<double> tv = times_from_array(times);
    const auto plan =
        execution_plan_from(methods, resolutions);
    std::vector<double> magnifications;
    {
        py::gil_scoped_release release;
        magnifications = lc.magnification_preplanned(tv, params, plan);
    }
    return vec_to_numpy(std::move(magnifications));
}

py::dict compute_preplanned_diagnostic(
    const lcbinint::lc::LightCurve& lc,
    const TimesArray& times,
    const lcbi_params& params,
    const std::vector<int>& methods,
    const std::vector<int>& resolutions)
{
    const std::vector<double> tv = times_from_array(times);
    const auto plan =
        execution_plan_from(methods, resolutions);
    std::vector<lcbinint::MagnificationResult> results;
    std::vector<double> epoch_seconds;
    {
        py::gil_scoped_release release;
        results = lc.evaluate_preplanned_diagnostic(
            tv, params, plan, &epoch_seconds);
    }
    std::vector<double> magnifications;
    std::vector<double> errors;
    std::vector<int> converged;
    std::vector<int> actual_methods;
    magnifications.reserve(results.size());
    errors.reserve(results.size());
    converged.reserve(results.size());
    actual_methods.reserve(results.size());
    for (const auto& result : results) {
        magnifications.push_back(result.finite_source_magnification);
        errors.push_back(result.finite_source_error_estimate);
        converged.push_back(
            result.status == lcbinint::EvaluationStatus::ok &&
            result.finite_source_converged);
        actual_methods.push_back(result.finite_source_method);
    }
    py::dict output;
    output["magnification"] = vec_to_numpy(std::move(magnifications));
    output["error_estimate"] = vec_to_numpy(std::move(errors));
    output["converged"] = py::cast(std::move(converged));
    output["method"] = py::cast(std::move(actual_methods));
    output["seconds"] = vec_to_numpy(std::move(epoch_seconds));
    return output;
}

py::dict compute_preplanned_xy_diagnostic(
    const lcbinint::lc::LightCurve& lc,
    const TimesArray& source_x,
    const TimesArray& source_y,
    const lcbi_params& params,
    const std::vector<int>& methods,
    const std::vector<int>& resolutions)
{
    const std::vector<double> xv = times_from_array(source_x);
    const std::vector<double> yv = times_from_array(source_y);
    const auto plan =
        execution_plan_from(methods, resolutions);
    std::vector<lcbinint::MagnificationResult> results;
    std::vector<double> epoch_seconds;
    {
        py::gil_scoped_release release;
        results = lc.evaluate_preplanned_xy_diagnostic(
            xv, yv, params, plan, &epoch_seconds);
    }
    std::vector<double> magnifications;
    std::vector<double> errors;
    std::vector<int> converged;
    std::vector<int> actual_methods;
    magnifications.reserve(results.size());
    errors.reserve(results.size());
    converged.reserve(results.size());
    actual_methods.reserve(results.size());
    for (const auto& result : results) {
        magnifications.push_back(result.finite_source_magnification);
        errors.push_back(result.finite_source_error_estimate);
        converged.push_back(
            result.status == lcbinint::EvaluationStatus::ok &&
            result.finite_source_converged);
        actual_methods.push_back(result.finite_source_method);
    }
    py::dict output;
    output["magnification"] = vec_to_numpy(std::move(magnifications));
    output["error_estimate"] = vec_to_numpy(std::move(errors));
    output["converged"] = py::cast(std::move(converged));
    output["method"] = py::cast(std::move(actual_methods));
    output["seconds"] = vec_to_numpy(std::move(epoch_seconds));
    return output;
}

lcbi_params inference_params_from_object(const py::handle& item)
{
    const auto object = py::reinterpret_borrow<py::object>(item);
    if (!py::isinstance<py::dict>(object)) {
        return object.cast<lcbi_params>();
    }
    const py::dict input = object.cast<py::dict>();
    py::dict filtered;
    for (const auto& entry : input) {
        const std::string key = entry.first.cast<std::string>();
        if (key.rfind("Fs_", 0) == 0 || key.rfind("Fb_", 0) == 0) continue;
        filtered[entry.first] = entry.second;
    }
    return params_from_dict(filtered);
}

struct InferenceParameterRow {
    lcbi_params primary;
    lcbi_params secondary;
    double source_ratio = 1.0;
};

InferenceParameterRow binary_source_parameter_row(
    const py::dict& values,
    const lcbinint::lc::Model& model)
{
    InferenceParameterRow row;
    row.primary = params_from_dict(values);
    row.secondary = row.primary;

    bool has_rho1 = false;
    bool has_t0_2 = false;
    bool has_u0_2 = false;
    bool has_rho2 = false;
    bool has_flux_ratio = false;
    bool has_mass_ratio = false;
    double source_mass_ratio = 0.0;
    double rho1 = 0.0;
    double rho2 = 0.0;
    for (const auto& entry : values) {
        const std::string key = entry.first.cast<std::string>();
        if (key == "rho") {
            throw std::invalid_argument("binary source uses rho1, not rho");
        }
        if (key == "rho1") {
            rho1 = entry.second.cast<double>();
            has_rho1 = true;
        }
        else if (key == "t0_2") {
            row.secondary.t0 = entry.second.cast<double>();
            has_t0_2 = true;
        } else if (key == "u0_2") {
            row.secondary.umin = entry.second.cast<double>();
            has_u0_2 = true;
        } else if (key == "rho2") {
            rho2 = entry.second.cast<double>();
            row.secondary.rho = rho2;
            has_rho2 = true;
        } else if (key == "flux_ratio") {
            row.source_ratio = entry.second.cast<double>();
            has_flux_ratio = true;
        } else if (key == "source_mass_ratio") {
            source_mass_ratio = entry.second.cast<double>();
            has_mass_ratio = true;
        }
    }
    const bool has_xallarap = model.xallarap != LCBI_XALLARAP_NONE;
    const bool offset_coordinates =
        model.source_orbit_coordinates == lcbinint::lc::SourceOrbitCoordinates::trajectory_offset;
    const bool needs_secondary_track = !has_xallarap || offset_coordinates;
    if (!(has_rho1 && has_rho2 && has_flux_ratio) ||
        (needs_secondary_track && !(has_t0_2 && has_u0_2)) ||
        (has_xallarap && !has_mass_ratio)) {
        throw std::invalid_argument(
            "binary source requires rho1, rho2, flux_ratio, and the parameters for its selected orbit coordinates");
    }
    if (!(std::isfinite(row.primary.rho) && row.primary.rho >= 0.0 &&
          std::isfinite(row.secondary.rho) && row.secondary.rho >= 0.0 &&
          std::isfinite(row.source_ratio) && row.source_ratio >= 0.0)) {
        throw std::invalid_argument(
            "binary-source rho1, rho2, and flux_ratio must be finite and non-negative");
    }
    if (has_xallarap && !(std::isfinite(source_mass_ratio) && source_mass_ratio > 0.0)) {
        throw std::invalid_argument("source_mass_ratio must be finite and positive");
    }
    if (!has_xallarap) return row;

    if (offset_coordinates) {
        // t0/u0 and t0_2/u0_2 specify the two tangent trajectories. Convert
        // their projected separation at t_ref into the CoM state required by
        // the velocity xallarap propagators.
        const double q = source_mass_ratio;
        const double inv_total_mass = 1.0 / (1.0 + q);
        const double relative_tau = (row.primary.t0 - row.secondary.t0) / row.primary.tE;
        const double relative_beta = row.secondary.umin - row.primary.umin;
        row.primary.t0 = (row.primary.t0 + q * row.secondary.t0) * inv_total_mass;
        row.primary.umin = (row.primary.umin + q * row.secondary.umin) * inv_total_mass;
        row.secondary = row.primary;
        row.primary.rho = rho1;
        row.secondary.rho = rho2;
        row.primary.xi_1 = -q * inv_total_mass * relative_tau;
        row.primary.xi_2 = -q * inv_total_mass * relative_beta;
        row.secondary.xi_1 = -row.primary.xi_1 / q;
        row.secondary.xi_2 = -row.primary.xi_2 / q;
    } else {
        // xallarap coordinates use the supplied source-one state around the
        // CoM; source two is fixed by the dynamical mass ratio.
        row.secondary.xi_1 = -row.primary.xi_1 / source_mass_ratio;
        row.secondary.xi_2 = -row.primary.xi_2 / source_mass_ratio;
    }
    return row;
}

InferenceParameterRow inference_parameter_row(
    const py::handle& item, const lcbinint::lc::Model& model)
{
    const bool binary_source = model.source == lcbinint::lc::SourceKind::binary;
    if (!binary_source) {
        InferenceParameterRow row;
        row.primary = inference_params_from_object(item);
        row.secondary = row.primary;
        return row;
    }
    const auto object = py::reinterpret_borrow<py::object>(item);
    if (!py::isinstance<py::dict>(object)) {
        throw std::invalid_argument(
            "binary-source batch rows must be parameter dictionaries");
    }
    return binary_source_parameter_row(object.cast<py::dict>(), model);
}

py::array_t<double> compute_batch(
    const lcbinint::lc::LightCurve& lc,
    const TimesArray& times,
    const py::sequence& parameter_rows)
{
    const std::vector<double> tv = times_from_array(times);
    const bool binary_source =
        lc.source_kind() == lcbinint::lc::SourceKind::binary;
    std::vector<lcbi_params> parameters;
    std::vector<lcbi_params> secondary_parameters;
    std::vector<double> source_ratios;
    const auto count = static_cast<std::size_t>(py::len(parameter_rows));
    parameters.reserve(count);
    if (binary_source) {
        secondary_parameters.reserve(count);
        source_ratios.reserve(count);
    }
    for (const auto& item : parameter_rows) {
        const auto row = inference_parameter_row(item, lc.model());
        parameters.push_back(row.primary);
        if (binary_source) {
            secondary_parameters.push_back(row.secondary);
            source_ratios.push_back(row.source_ratio);
        }
    }
    std::vector<double> values;
    {
        py::gil_scoped_release release;
        values = lc.magnification_batch(
            tv, parameters, secondary_parameters, source_ratios);
    }
    return matrix_to_numpy(
        std::move(values), static_cast<py::ssize_t>(parameters.size()),
        static_cast<py::ssize_t>(tv.size()));
}

py::dict compute_light_curve_log_likelihood_batch(
    const lcbinint::lc::LightCurve& lc,
    py::array_t<double, py::array::c_style | py::array::forcecast> times,
    py::array_t<double, py::array::c_style | py::array::forcecast> flux,
    py::array_t<double, py::array::c_style | py::array::forcecast> error,
    const py::sequence& parameter_rows,
    const std::string& distribution_name,
    const std::string& flux_mode_name,
    double nu,
    py::object sampled_source_object,
    py::object sampled_blend_object)
{
    using Distribution = lcbinint::lc::LikelihoodDistribution;
    using FluxMode = lcbinint::lc::FluxMode;
    const bool binary_source =
        lc.source_kind() == lcbinint::lc::SourceKind::binary;
    const Distribution distribution = distribution_name == "gaussian"
        ? Distribution::gaussian
        : distribution_name == "student_t" ? Distribution::student_t
        : throw std::invalid_argument(
            "distribution must be 'gaussian' or 'student_t'");
    const FluxMode flux_mode = flux_mode_name == "fit" ? FluxMode::fit
        : flux_mode_name == "sample" ? FluxMode::sample
        : flux_mode_name == "marginalize" ? FluxMode::marginalize
        : throw std::invalid_argument(
            "flux_mode must be 'fit', 'sample', or 'marginalize'");

    const auto times_buffer = times.request();
    const auto flux_buffer = flux.request();
    const auto error_buffer = error.request();
    if (times_buffer.ndim != 1 || flux_buffer.ndim != 1 ||
        error_buffer.ndim != 1) {
        throw std::invalid_argument("times, flux, and error must be one-dimensional");
    }
    const auto* times_ptr = static_cast<const double*>(times_buffer.ptr);
    const auto* flux_ptr = static_cast<const double*>(flux_buffer.ptr);
    const auto* error_ptr = static_cast<const double*>(error_buffer.ptr);
    std::vector<double> times_vector(times_ptr, times_ptr + times_buffer.size);
    std::vector<double> flux_vector(flux_ptr, flux_ptr + flux_buffer.size);
    std::vector<double> error_vector(error_ptr, error_ptr + error_buffer.size);
    std::vector<lcbi_params> parameters;
    std::vector<lcbi_params> secondary_parameters;
    std::vector<double> source_ratios;
    parameters.reserve(static_cast<std::size_t>(py::len(parameter_rows)));
    if (binary_source) {
        secondary_parameters.reserve(
            static_cast<std::size_t>(py::len(parameter_rows)));
        source_ratios.reserve(
            static_cast<std::size_t>(py::len(parameter_rows)));
    }
    for (const auto& item : parameter_rows) {
        const auto row = inference_parameter_row(item, lc.model());
        parameters.push_back(row.primary);
        if (binary_source) {
            secondary_parameters.push_back(row.secondary);
            source_ratios.push_back(row.source_ratio);
        }
    }

    auto optional_vector = [](py::object value) {
        std::vector<double> output;
        if (value.is_none()) return output;
        py::array_t<double, py::array::c_style | py::array::forcecast> array(value);
        const auto buffer = array.request();
        if (buffer.ndim != 1) {
            throw std::invalid_argument("sampled flux arrays must be one-dimensional");
        }
        const auto* ptr = static_cast<const double*>(buffer.ptr);
        output.assign(ptr, ptr + buffer.size);
        return output;
    };
    std::vector<double> sampled_source = optional_vector(sampled_source_object);
    std::vector<double> sampled_blend = optional_vector(sampled_blend_object);
    lcbinint::lc::LikelihoodBatchResult result;
    {
        py::gil_scoped_release release;
        result = lc.light_curve_log_likelihood_batch(
            times_vector, flux_vector, error_vector, parameters,
            distribution, flux_mode, nu, sampled_source, sampled_blend,
            secondary_parameters, source_ratios);
    }
    py::dict output;
    output["log_likelihood"] = vec_to_numpy(std::move(result.log_likelihood));
    output["source_flux"] = vec_to_numpy(std::move(result.source_flux));
    output["blend_flux"] = vec_to_numpy(std::move(result.blend_flux));
    output["conditional_scale"] =
        vec_to_numpy(std::move(result.conditional_scale));
    output["conditional_df"] = vec_to_numpy(std::move(result.conditional_df));
    return output;
}

std::string finite_source_method_name_from_int(int method)
{
    return lcbinint::magnification::finite_source_method_name(
        static_cast<lcbinint::magnification::FiniteSourceMethod>(method));
}

PyLightCurveInfo compute_info(
    const lcbinint::lc::LightCurve& lc,
    const TimesArray&               times,
    const lcbi_params&              params)
{
    std::vector<double> tv = times_from_array(times);
    const int n = static_cast<int>(tv.size());
    std::vector<lcbinint::MagnificationResult> results;
    {
        py::gil_scoped_release release;
        // Diagnostics deliberately retain the finite last iterate when the
        // solver exhausts its refinement capacity.  Ordinary magnification,
        // likelihood, and C API paths fail closed on the same status.
        results = lc.evaluate_diagnostic(tv, params);
    }

    PyLightCurveInfo info;
    info.times = std::move(tv);
    info.magnifications.reserve(static_cast<std::size_t>(n));
    info.point_source_magnifications.reserve(static_cast<std::size_t>(n));
    info.finite_source_magnifications.reserve(static_cast<std::size_t>(n));
    info.source_x.reserve(static_cast<std::size_t>(n));
    info.source_y.reserve(static_cast<std::size_t>(n));
    info.image_counts.reserve(static_cast<std::size_t>(n));
    info.finite_source_methods.reserve(static_cast<std::size_t>(n));
    info.finite_source_method_names.reserve(static_cast<std::size_t>(n));
    info.finite_source_error_estimates.reserve(static_cast<std::size_t>(n));
    info.finite_source_refinement_levels.reserve(static_cast<std::size_t>(n));
    info.finite_source_converged.reserve(static_cast<std::size_t>(n));
    info.statuses.reserve(static_cast<std::size_t>(n));
    info.root_candidate_counts.reserve(static_cast<std::size_t>(n));
    info.root_duplicate_counts.reserve(static_cast<std::size_t>(n));
    info.root_polish_failure_counts.reserve(static_cast<std::size_t>(n));
    info.root_used_warm_start.reserve(static_cast<std::size_t>(n));
    info.root_used_cold_retry.reserve(static_cast<std::size_t>(n));
    info.root_used_high_precision.reserve(static_cast<std::size_t>(n));
    info.root_needs_high_precision.reserve(static_cast<std::size_t>(n));
    info.root_max_residuals.reserve(static_cast<std::size_t>(n));
    info.point_source_quadrupole_indicators.reserve(static_cast<std::size_t>(n));
    info.point_source_cusp_indicators.reserve(static_cast<std::size_t>(n));
    info.point_source_ghost_indicators.reserve(static_cast<std::size_t>(n));
    info.point_source_planetary_distances2.reserve(static_cast<std::size_t>(n));
    info.point_source_safety_tolerances.reserve(static_cast<std::size_t>(n));
    info.point_source_ghost_counts.reserve(static_cast<std::size_t>(n));
    info.point_source_safety_flags.reserve(static_cast<std::size_t>(n));
    info.separations.reserve(static_cast<std::size_t>(n));
    info.mass_ratios.reserve(static_cast<std::size_t>(n));
    info.caustic_distances.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const auto& result = results[static_cast<std::size_t>(i)];
        const double estimate = std::isfinite(result.magnification)
            ? result.magnification
            : (std::isfinite(result.finite_source_magnification)
                ? result.finite_source_magnification
                : (std::isfinite(result.point_source_magnification)
                    ? result.point_source_magnification
                    : 1.0));
        info.magnifications.push_back(estimate);
        info.point_source_magnifications.push_back(result.point_source_magnification);
        info.finite_source_magnifications.push_back(result.finite_source_magnification);
        info.source_x.push_back(result.source.x);
        info.source_y.push_back(result.source.y);
        info.image_counts.push_back(result.image_count);
        info.finite_source_methods.push_back(result.finite_source_method);
        info.finite_source_method_names.push_back(
            finite_source_method_name_from_int(result.finite_source_method));
        info.finite_source_error_estimates.push_back(result.finite_source_error_estimate);
        info.finite_source_refinement_levels.push_back(result.finite_source_refinement_level);
        info.root_candidate_counts.push_back(result.root_candidate_count);
        info.root_duplicate_counts.push_back(result.root_duplicate_count);
        info.root_polish_failure_counts.push_back(result.root_polish_failure_count);
        info.root_used_warm_start.push_back(result.root_used_warm_start);
        info.root_used_cold_retry.push_back(result.root_used_cold_retry);
        info.root_used_high_precision.push_back(result.root_used_high_precision);
        info.root_needs_high_precision.push_back(result.root_needs_high_precision);
        info.root_max_residuals.push_back(result.root_max_residual);
        info.point_source_quadrupole_indicators.push_back(
            result.point_source_quadrupole_indicator);
        info.point_source_cusp_indicators.push_back(result.point_source_cusp_indicator);
        info.point_source_ghost_indicators.push_back(result.point_source_ghost_indicator);
        info.point_source_planetary_distances2.push_back(
            result.point_source_planetary_distance2);
        info.point_source_safety_tolerances.push_back(
            result.point_source_safety_tolerance);
        info.point_source_ghost_counts.push_back(result.point_source_ghost_count);
        info.point_source_safety_flags.push_back(result.point_source_safety_flags);
        info.separations.push_back(result.separation);
        info.mass_ratios.push_back(result.mass_ratio);
        info.caustic_distances.push_back(result.caustic_distance);
        info.statuses.push_back(lcbinint::evaluation_status_name(result.status));
        const bool converged =
            result.status == lcbinint::EvaluationStatus::ok &&
            result.finite_source_converged;
        info.finite_source_converged.push_back(converged);
        if (!converged) {
            info.all_converged = false;
            info.unconverged_indices.push_back(i);
        }
	    }
	    return info;
	}

lcbinint::magnification::FiniteSourceSettings finite_source_settings_from(
    const lcbi_params& params,
    const lcbi_options& options)
{
    lcbinint::magnification::FiniteSourceSettings settings;
    settings.source_bins = options.source_bins;
    settings.caustic_bins = options.caustic_bins;
    settings.grid_ratio = options.grid_ratio;
    settings.polar_source_bins = options.polar_source_bins;
    settings.polar_grid_ratio = options.polar_grid_ratio;
    settings.finite_mode = options.mode;
    settings.kinji_threshold = options.point_source_threshold;
    settings.hex_threshold = options.hexadecapole_threshold;
    settings.adaptive_hex_threshold = options.adaptive_hex_threshold;
    settings.limb_darkening_c = params.limb_darkening_c;
    settings.limb_darkening_d = params.limb_darkening_d;
    settings.automatic_source_bins = options.automatic_source_bins != 0;
    settings.max_source_bins = options.max_source_bins;
    settings.finite_source_tol = options.finite_source_tol;
    settings.finite_source_reltol = options.finite_source_reltol;
    return settings;
}

PyGeometryBranches branches_to_python(
    const std::vector<std::vector<lcbinint::SourcePosition>>& branches)
{
    PyGeometryBranches out;
    out.x.reserve(branches.size());
    out.y.reserve(branches.size());
    for (const auto& branch : branches) {
        std::vector<double> xs;
        std::vector<double> ys;
        xs.reserve(branch.size());
        ys.reserve(branch.size());
        for (const auto& point : branch) {
            xs.push_back(point.x);
            ys.push_back(point.y);
        }
        out.x.push_back(std::move(xs));
        out.y.push_back(std::move(ys));
    }
    return out;
}

std::vector<PyImagePoint> binary_images_to_python(
    double separation,
    double mass_ratio,
    double source_x,
    double source_y)
{
    const lcbinint::magnification::PointSourceMagnifier magnifier;
    const auto images = magnifier.binary_images(
        separation, mass_ratio, {source_x, source_y});
    std::vector<PyImagePoint> out;
    out.reserve(images.size());
    for (const auto& image : images) {
        const double j = image.jacobian_determinant;
        PyImagePoint point;
        point.x = image.position.x;
        point.y = image.position.y;
        point.jacobian_determinant = j;
        point.magnification = 1.0 / std::abs(j);
        point.parity = j >= 0.0 ? 1 : -1;
        out.push_back(point);
    }
    return out;
}

struct GeometryRequest {
    std::optional<double> time;
    int n_points = 0;
    lcbi_params params;
};

GeometryRequest parse_geometry_request(
    const lcbinint::lc::LightCurve& lc,
    const py::args& args,
    const py::kwargs& kw)
{
    if (args.size() > 2) {
        throw py::type_error("expected at most time and params positional arguments");
    }

    std::optional<double> time;
    py::dict params_dict;
    if (kw) {
        params_dict = py::dict(kw);
    }

    if (args.size() >= 1) {
        py::object first = py::reinterpret_borrow<py::object>(args[0]);
        if (py::isinstance<py::dict>(first)) {
            params_dict = py::dict(first);
        } else if (!first.is_none()) {
            time = first.cast<double>();
        }
    }
    if (args.size() == 2) {
        py::object second = py::reinterpret_borrow<py::object>(args[1]);
        if (!second.is_none()) {
            params_dict = py::dict(second);
        }
    }

    GeometryRequest request;
    request.time = time;
    if (params_dict.contains("n_points")) {
        request.n_points = params_dict["n_points"].cast<int>();
        params_dict.attr("pop")("n_points");
    }
    request.params = lc.apply_coords(params_from_dict(params_dict));
    return request;
}

double effective_binary_separation(
    const lcbinint::lc::LightCurve& lc,
    const GeometryRequest& request)
{
    if (lc.orbital_motion() == LCBI_ORBIT_STATIC) {
        return request.params.sep;
    }
    if (!request.time.has_value()) {
        throw std::runtime_error("time is required when orbital motion is enabled");
    }
    const lcbinint::model::LensParameters lp =
        lcbinint::model::from_c_params(request.params);
    return lcbinint::model::orbital_state(lp, *request.time).separation;
}

double effective_binary_mass_ratio(
    const lcbinint::lc::LightCurve& lc,
    const lcbi_params& params)
{
    if (lc.options().vbm_compatible != 0 && params.q != 0.0) {
        return 1.0 / params.q;
    }
    return params.q;
}

lcbinint::model::TripleLensGeometry effective_triple_geometry(
    const lcbinint::lc::LightCurve& lc,
    const lcbi_params& params)
{
    if (params.orbital_motion_mode != LCBI_ORBIT_STATIC) {
        throw std::runtime_error("triple-lens caustics with orbital motion are not supported");
    }
    if (lc.options().vbm_compatible != 0) {
        return lcbinint::model::make_triple_lens_geometry_vbm(
            params.sep, params.q, params.sep2, params.ang, params.q2);
    }
    return lcbinint::model::make_triple_lens_geometry(
        params.sep, params.q, params.q2, params.sep2, params.ang);
}

PyGeometryBranches geometry_branches(
    const lcbinint::lc::LightCurve& lc,
    const GeometryRequest& request,
    bool critical_curves)
{
    auto settings = finite_source_settings_from(request.params, lc.options());
    if (request.n_points > 0) {
        settings.caustic_bins = request.n_points;
    }
    const lcbinint::magnification::FiniteSourceMagnifier magnifier(settings);
    if (request.params.q2 > 0.0) {
        const auto geometry = effective_triple_geometry(lc, request.params);
        return branches_to_python(critical_curves
            ? magnifier.triple_critical_curve_branches(geometry)
            : magnifier.triple_caustic_branches(geometry));
    }

    const double separation = effective_binary_separation(lc, request);
    const double mass_ratio = effective_binary_mass_ratio(lc, request.params);
    return branches_to_python(critical_curves
        ? magnifier.binary_critical_curve_branches(separation, mass_ratio)
        : magnifier.binary_caustic_branches(separation, mass_ratio));
}

lcbinint::SourcePosition lens_frame_source_position(
    const lcbinint::lc::LightCurve& lc,
    const lcbi_params& params,
    double time)
{
    const lcbi_params resolved_params = lc.apply_coords(params);
    const lcbinint::model::LensParameters lp = lcbinint::model::from_c_params(resolved_params);
    const lcbinint::model::Trajectory traj(lp);
    const bool vbm = lc.options().vbm_compatible != 0;
    const bool parallax_enabled = lc.model().parallax &&
        (resolved_params.piEN != 0.0 || resolved_params.piEE != 0.0);
    lcbinint::SourcePosition source =
        traj.source_position(
            time, vbm, lc.model().xallarap, parallax_enabled,
            lc.site() ? lc.site().get() : nullptr);

    if (params.orbital_motion_mode != LCBI_ORBIT_STATIC) {
        const auto orbit = lcbinint::model::orbital_state(lp, time);
        if (vbm) {
            const double costheta = std::cos(params.theta);
            const double sintheta = std::sin(params.theta);
            double tau = 0.0;
            double beta = 0.0;
            if (!parallax_enabled) {
                tau = (time - params.t0) / params.tE;
                beta = params.umin;
            } else {
                tau = source.x * costheta + source.y * sintheta;
                beta = -source.x * sintheta + source.y * costheta;
            }
            source = {
                tau * std::cos(orbit.angle) - beta * std::sin(orbit.angle),
                beta * std::cos(orbit.angle) + tau * std::sin(orbit.angle),
            };
        } else {
            source = lcbinint::model::rotate_source_to_orbital_frame(
                source, orbit.angle - params.theta);
        }
    }
    return source;
}

py::dict triple_algebraic_gradient(const lcbinint::lc::LightCurve& lc,const TimesArray& times,
    const lcbi_params& input,double atol,double rtol, AlgebraicCurveArrays* compact = nullptr) {
    namespace kernel=lcbinint::algebraic_boundary::triple;
    const auto params=lc.apply_coords(input);
    if(lc.model().parallax || lc.model().xallarap!=LCBI_XALLARAP_NONE ||
       params.orbital_motion_mode!=LCBI_ORBIT_STATIC || params.rho<0)
        throw std::invalid_argument("triple algebraic gradients require a static nonnegative-radius single source");
    const auto geometry=effective_triple_geometry(lc,params);
    const double limb=lc.ld_c()!=0?lc.ld_c():params.limb_darkening_c;
    if(lc.ld_d()!=0 || params.limb_darkening_d!=0)
        throw std::invalid_argument("triple algebraic supports uniform and linear limb darkening only");
    const auto tv=times_from_array(times);const bool vbm=lc.options().vbm_compatible!=0;
    std::vector<double> mu,errors,gradients,local,point,sx,sy;
    std::vector<int> vc,complete,valid,nodes,methods,centers;
    std::vector<std::string> stops,names;
    auto finite_settings=finite_source_settings_from(params,lc.options());
    finite_settings.limb_darkening_c=limb;
    auto& magnifier=cached_binding_finite_source_magnifier(finite_settings);
    lcbinint::magnification::PointSourceMagnifier point_solver;
    {
        py::gil_scoped_release release;
        for(std::size_t i=0;i<tv.size();++i) {
            const double time=tv[i];
            const double tau=(time-params.t0)/params.tE,c=std::cos(params.theta),s=std::sin(params.theta);
            const kernel::Complex source=vbm?kernel::Complex(tau*c-params.umin*s,tau*s+params.umin*c):
                kernel::Complex(tau*c+params.umin*s,params.umin*c-tau*s);
            const auto routed=magnifier.algebraic_boundary_triple_jacobian(
                geometry,{source.real(),source.imag()},params.rho,{atol,rtol},&point_solver);
            const auto& result=routed.value;
            const auto& physical=routed.gradient;
            const auto lens=kernel::lens_parameter_pullback(physical,params.sep,params.q,params.q2,params.sep2,params.ang,vbm);
            const double gx=physical[0],gy=physical[1],beta=params.umin;
            const double gt0=-gx*c/params.tE+(vbm?-gy*s:gy*s)/params.tE;
            const double gu0=vbm?-gx*s+gy*c:gx*s+gy*c;
            const double gtE=-tau*gx*c/params.tE+(vbm?-tau*gy*s:tau*gy*s)/params.tE;
            const double ga=vbm?gx*(-tau*s-beta*c)+gy*(tau*c-beta*s):
                gx*(-tau*s+beta*c)+gy*(-beta*s-tau*c);
            const std::array<double,10> row{gt0,gu0,gtE,ga,physical[2],lens[0],lens[1],lens[2],lens[3],lens[4]};
            if (compact) {
                const bool support = result.integral_support_certified;
                compact->value(i, result.magnification, result.converged, result.converged,
                    support, support, support, result.decision.method ==
                    lcbinint::magnification::FiniteSourceMethod::algebraic_boundary);
                compact->gradient(i, row, routed.gradient_valid);
                continue;
            }
            mu.push_back(result.magnification);errors.push_back(result.error_estimate);
            vc.push_back(result.converged);complete.push_back(result.integral_support_certified);
            valid.push_back(routed.gradient_valid);nodes.push_back(result.decision.estimated_evaluations);methods.push_back(int(result.decision.method));
            stops.push_back(result.diagnostic_stop);point.push_back(routed.point_magnification);centers.push_back(result.center_image_count);
            names.emplace_back(lcbinint::magnification::finite_source_method_name(result.decision.method));
            sx.push_back(source.real());sy.push_back(source.imag());
            gradients.insert(gradients.end(),row.begin(),row.end());local.insert(local.end(),physical.begin(),physical.end());
        }
    }
    py::dict output;
    if (compact) return compact->result();
    output["mu"]=vec_to_numpy(std::move(mu));output["error_estimate"]=vec_to_numpy(std::move(errors));
    output["value_converged"]=vec_to_numpy(vc);output["fully_converged"]=vec_to_numpy(vc);
    output["support_certified"]=vec_to_numpy(complete);output["seed_support_proven"]=vec_to_numpy(complete);
    output["frontier_discovery_completed"]=vec_to_numpy(complete);
    output["gradient_valid"]=vec_to_numpy(std::move(valid));output["gradients"]=vec_to_numpy(std::move(gradients));
    output["gradient_parameters"]=std::vector<std::string>{"t0","u0","tE","alpha","rho","q","s","q2","sep2","ang"};
    output["local_gradients"]=vec_to_numpy(std::move(local));output["point_source_magnification"]=vec_to_numpy(std::move(point));
    output["source_x"]=vec_to_numpy(std::move(sx));output["source_y"]=vec_to_numpy(std::move(sy));
    output["node_evaluations"]=vec_to_numpy(std::move(nodes));output["finite_source_method"]=vec_to_numpy(std::move(methods));
    output["center_image_count"]=vec_to_numpy(std::move(centers));output["augmented_seed_count"]=std::vector<int>(tv.size(),0);
    output["stop"]=stops;output["finite_source_method_name"]=names;
    return output;
}

	} // namespace

void register_lc_submodule(py::module_& parent)
{
	// Keep the complete LightCurve API, but expose it directly as lcbinint.*.
	py::module_ lc = parent;

    py::class_<lcbinint::magnification::PointSourceSafetyDiagnostic>(
        lc, "PointSourceSafetyDiagnostic")
        .def_readonly("magnification",
            &lcbinint::magnification::PointSourceSafetyDiagnostic::magnification)
        .def_readonly("image_count",
            &lcbinint::magnification::PointSourceSafetyDiagnostic::image_count)
        .def_readonly("quadrupole_indicator",
            &lcbinint::magnification::PointSourceSafetyDiagnostic::quadrupole_indicator)
        .def_readonly("cusp_indicator",
            &lcbinint::magnification::PointSourceSafetyDiagnostic::cusp_indicator)
        .def_readonly("ghost_indicator",
            &lcbinint::magnification::PointSourceSafetyDiagnostic::ghost_indicator)
        .def_readonly("ghost_count",
            &lcbinint::magnification::PointSourceSafetyDiagnostic::ghost_count);

    // --- Enums ---
    py::enum_<lcbi_orbital_motion_mode>(lc, "OrbitalMotionMode")
        .value("STATIC",   LCBI_ORBIT_STATIC)
        .value("CIRCULAR", LCBI_ORBIT_CIRCULAR)
        .value("KEPLER",   LCBI_ORBIT_KEPLER)
        .export_values();

    py::enum_<lcbi_xallarap_param_type>(lc, "XallarapParamType")
        .value("NONE",              LCBI_XALLARAP_NONE)
        .value("ORBITAL_ELEMENTS",  LCBI_XALLARAP_ORBITAL_ELEMENTS)
        .value("CIRCULAR_ELEMENTS", LCBI_XALLARAP_CIRCULAR_ELEMENTS)
        .value("CIRCULAR_VEL",      LCBI_XALLARAP_CIRCULAR_VEL)
        .value("KEPLER_VEL",        LCBI_XALLARAP_KEPLER_VEL)
        .export_values();

	// --- Options: lcbi_options exposed directly ---
	    py::class_<lcbi_options>(lc, "Options")
	        .def(py::init([](
	                std::string param_type,
	                std::string coordinates,
	                py::object source_bins,
	                py::object nbin,
	                int    caustic_bins,
	                double grid_ratio,
	                int    mode,
	                py::object inverse_ray_grid,
	                double adaptive_hex_threshold,
	                double hex_tol,
	                double point_source_threshold,
	                double hexadecapole_threshold,
	                int    polar_source_bins,
	                py::object polar_nbin,
	                double polar_grid_ratio,
	                lcbi_xallarap_param_type xallarap_param_type,
	                int    parallax_mode,
	                int    max_source_bins,
	                double finite_source_tol,
	                double finite_source_reltol,
	                double tol,
	                double reltol) {
	            auto o = lcbi_default_options();
	            apply_param_type(o, coordinates.empty() ? param_type : coordinates);
	            if (!nbin.is_none()) {
	                apply_nbin(o, nbin);
	            } else if (!source_bins.is_none()) {
	                apply_nbin(o, source_bins);
	            } else {
	                o.automatic_source_bins = 1;
	            }
	            o.caustic_bins           = caustic_bins;
	            o.grid_ratio             = grid_ratio;
	            o.mode                   = mode;
	            if (!inverse_ray_grid.is_none()) {
	                if (py::isinstance<py::str>(inverse_ray_grid)) {
	                    apply_inverse_ray_grid(o, inverse_ray_grid.cast<std::string>());
	                } else {
	                    o.mode = inverse_ray_grid.cast<int>();
	                }
	            }
	            o.adaptive_hex_threshold = hex_tol >= 0.0 ? hex_tol : adaptive_hex_threshold;
	            o.point_source_threshold = point_source_threshold;
	            o.hexadecapole_threshold = hexadecapole_threshold;
	            o.polar_source_bins      = polar_source_bins;
	            if (!polar_nbin.is_none()) {
	                o.polar_source_bins = polar_nbin.cast<int>();
	            }
	            o.polar_grid_ratio       = polar_grid_ratio;
	            o.xallarap_param_type    = xallarap_param_type;
	            o.parallax_mode          = parallax_mode;
	            o.max_source_bins        = max_source_bins;
	            o.finite_source_tol      = finite_source_tol;
	            o.finite_source_reltol   = finite_source_reltol;
	            if (tol > 0.0) {
	                o.finite_source_tol = tol;
	            }
	            if (reltol > 0.0) {
	                o.finite_source_reltol = reltol;
	            }
	            return o;
	        }),
	            py::arg("param_type")             = "vbm",
	            py::arg("coordinates")            = "",
	            py::arg("source_bins")            = py::none(),
	            py::arg("nbin")                   = py::none(),
	            py::arg("caustic_bins")           = lcbi_default_options().caustic_bins,
	            py::arg("grid_ratio")             = lcbi_default_options().grid_ratio,
	            py::arg("mode")                   = lcbi_default_options().mode,
	            py::arg("inverse_ray_grid")       = py::none(),
	            py::arg("adaptive_hex_threshold") = lcbi_default_options().adaptive_hex_threshold,
	            py::arg("hex_tol")                = -1.0,
	            py::arg("point_source_threshold") = lcbi_default_options().point_source_threshold,
	            py::arg("hexadecapole_threshold") = lcbi_default_options().hexadecapole_threshold,
	            py::arg("polar_source_bins")      = 0,
	            py::arg("polar_nbin")             = py::none(),
	            py::arg("polar_grid_ratio")       = 0.0,
	            py::arg("xallarap_param_type")    = LCBI_XALLARAP_NONE,
	            py::arg("parallax_mode")          = 0,
	            py::arg("max_source_bins")        = lcbi_default_options().max_source_bins,
	            py::arg("finite_source_tol")      = lcbi_default_options().finite_source_tol,
	            py::arg("finite_source_reltol")   = lcbi_default_options().finite_source_reltol,
	            py::arg("tol")                    = 0.0,
	            py::arg("reltol")                 = 0.0)
	        .def_property("source_bins",
	            [](const lcbi_options& o) { return o.source_bins; },
	            [](lcbi_options& o, int value) { apply_nbin(o, py::int_(value)); })
	        .def_property("nbin",
	            [](const lcbi_options& o) -> py::object {
	                if (o.automatic_source_bins != 0) return py::str("auto");
	                return py::int_(o.source_bins);
	            },
	            [](lcbi_options& o, py::object value) { apply_nbin(o, value); })
	        .def_readwrite("caustic_bins",           &lcbi_options::caustic_bins)
	        .def_readwrite("grid_ratio",             &lcbi_options::grid_ratio)
	        .def_readwrite("mode",                   &lcbi_options::mode)
	        .def_property("_mode",
	            [](const lcbi_options& o) { return o.mode; },
	            [](lcbi_options& o, int value) { o.mode = value; })
        .def_property("param_type",
            [](const lcbi_options& o) -> std::string {
                if (o.vbm_compatible != 0 && o.center_of_mass == 0) return "vbm";
                if (o.vbm_compatible != 0 && o.center_of_mass != 0) return "vbm_center_of_mass";
                if (o.vbm_compatible == 0 && o.center_of_mass != 0) return "center_of_mass";
                return "lcbinint";
	            },
	            [](lcbi_options& o, const std::string& pt) { apply_param_type(o, pt); })
	        .def_property("coordinates",
	            [](const lcbi_options& o) -> std::string {
	                if (o.vbm_compatible != 0 && o.center_of_mass == 0) return "vbm";
	                if (o.vbm_compatible != 0 && o.center_of_mass != 0) return "vbm_center_of_mass";
	                if (o.vbm_compatible == 0 && o.center_of_mass != 0) return "center_of_mass";
	                return "lcbinint";
	            },
	            [](lcbi_options& o, const std::string& pt) { apply_param_type(o, pt); })
	        .def_property("inverse_ray_grid",
	            [](const lcbi_options& o) { return inverse_ray_grid_from_mode(o.mode); },
	            [](lcbi_options& o, const std::string& grid) { apply_inverse_ray_grid(o, grid); })
	        .def_readwrite("adaptive_hex_threshold", &lcbi_options::adaptive_hex_threshold)
	        .def_property("hex_tol",
	            [](const lcbi_options& o) { return o.adaptive_hex_threshold; },
	            [](lcbi_options& o, double value) { o.adaptive_hex_threshold = value; })
	        .def_readwrite("point_source_threshold", &lcbi_options::point_source_threshold)
	        .def_readwrite("hexadecapole_threshold", &lcbi_options::hexadecapole_threshold)
	        .def_property("polar_source_bins",
	            [](const lcbi_options& o) -> py::object {
	                if (o.polar_source_bins <= 0) return py::none();
	                return py::int_(o.polar_source_bins);
	            },
	            [](lcbi_options& o, py::object value) {
	                o.polar_source_bins = value.is_none() ? 0 : value.cast<int>();
	            })
	        .def_property("polar_nbin",
	            [](const lcbi_options& o) -> py::object {
	                if (o.polar_source_bins <= 0) return py::none();
	                return py::int_(o.polar_source_bins);
	            },
	            [](lcbi_options& o, py::object value) {
	                o.polar_source_bins = value.is_none() ? 0 : value.cast<int>();
	            })
	        .def_property("polar_grid_ratio",
	            [](const lcbi_options& o) -> py::object {
	                if (o.polar_grid_ratio <= 0.0) return py::none();
	                return py::float_(o.polar_grid_ratio);
	            },
	            [](lcbi_options& o, py::object value) {
	                o.polar_grid_ratio = value.is_none() ? 0.0 : value.cast<double>();
	            })
	        .def_readwrite("parallax_mode",          &lcbi_options::parallax_mode)
	        .def_readwrite("xallarap_param_type",    &lcbi_options::xallarap_param_type)
	        .def_readwrite("max_source_bins",        &lcbi_options::max_source_bins)
	        .def_readwrite("finite_source_tol",      &lcbi_options::finite_source_tol)
	        .def_readwrite("finite_source_reltol",   &lcbi_options::finite_source_reltol)
	        .def_property("tol",
	            [](const lcbi_options& o) { return o.finite_source_tol; },
	            [](lcbi_options& o, double value) { o.finite_source_tol = value; })
	        .def_property("reltol",
	            [](const lcbi_options& o) { return o.finite_source_reltol; },
	            [](lcbi_options& o, double value) { o.finite_source_reltol = value; })
        .def("__repr__", [](const lcbi_options& o) {
            std::string pt;
            if (o.vbm_compatible != 0 && o.center_of_mass == 0) pt = "vbm";
            else if (o.vbm_compatible != 0)                       pt = "vbm_center_of_mass";
            else if (o.center_of_mass != 0)                       pt = "center_of_mass";
            else                                                   pt = "lcbinint";
            const std::string bins = o.automatic_source_bins != 0
                ? "'auto'" : std::to_string(o.source_bins);
            return "<lc.Options param_type='" + pt + "' nbin=" + bins + ">";
        });

    // --- LimbDarkening ---
    // Limb darkening profile: I(μ) = 1 - c*(1-μ) - d*(1-√μ)
    // c=0, d=0 → uniform disk (point source limit).
    py::class_<PyLimbDarkening>(lc, "LimbDarkening")
        .def(py::init<double, double>(), py::arg("c") = 0.0, py::arg("d") = 0.0)
        .def_readwrite("c", &PyLimbDarkening::c)
        .def_readwrite("d", &PyLimbDarkening::d)
        .def_static("none", []() { return PyLimbDarkening{}; },
            "Uniform source profile.")
        .def_static("linear",      [](double u) { return PyLimbDarkening{u, 0.0}; },
            py::arg("u"),
            "Linear profile: I(μ) = 1 - u*(1-μ).  c=u, d=0.")
        .def_static("square_root", [](double c, double d) { return PyLimbDarkening{c, d}; },
            py::arg("c"), py::arg("d"),
            "Square-root profile: I(μ) = 1 - c*(1-μ) - d*(1-√μ).")
        .def("__repr__", [](const PyLimbDarkening& ld) {
            return "<lc.LimbDarkening c=" + std::to_string(ld.c)
                + " d=" + std::to_string(ld.d) + ">";
        });

	    py::class_<PyLightCurveInfo>(lc, "LightCurveInfo")
	        .def_readonly("times", &PyLightCurveInfo::times)
	        .def_readonly("magnifications", &PyLightCurveInfo::magnifications)
        .def_readonly("point_source_magnifications", &PyLightCurveInfo::point_source_magnifications)
        .def_readonly("finite_source_magnifications", &PyLightCurveInfo::finite_source_magnifications)
        .def_readonly("source_x", &PyLightCurveInfo::source_x)
        .def_readonly("source_y", &PyLightCurveInfo::source_y)
        .def_readonly("image_counts", &PyLightCurveInfo::image_counts)
        .def_readonly("finite_source_methods", &PyLightCurveInfo::finite_source_methods)
        .def_readonly("finite_source_method_names", &PyLightCurveInfo::finite_source_method_names)
        .def_readonly("finite_source_error_estimates", &PyLightCurveInfo::finite_source_error_estimates)
        .def_readonly("finite_source_refinement_levels", &PyLightCurveInfo::finite_source_refinement_levels)
        .def_readonly("finite_source_converged", &PyLightCurveInfo::finite_source_converged)
        .def_readonly("statuses", &PyLightCurveInfo::statuses)
        .def_readonly("root_candidate_counts", &PyLightCurveInfo::root_candidate_counts)
        .def_readonly("root_duplicate_counts", &PyLightCurveInfo::root_duplicate_counts)
        .def_readonly("root_polish_failure_counts", &PyLightCurveInfo::root_polish_failure_counts)
        .def_readonly("root_used_warm_start", &PyLightCurveInfo::root_used_warm_start)
        .def_readonly("root_used_cold_retry", &PyLightCurveInfo::root_used_cold_retry)
        .def_readonly("root_used_high_precision", &PyLightCurveInfo::root_used_high_precision)
        .def_readonly("root_needs_high_precision", &PyLightCurveInfo::root_needs_high_precision)
        .def_readonly("root_max_residuals", &PyLightCurveInfo::root_max_residuals)
        .def_readonly("point_source_quadrupole_indicators",
            &PyLightCurveInfo::point_source_quadrupole_indicators)
        .def_readonly("point_source_cusp_indicators",
            &PyLightCurveInfo::point_source_cusp_indicators)
        .def_readonly("point_source_ghost_indicators",
            &PyLightCurveInfo::point_source_ghost_indicators)
        .def_readonly("point_source_planetary_distances2",
            &PyLightCurveInfo::point_source_planetary_distances2)
        .def_readonly("point_source_safety_tolerances",
            &PyLightCurveInfo::point_source_safety_tolerances)
        .def_readonly("point_source_ghost_counts",
            &PyLightCurveInfo::point_source_ghost_counts)
        .def_readonly("point_source_safety_flags",
            &PyLightCurveInfo::point_source_safety_flags)
        .def_readonly("separations", &PyLightCurveInfo::separations)
        .def_readonly("mass_ratios", &PyLightCurveInfo::mass_ratios)
        .def_readonly("caustic_distances", &PyLightCurveInfo::caustic_distances)
	        .def_readonly("all_converged", &PyLightCurveInfo::all_converged)
	        .def_readonly("unconverged_indices", &PyLightCurveInfo::unconverged_indices);

	    py::class_<PySourceTrajectory>(lc, "SourceTrajectory")
	        .def_readonly("times", &PySourceTrajectory::times)
	        .def_readonly("x", &PySourceTrajectory::x)
	        .def_readonly("y", &PySourceTrajectory::y)
	        .def("__getitem__", [](const PySourceTrajectory& t, const std::string& key) -> py::object {
	            if (key == "times") return py::cast(t.times);
	            if (key == "x") return py::cast(t.x);
	            if (key == "y") return py::cast(t.y);
	            throw py::key_error("SourceTrajectory: unknown key '" + key + "'");
	        });

    py::class_<PyBinarySourceComponent>(lc, "BinarySourceComponent")
        .def_readonly("magnification", &PyBinarySourceComponent::magnification)
        .def_readonly("trajectory", &PyBinarySourceComponent::trajectory);

    py::class_<PyBinarySourceComponents>(lc, "BinarySourceComponents")
        .def_readonly("source1", &PyBinarySourceComponents::source1)
        .def_readonly("source2", &PyBinarySourceComponents::source2)
        .def_readonly("total", &PyBinarySourceComponents::total)
        .def_readonly("flux_ratio", &PyBinarySourceComponents::flux_ratio);

    py::class_<PyFiniteSourceGeometry>(lc, "FiniteSourceGeometry")
        .def_readonly("separation", &PyFiniteSourceGeometry::separation)
        .def_readonly("mass_ratio", &PyFiniteSourceGeometry::mass_ratio)
        .def_readonly("source_x", &PyFiniteSourceGeometry::source_x)
        .def_readonly("source_y", &PyFiniteSourceGeometry::source_y)
        .def_readonly("source_radius", &PyFiniteSourceGeometry::source_radius)
        .def_readonly("limb_darkening_c", &PyFiniteSourceGeometry::limb_darkening_c)
        .def_readonly("limb_darkening_d", &PyFiniteSourceGeometry::limb_darkening_d)
        .def_readonly("absolute_tolerance", &PyFiniteSourceGeometry::absolute_tolerance)
        .def_readonly("relative_tolerance", &PyFiniteSourceGeometry::relative_tolerance);

	    py::class_<PyGeometryBranches>(lc, "GeometryBranches")
	        .def_readonly("x", &PyGeometryBranches::x)
	        .def_readonly("y", &PyGeometryBranches::y)
	        .def("__getitem__", [](const PyGeometryBranches& b, const std::string& key) -> py::object {
	            if (key == "x") return py::cast(b.x);
	            if (key == "y") return py::cast(b.y);
	            throw py::key_error("GeometryBranches: unknown key '" + key + "'");
	        });

	    py::class_<PyImagePoint>(lc, "ImagePoint")
	        .def_readonly("x", &PyImagePoint::x)
	        .def_readonly("y", &PyImagePoint::y)
	        .def_readonly("jacobian_determinant", &PyImagePoint::jacobian_determinant)
	        .def_readonly("magnification", &PyImagePoint::magnification)
	        .def_readonly("parity", &PyImagePoint::parity)
	        .def("__getitem__", [](const PyImagePoint& p, const std::string& key) -> py::object {
	            if (key == "x") return py::float_(p.x);
	            if (key == "y") return py::float_(p.y);
	            if (key == "jacobian_determinant") return py::float_(p.jacobian_determinant);
	            if (key == "magnification") return py::float_(p.magnification);
	            if (key == "parity") return py::int_(p.parity);
	            throw py::key_error("ImagePoint: unknown key '" + key + "'");
	        })
	        .def("__repr__", [](const PyImagePoint& p) {
	            return "<lc.ImagePoint x=" + std::to_string(p.x)
	                + " y=" + std::to_string(p.y)
	                + " magnification=" + std::to_string(p.magnification)
	                + " parity=" + std::to_string(p.parity) + ">";
	        });

	    // --- Parameters: lcbi_params exposed directly ---
	    py::class_<lcbi_params>(lc, "Parameters")
	        .def(py::init([]() { return lcbi_default_params(); }))
	        .def(py::init([](py::kwargs kw) {
	            return params_from_dict(py::dict(kw));
	        }))
	        .def(py::init([](
	                double t0, double tE, double u0, double alpha,
                double s, double q, double rho,
                double piEN, double piEE,
                double q2, double sep2, double ang,
                double g1, double g2, double g3,
                double lom_szs, double lom_ar) {
            auto p = lcbi_default_params();
            p.t0 = t0; p.tE = tE; p.umin = u0; p.theta = alpha;
            p.sep = s; p.q = q; p.rho = rho;
            p.piEN = piEN; p.piEE = piEE;
            p.q2 = q2; p.sep2 = sep2; p.ang = ang;
            p.g1 = g1; p.g2 = g2; p.g3 = g3;
            p.lom_szs = lom_szs; p.lom_ar = lom_ar;
            return p;
        }),
            py::arg("t0")    = 0.0,  py::arg("tE")    = 1.0,
            py::arg("u0")    = 0.0,  py::arg("alpha")  = 0.0,
            py::arg("s")     = 1.0,  py::arg("q")      = 1.0,
            py::arg("rho")   = 0.0,
            py::arg("piEN")  = 0.0,  py::arg("piEE")   = 0.0,
            py::arg("q2")    = 0.0,  py::arg("sep2")   = 0.0, py::arg("ang")    = 0.0,
            py::arg("g1")    = 0.0,  py::arg("g2")     = 0.0, py::arg("g3")     = 0.0,
            py::arg("lom_szs") = 0.0, py::arg("lom_ar") = 1.0)
        .def_property("t0",    [](const lcbi_params& p){ return p.t0; },    [](lcbi_params& p, double v){ p.t0 = v; })
        .def_property("tE",    [](const lcbi_params& p){ return p.tE; },    [](lcbi_params& p, double v){ p.tE = v; })
	        .def_property("u0",    [](const lcbi_params& p){ return p.umin; },  [](lcbi_params& p, double v){ p.umin = v; })
	        .def_property("alpha", [](const lcbi_params& p){ return p.theta; }, [](lcbi_params& p, double v){ p.theta = v; })
	        .def_property("s",     [](const lcbi_params& p){ return p.sep; },   [](lcbi_params& p, double v){ p.sep = v; })
	        .def_property("umin",  [](const lcbi_params& p){ return p.umin; },  [](lcbi_params& p, double v){ p.umin = v; })
	        .def_property("theta", [](const lcbi_params& p){ return p.theta; }, [](lcbi_params& p, double v){ p.theta = v; })
	        .def_property("sep",   [](const lcbi_params& p){ return p.sep; },   [](lcbi_params& p, double v){ p.sep = v; })
        .def_readwrite("q",    &lcbi_params::q)
        .def_readwrite("rho",  &lcbi_params::rho)
        .def_readwrite("q2",   &lcbi_params::q2)
        .def_readwrite("sep2", &lcbi_params::sep2)
        .def_readwrite("ang",  &lcbi_params::ang)
        .def_readwrite("piEN",    &lcbi_params::piEN)
        .def_readwrite("piEE",    &lcbi_params::piEE)
        .def_readwrite("ra",      &lcbi_params::ra)
        .def_readwrite("dec",     &lcbi_params::dec)
        .def_readwrite("tfix",    &lcbi_params::tfix)
        .def_readwrite("obs_lat", &lcbi_params::obs_lat)
        .def_readwrite("obs_lon", &lcbi_params::obs_lon)
        .def_readwrite("orbital_motion_mode", &lcbi_params::orbital_motion_mode)
        .def_readwrite("g1",      &lcbi_params::g1)
        .def_readwrite("g2",      &lcbi_params::g2)
        .def_readwrite("g3",      &lcbi_params::g3)
        .def_readwrite("lom_szs", &lcbi_params::lom_szs)
        .def_readwrite("lom_ar",  &lcbi_params::lom_ar)
        .def_readwrite("v_sep",   &lcbi_params::v_sep)
        .def_readwrite("xi_1",      &lcbi_params::xi_1)
        .def_readwrite("xi_2",      &lcbi_params::xi_2)
        .def_readwrite("omega_xa",  &lcbi_params::omega_xa)
        .def_readwrite("inc_xa",    &lcbi_params::inc_xa)
        .def_readwrite("phi_xa",    &lcbi_params::phi_xa)
        .def_readwrite("limb_darkening_c", &lcbi_params::limb_darkening_c)
        .def_readwrite("limb_darkening_d", &lcbi_params::limb_darkening_d)
        .def("__repr__", [](const lcbi_params& p) {
            return "<lc.Parameters t0=" + std::to_string(p.t0)
                + " tE=" + std::to_string(p.tE)
                + " u0=" + std::to_string(p.umin)
                + " s=" + std::to_string(p.sep)
                + " q=" + std::to_string(p.q) + ">";
        });

    // --- Model ---
    using LC       = lcbinint::lc::LightCurve;
    using Model     = lcbinint::lc::Model;
    using LKind    = lcbinint::lc::LensKind;
    using SKind    = lcbinint::lc::SourceKind;
    using SkyCoord = lcbinint::obs::SkyCoord;
    using Site     = lcbinint::obs::Site;

    // Parse lens string.
    auto parse_lens = [](const std::string& s) -> LKind {
        if (s == "binary" || s.empty()) return LKind::binary;
        if (s == "triple")              return LKind::triple;
        throw std::invalid_argument("lens must be 'binary' or 'triple'");
    };

    // Parse "binary"/"single" source string.
    auto parse_source = [](const std::string& s) -> SKind {
        if (s == "single" || s.empty()) return SKind::single;
        if (s == "binary" || s == "binary_source") return SKind::binary;
        throw std::invalid_argument("source must be 'single' or 'binary'");
    };

    // Parse orbital motion mode string.
    auto parse_orbital = [](const std::string& s) -> lcbi_orbital_motion_mode {
        if (s == "static"  || s.empty()) return LCBI_ORBIT_STATIC;
        if (s == "circular")             return LCBI_ORBIT_CIRCULAR;
        if (s == "kepler")               return LCBI_ORBIT_KEPLER;
        throw std::invalid_argument("orbital_motion must be 'static', 'circular', or 'kepler'");
    };

    // Parse xallarap mode string.
    auto parse_xallarap = [](const std::string& s) -> lcbi_xallarap_param_type {
        if (s.empty() || s == "none")                        return LCBI_XALLARAP_NONE;
        if (s == "orbital_elements" || s == "kepler")        return LCBI_XALLARAP_ORBITAL_ELEMENTS;
        if (s == "circular_elements" || s == "circular")     return LCBI_XALLARAP_CIRCULAR_ELEMENTS;
        if (s == "circular_velocity" || s == "circular_vel") return LCBI_XALLARAP_CIRCULAR_VEL;
        if (s == "kepler_velocity"   || s == "kepler_vel")   return LCBI_XALLARAP_KEPLER_VEL;
        throw std::invalid_argument(
            "xallarap must be 'none', 'orbital_elements', 'circular_elements', "
            "'circular_velocity', or 'kepler_velocity'");
    };

    auto parse_source_orbit_coordinates = [](const std::string& s)
        -> lcbinint::lc::SourceOrbitCoordinates {
        using Coordinates = lcbinint::lc::SourceOrbitCoordinates;
        if (s.empty() || s == "none") return Coordinates::none;
        if (s == "xallarap" || s == "xi") return Coordinates::xallarap;
        if (s == "trajectory_offset" || s == "offset")
            return Coordinates::trajectory_offset;
        throw std::invalid_argument(
            "source_orbit_coordinates must be 'xallarap' or 'trajectory_offset'");
    };

    py::class_<Model, std::shared_ptr<Model>>(lc, "Model",
        R"(Physical model configuration for a LightCurve.

Separates physics configuration from numerical
Options (source_bins, grid_ratio, etc.).

terrestrial=False by default. When it is enabled on a shared Model, only
LightCurves with a ground Site apply the terrestrial correction.)")
        .def(py::init([&](
                const std::string& source,
                const std::string& orbital_motion,
                const std::string& xallarap,
                const std::string& source_orbit_coordinates,
                bool               parallax,
                bool               terrestrial,
                py::object         sky,
                py::object         t_ref,
                const std::string& lens,
                bool               finite_source) {
            Model model;
            model.lens           = parse_lens(lens);
            model.source         = parse_source(source);
            model.finite_source  = finite_source;
            model.orbital_motion = parse_orbital(orbital_motion);
            model.xallarap       = parse_xallarap(xallarap);
            model.source_orbit_coordinates =
                parse_source_orbit_coordinates(source_orbit_coordinates);
            model.parallax       = parallax;
            model.terrestrial    = terrestrial;
            if (!sky.is_none())   model.sky  = sky.cast<std::shared_ptr<SkyCoord>>();
            if (!t_ref.is_none()) model.t_ref = t_ref.cast<double>();
            return model;
        }),
            py::arg("source")         = "single",
            py::arg("orbital_motion") = "static",
            py::arg("xallarap")       = "none",
            py::arg("source_orbit_coordinates") = "none",
            py::arg("parallax")       = false,
            py::arg("terrestrial")    = false,
            py::arg("sky")            = py::none(),
            py::arg("t_ref")          = py::none(),
            py::arg("lens")           = "binary",
            py::arg("finite_source")  = true)
        .def_property("lens",
            [](const Model& model) { return model.lens == LKind::triple ? "triple" : "binary"; },
            [&](Model& model, const std::string& s) { model.lens = parse_lens(s); })
        .def_property("source",
            [](const Model& model) { return model.source == SKind::binary ? "binary" : "single"; },
            [&](Model& model, const std::string& s) { model.source = parse_source(s); })
        .def_readwrite("finite_source", &Model::finite_source)
        .def_property("orbital_motion",
            [](const Model& model) -> std::string {
                if (model.orbital_motion == LCBI_ORBIT_CIRCULAR) return "circular";
                if (model.orbital_motion == LCBI_ORBIT_KEPLER)   return "kepler";
                return "static";
            },
            [&](Model& model, const std::string& s) { model.orbital_motion = parse_orbital(s); })
        .def_property("xallarap",
            [](const Model& model) -> std::string {
                switch (model.xallarap) {
                case LCBI_XALLARAP_ORBITAL_ELEMENTS:  return "orbital_elements";
                case LCBI_XALLARAP_CIRCULAR_ELEMENTS: return "circular_elements";
                case LCBI_XALLARAP_CIRCULAR_VEL:      return "circular_velocity";
                case LCBI_XALLARAP_KEPLER_VEL:        return "kepler_velocity";
                default:                               return "none";
                }
            },
            [&](Model& model, const std::string& s) { model.xallarap = parse_xallarap(s); })
        .def_property("source_orbit_coordinates",
            [](const Model& model) -> std::string {
                using Coordinates = lcbinint::lc::SourceOrbitCoordinates;
                switch (model.source_orbit_coordinates) {
                case Coordinates::xallarap: return "xallarap";
                case Coordinates::trajectory_offset: return "trajectory_offset";
                default: return "none";
                }
            },
            [&](Model& model, const std::string& s) {
                model.source_orbit_coordinates = parse_source_orbit_coordinates(s);
            })
        .def_readwrite("parallax",    &Model::parallax)
        .def_readwrite("terrestrial", &Model::terrestrial)
        .def_property("sky",
            [](const Model& model) -> py::object {
                if (!model.sky) return py::none();
                return py::cast(model.sky);
            },
            [](Model& model, py::object obj) {
                if (obj.is_none()) model.sky = nullptr;
                else model.sky = obj.cast<std::shared_ptr<SkyCoord>>();
            })
        .def_property("t_ref",
            [](const Model& model) -> py::object {
                if (!model.t_ref.has_value()) return py::none();
                return py::float_(*model.t_ref);
            },
            [](Model& model, py::object obj) {
                if (obj.is_none()) model.t_ref = std::nullopt;
                else model.t_ref = obj.cast<double>();
            })
        .def("__repr__", [](const Model& model) {
            std::string s = "<lc.Model";
            if (model.lens == LKind::triple) s += " lens=triple";
            if (model.parallax)    s += " parallax";
            if (model.terrestrial) s += " terrestrial";
            if (model.orbital_motion != LCBI_ORBIT_STATIC)
                s += model.orbital_motion == LCBI_ORBIT_CIRCULAR ? " orbital_motion=circular" : " orbital_motion=kepler";
            if (model.xallarap != LCBI_XALLARAP_NONE) {
                switch (model.xallarap) {
                case LCBI_XALLARAP_ORBITAL_ELEMENTS:  s += " xallarap=orbital_elements";  break;
                case LCBI_XALLARAP_CIRCULAR_ELEMENTS: s += " xallarap=circular_elements"; break;
                case LCBI_XALLARAP_CIRCULAR_VEL:      s += " xallarap=circular_velocity"; break;
                case LCBI_XALLARAP_KEPLER_VEL:        s += " xallarap=kepler_velocity";   break;
                default: break;
                }
            }
            if (model.source == SKind::binary) s += " source=binary";
            using Coordinates = lcbinint::lc::SourceOrbitCoordinates;
            if (model.source_orbit_coordinates == Coordinates::xallarap)
                s += " source_orbit_coordinates=xallarap";
            else if (model.source_orbit_coordinates == Coordinates::trajectory_offset)
                s += " source_orbit_coordinates=trajectory_offset";
            if (model.sky)  s += " sky=set";
            if (model.t_ref.has_value()) s += " t_ref=" + std::to_string(*model.t_ref);
            s += ">";
            return s;
        });

    // --- LightCurve ---
    // Optimized for magnification-only use: construct once, call many times.
    // Accepts params as: lcbi_params object, dict, or **kwargs.

    // Default options with vbm_compatible=1 (same as lc.Options() default).
    static const lcbi_options kDefaultOpts = []{ auto o = lcbi_default_options(); o.vbm_compatible = 1; return o; }();

    // Dispatch __call__ based on source kind.
    auto compute_dispatch = [](const LC& lc,
                                const TimesArray& times,
                                const lcbi_params& base_params,
                                py::dict extra) -> py::array_t<double> {
        if (lc.source_kind() == SKind::single) {
            return compute(lc, times, base_params);
        }
        const auto row = binary_source_parameter_row(extra, lc.model());
        const std::vector<double> tv = times_from_array(times);
        std::vector<double> mags;
        {
            py::gil_scoped_release release;
            mags = lc.magnification_binary(
                tv, row.primary, row.source_ratio, row.secondary);
        }
        return vec_to_numpy(std::move(mags));
    };

    auto binary_source_components = [](const LC& lc,
                                       const TimesArray& times,
                                       py::dict values) -> PyBinarySourceComponents {
        if (lc.source_kind() != SKind::binary) {
            throw std::invalid_argument(
                "binary_source_components requires LightCurve(source='binary')");
        }
        const auto row = binary_source_parameter_row(values, lc.model());
        const std::vector<double> tv = times_from_array(times);
        PyBinarySourceComponents result;
        result.flux_ratio = row.source_ratio;
        {
            py::gil_scoped_release release;
            result.source1.magnification = lc.magnification(tv, row.primary);
            result.source2.magnification = lc.magnification(tv, row.secondary);
        }
        result.total.resize(tv.size());
        const double denominator = 1.0 + row.source_ratio;
        for (std::size_t i = 0; i < tv.size(); ++i) {
            result.total[i] = (result.source1.magnification[i]
                + row.source_ratio * result.source2.magnification[i]) / denominator;
        }

        const auto primary = lc.apply_coords(row.primary);
        const auto secondary = lc.apply_coords(row.secondary);
        result.source1.trajectory.times = tv;
        result.source2.trajectory.times = tv;
        result.source1.trajectory.x.resize(tv.size());
        result.source1.trajectory.y.resize(tv.size());
        result.source2.trajectory.x.resize(tv.size());
        result.source2.trajectory.y.resize(tv.size());
        {
            py::gil_scoped_release release;
            for (std::size_t i = 0; i < tv.size(); ++i) {
                const auto source1 = lens_frame_source_position(lc, primary, tv[i]);
                const auto source2 = lens_frame_source_position(lc, secondary, tv[i]);
                result.source1.trajectory.x[i] = source1.x;
                result.source1.trajectory.y[i] = source1.y;
                result.source2.trajectory.x[i] = source2.x;
                result.source2.trajectory.y[i] = source2.y;
            }
        }
        return result;
    };

    py::class_<LC, std::shared_ptr<LC>>(lc, "LightCurve")
        // Constructor 1: explicit lc.Options + lc.Model objects
        .def(py::init([&](const lcbi_options& opts,
                           py::object model,
                           const PyLimbDarkening& ld,
                           py::object site) {
            auto model_ptr = model.is_none()
                ? std::make_shared<Model>()
                : model.cast<std::shared_ptr<Model>>();
            std::shared_ptr<Site> site_ptr;
            if (!site.is_none()) site_ptr = site.cast<std::shared_ptr<Site>>();
            return std::make_shared<LC>(
                opts, ld.c, ld.d, std::move(model_ptr), std::move(site_ptr));
        }),
            py::arg("options")        = kDefaultOpts,
            py::arg("model")          = py::none(),
            py::arg("limb_darkening") = PyLimbDarkening{}, py::arg("site") = py::none())
        // Constructor 2: kwargs directly (convenience, backward-compatible)
        .def(py::init([&](py::kwargs kw) {
            // Options supplies defaults; explicit keywords override them
            // independently of Python keyword insertion order.
            auto o = kw.contains("options")
                ? kw["options"].cast<lcbi_options>() : kDefaultOpts;
            PyLimbDarkening ld{};
            auto model = std::make_shared<Model>();
            std::shared_ptr<Site> site;
            for (auto& item : kw) {
                const std::string key = item.first.cast<std::string>();
                // --- Options (numerics) ---
	                if      (key == "source_bins")            apply_nbin(o, py::reinterpret_borrow<py::object>(item.second));
	                else if (key == "nbin")                   apply_nbin(o, py::reinterpret_borrow<py::object>(item.second));
	                else if (key == "caustic_bins")           o.caustic_bins           = item.second.cast<int>();
	                else if (key == "param_type")             apply_param_type(o, item.second.cast<std::string>());
	                else if (key == "coordinates")            apply_param_type(o, item.second.cast<std::string>());
	                else if (key == "adaptive_hex_threshold") o.adaptive_hex_threshold = item.second.cast<double>();
	                else if (key == "hex_tol")                o.adaptive_hex_threshold = item.second.cast<double>();
	                else if (key == "parallax_mode")          o.parallax_mode          = item.second.cast<int>();
	                else if (key == "mode")                   o.mode                   = item.second.cast<int>();
	                else if (key == "_mode")                  o.mode                   = item.second.cast<int>();
	                else if (key == "inverse_ray_grid") {
	                    if (py::isinstance<py::str>(item.second)) {
	                        apply_inverse_ray_grid(o, item.second.cast<std::string>());
	                    } else {
	                        o.mode = item.second.cast<int>();
	                    }
	                }
	                else if (key == "grid_ratio")             o.grid_ratio             = item.second.cast<double>();
	                else if (key == "point_source_threshold") o.point_source_threshold = item.second.cast<double>();
	                else if (key == "hexadecapole_threshold") o.hexadecapole_threshold = item.second.cast<double>();
	                else if (key == "polar_source_bins" || key == "polar_nbin") {
	                    auto obj = py::reinterpret_borrow<py::object>(item.second);
	                    o.polar_source_bins = obj.is_none() ? 0 : obj.cast<int>();
	                }
	                else if (key == "polar_grid_ratio") {
	                    auto obj = py::reinterpret_borrow<py::object>(item.second);
	                    o.polar_grid_ratio = obj.is_none() ? 0.0 : obj.cast<double>();
	                }
	                else if (key == "max_source_bins")        o.max_source_bins        = item.second.cast<int>();
	                else if (key == "finite_source_tol")      o.finite_source_tol      = item.second.cast<double>();
	                else if (key == "finite_source_reltol")   o.finite_source_reltol   = item.second.cast<double>();
	                else if (key == "tol")                    o.finite_source_tol      = item.second.cast<double>();
	                else if (key == "reltol")                 o.finite_source_reltol   = item.second.cast<double>();
	                else if (key == "options")                continue; // loaded before explicit overrides
                // --- LimbDarkening ---
                else if (key == "ld_c" || key == "limb_darkening_c") ld.c = item.second.cast<double>();
                else if (key == "ld_d" || key == "limb_darkening_d") ld.d = item.second.cast<double>();
                else if (key == "limb_darkening") ld = item.second.cast<PyLimbDarkening>();
                // --- Model (physics) ---
                else if (key == "source")         model->source        = parse_source(item.second.cast<std::string>());
                else if (key == "orbital_motion") model->orbital_motion = parse_orbital(item.second.cast<std::string>());
                else if (key == "xallarap")       model->xallarap      = parse_xallarap(item.second.cast<std::string>());
                else if (key == "source_orbit_coordinates") {
                    model->source_orbit_coordinates =
                        parse_source_orbit_coordinates(item.second.cast<std::string>());
                }
                else if (key == "parallax")       model->parallax      = item.second.cast<bool>();
                else if (key == "terrestrial")    model->terrestrial   = item.second.cast<bool>();
                else if (key == "lens") {
                    model->lens = parse_lens(item.second.cast<std::string>());
                }
                else if (key == "sky") {
                    auto obj = py::reinterpret_borrow<py::object>(item.second);
                    if (!obj.is_none()) model->sky = obj.cast<std::shared_ptr<SkyCoord>>();
                }
                else if (key == "site") {
                    auto obj = py::reinterpret_borrow<py::object>(item.second);
                    if (!obj.is_none()) site = obj.cast<std::shared_ptr<Site>>();
                }
                else if (key == "t_ref") {
                    auto obj = py::reinterpret_borrow<py::object>(item.second);
                    if (!obj.is_none()) model->t_ref = obj.cast<double>();
                }
                else throw py::key_error("LightCurve: unknown option '" + key + "'");
            }
            return std::make_shared<LC>(
                o, ld.c, ld.d, model, site);
        }))
        .def_property_readonly("options", &LC::options)
        .def_property_readonly("model", &LC::model_ptr)
        .def_property_readonly("ld_c",    &LC::ld_c)
        .def_property_readonly("ld_d",    &LC::ld_d)
        // Convenience shortcuts (delegate to Model)
        .def_property_readonly("lens", [](const LC& lc) -> std::string {
            return lc.lens_kind() == LKind::triple ? "triple" : "binary";
        })
        .def_property_readonly("source", [](const LC& lc) -> std::string {
            return lc.source_kind() == SKind::binary ? "binary" : "single";
        })
        .def_property_readonly("orbital_motion", [](const LC& lc) -> std::string {
            if (lc.orbital_motion() == LCBI_ORBIT_CIRCULAR) return "circular";
            if (lc.orbital_motion() == LCBI_ORBIT_KEPLER)   return "kepler";
            return "static";
        })
        .def_property_readonly("sky", [](const LC& lc) -> py::object {
            if (!lc.sky_coord()) return py::none();
            return py::cast(lc.sky_coord());
        })
        .def_property_readonly("site", [](const LC& lc) -> py::object {
            if (!lc.site()) return py::none();
            return py::cast(lc.site());
        })
        .def_property_readonly("t_ref", [](const LC& lc) -> py::object {
            if (!lc.t_ref()) return py::none();
            return py::float_(*lc.t_ref());
        })
        .def_property_readonly("terrestrial", [](const LC& lc) {
            return lc.model().terrestrial;
        })

        // __call__ overload 1: lcbi_params object
        .def("__call__",
            [&](const LC& lc, const TimesArray& times, const lcbi_params& params) {
                if (lc.source_kind() == SKind::single) return compute(lc, times, params);
                throw std::runtime_error(
                    "source='binary': pass a dictionary with rho1, t0_2, u0_2, rho2, and flux_ratio");
                return py::array_t<double>{};  // unreachable
            },
            py::arg("times"), py::arg("params"))

        // __call__ overload 2: dict
        .def("__call__",
            [&](const LC& lc, const TimesArray& times, py::dict d) {
                return compute_dispatch(lc, times, params_from_dict(d), d);
            },
            py::arg("times"), py::arg("params"))

        // __call__ overload 3: **kwargs
        .def("__call__",
            [&](const LC& lc, const TimesArray& times, py::kwargs kw) {
                py::dict d(kw);
                return compute_dispatch(lc, times, params_from_dict(d), d);
            },
            py::arg("times"))

        // .magnification() alias
        .def("magnification",
            [&](const LC& lc, const TimesArray& times, const lcbi_params& params) {
                if (lc.source_kind() == SKind::single) return compute(lc, times, params);
                throw std::runtime_error(
                    "source='binary': pass a dictionary with rho1, t0_2, u0_2, rho2, and flux_ratio");
                return py::array_t<double>{};
            },
            py::arg("times"), py::arg("params"))
        .def("magnification",
            [&](const LC& lc, const TimesArray& times, py::dict d) {
                return compute_dispatch(lc, times, params_from_dict(d), d);
            },
            py::arg("times"), py::arg("params"))
        .def("magnification",
            [&](const LC& lc, const TimesArray& times, py::kwargs kw) {
                py::dict d(kw);
                return compute_dispatch(lc, times, params_from_dict(d), d);
            },
            py::arg("times"))

        // Internal route-specialized path populated by Python warmup().
        .def("_magnification_preplanned",
            [&](const LC& lc, const TimesArray& times, py::dict d,
                const std::vector<int>& methods,
                const std::vector<int>& resolutions) {
                return compute_preplanned(
                    lc, times, params_from_dict(d), methods, resolutions);
            },
            py::arg("times"), py::arg("params"), py::arg("methods"),
            py::arg("resolutions"))
        .def("_evaluate_preplanned",
            [&](const LC& lc, const TimesArray& times, py::dict d,
                const std::vector<int>& methods,
                const std::vector<int>& resolutions) {
                return compute_preplanned_diagnostic(
                    lc, times, params_from_dict(d), methods, resolutions);
            },
            py::arg("times"), py::arg("params"), py::arg("methods"),
            py::arg("resolutions"))
        .def("_orbital_gradient_rows", &orbital_gradient_rows, py::arg("epochs"), py::arg("input"),
             py::arg("local"), py::arg("budget") = py::none(), py::arg("parallax_basis") = py::none())
        .def("_compact_algebraic_boundary",
            [keys = py::make_tuple("magnifications", "status", "value_converged",
                 "support_certified", "seed_support_proven", "frontier_discovery_completed",
                 "support_required", "gradients", "gradient_valid")](const LC& lc, const TimesArray& times, py::dict d,
               std::optional<double> requested_atol, std::optional<double> requested_rtol,
               bool gradient, const std::optional<std::string>& chart, bool concrete_only) -> py::object {
                // A traced or structured argument needs Python dispatch before
                // any coercion. Plain numeric calls can go straight to the solver.
                if (concrete_only) {
                    for (auto item : d) {
                        auto value = item.second.ptr();
                        if (!PyFloat_Check(value) && !PyLong_Check(value)) return py::none();
                    }
                }
                const auto params = params_from_dict(d);
                const auto selected = binary_chart_from(lc, params, chart);
                const auto& model = lc.model();
                using lcbinint::lc::LensKind;
                if ((model.lens != LensKind::binary && model.lens != LensKind::triple) ||
                    model.source != lcbinint::lc::SourceKind::single)
                    throw std::invalid_argument("algebraic-boundary light curves require a single-source binary or triple lens");
                if (model.xallarap != LCBI_XALLARAP_NONE &&
                    (model.lens != LensKind::binary || params.q2 > 0 || !lc.options().vbm_compatible))
                    throw std::invalid_argument("algebraic-boundary xallarap requires a VBM binary lens");
                for (double v : {params.t0, params.umin, params.tE, params.theta, params.rho, params.q, params.sep})
                    if (!std::isfinite(v)) throw std::invalid_argument("light-curve parameters must be finite");
                if (params.tE == 0 || params.rho < 0 || params.q <= 0 || params.sep <= 0)
                    throw std::invalid_argument("rho must be nonnegative; q and s positive; tE nonzero");
                if (model.lens == LensKind::triple) {
                    if (!(params.q2 > 0 && params.sep2 > 0 && std::isfinite(params.q2) &&
                          std::isfinite(params.sep2) && std::isfinite(params.ang)))
                        throw std::invalid_argument("triple algebraic requires finite ang and positive q2, sep2");
                    if (lc.orbital_motion() != LCBI_ORBIT_STATIC || model.parallax)
                        throw std::invalid_argument("triple algebraic currently requires static geometry without parallax");
                }
                if (lc.ld_d() != 0 || (lc.ld_c() == 0 && params.limb_darkening_d != 0))
                    throw std::invalid_argument("algebraic_boundary supports uniform and linear limb darkening; d must be zero");
                double atol = lc.options().finite_source_tol, rtol = lc.options().finite_source_reltol;
                if (atol == 0 && rtol == 0) { atol = 1.e-4; rtol = 1.e-3; }
                if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0 || rtol < 0)
                    throw std::invalid_argument("mu_atol and mu_rtol must be finite and nonnegative");
                if ((requested_atol && *requested_atol != atol) || (requested_rtol && *requested_rtol != rtol))
                    throw std::invalid_argument("algebraic-boundary integration tolerances must match the LightCurve Options");
                if (times.size() == 0 || !std::all_of(times.data(), times.data() + times.size(),
                        [](double t) { return std::isfinite(t); }))
                    throw std::invalid_argument("times must be a nonempty finite sequence");
                const bool triple = params.q2 > 0;
                const bool dynamic = lc.orbital_motion() != LCBI_ORBIT_STATIC || model.parallax ||
                    model.xallarap != LCBI_XALLARAP_NONE;
                if (gradient && triple && dynamic)
                    throw std::invalid_argument("triple algebraic currently requires static geometry without parallax");
                const int columns = triple ? 10 : dynamic ? 5 : 7;
                AlgebraicCurveArrays out(times.size(), gradient ? columns : 0, keys);
                if (!gradient)
                    return compute_algebraic_boundary_diagnostic(lc, times, params, atol, rtol, false, &out, selected);
                if (triple)
                    return triple_algebraic_gradient(lc, times, params, atol, rtol, &out);
                return compute_algebraic_boundary_value_gradient(lc, times, params, &out, selected);
            }, py::arg("times"), py::arg("params"), py::arg("mu_atol"), py::arg("mu_rtol"),
               py::arg("with_gradient"), py::arg("binary_integration_chart") = py::none(),
               py::arg("concrete_only") = false)
        .def("_evaluate_algebraic_boundary",
            [&](const LC& lc, const TimesArray& times, py::dict d,
                double mu_atol, double mu_rtol, bool with_gradient, bool with_diagnostics,
                const std::optional<std::string>& chart) {
                const auto params = params_from_dict(d);
                const auto selected = binary_chart_from(lc, params, chart);
                if (with_gradient && params.q2>0) {
                    return triple_algebraic_gradient(lc,times,params,mu_atol,mu_rtol);
                }
                if (with_gradient) {
                    return compute_algebraic_boundary_value_gradient(
                        lc, times, params, nullptr, selected);
                }
                return compute_algebraic_boundary_diagnostic(
                    lc, times, params, mu_atol, mu_rtol, with_diagnostics, nullptr, selected);
            },
            py::arg("times"), py::arg("params"), py::arg("mu_atol"),
            py::arg("mu_rtol"), py::arg("with_gradient") = false,
            py::arg("with_diagnostics") = true, py::arg("binary_integration_chart") = py::none())
        .def("_algebraic_boundary_jacobian",
            [&](const LC& lc, const TimesArray& times, py::dict d,
                const std::vector<int>& route_methods,
                const std::vector<double>& authoritative_magnifications) {
                return compute_algebraic_boundary_jacobian(
                    lc, times, params_from_dict(d), route_methods,
                    authoritative_magnifications);
            }, py::arg("times"), py::arg("params"),
            py::arg("route_methods"), py::arg("authoritative_magnifications"))
        .def("_magnification_algebraic_boundary",
            [&](const LC& lc, const TimesArray& times, py::dict d,
                double mu_atol, double mu_rtol, const std::optional<std::string>& chart) {
                const auto params = params_from_dict(d);
                return compute_algebraic_boundary_magnification(
                    lc, times, params, mu_atol, mu_rtol, binary_chart_from(lc, params, chart));
            }, py::arg("times"), py::arg("params"), py::arg("mu_atol"),
            py::arg("mu_rtol"), py::arg("binary_integration_chart") = py::none())
        .def("_evaluate_preplanned_xy",
            [&](const LC& lc, const TimesArray& source_x, const TimesArray& source_y,
                py::dict d, const std::vector<int>& methods,
                const std::vector<int>& resolutions) {
                return compute_preplanned_xy_diagnostic(
                    lc, source_x, source_y, params_from_dict(d), methods,
                    resolutions);
            },
            py::arg("source_x"), py::arg("source_y"), py::arg("params"),
            py::arg("methods"), py::arg("resolutions"))
        .def("_binary_resolution_hint",
            [](const LC&, int method, double point_magnification,
                double absolute_tolerance, double relative_tolerance,
                int maximum_bins) {
                using Method = lcbinint::magnification::FiniteSourceMethod;
                const auto selected_method = static_cast<Method>(method);
                const int finite_mode =
                    selected_method == Method::inverse_ray_cartesian ? 1
                    : selected_method == Method::inverse_ray_polar ? 2
                    : throw std::invalid_argument(
                        "resolution hints require Cartesian or polar");
                return lcbinint::magnification::calibrated_binary_resolution(
                    0.0,
                    0.0,
                    std::numeric_limits<double>::infinity(),
                    point_magnification,
                    0.0,
                    finite_mode,
                    absolute_tolerance,
                    relative_tolerance,
                    maximum_bins).source_bins;
            },
            py::arg("method"), py::arg("point_magnification"),
            py::arg("absolute_tolerance"), py::arg("relative_tolerance"),
            py::arg("maximum_bins"))

        .def("binary_source_components", binary_source_components,
            py::arg("times"), py::arg("params"),
            "Return source-1/source-2 magnifications and trajectories plus the flux-weighted total.\n"
            "Requires LightCurve(source='binary').")

        // Internal inference fast path. Existing scalar call/magnification
        // overloads are unchanged.
        .def("magnification_batch", &compute_batch,
            py::arg("times"), py::arg("parameter_rows"))

        .def("light_curve_log_likelihood_batch",
            &compute_light_curve_log_likelihood_batch,
            py::arg("times"), py::arg("flux"), py::arg("flux_err"),
            py::arg("parameter_rows"), py::arg("distribution") = "gaussian",
            py::arg("flux_mode") = "fit", py::arg("nu") = 4.0,
            py::arg("source_flux") = py::none(),
            py::arg("blend_flux") = py::none())

        // .info() returns diagnostics in addition to magnification.
        .def("info",
            [&](const LC& lc, const TimesArray& times, const lcbi_params& params) {
                if (lc.source_kind() == SKind::single) return compute_info(lc, times, params);
                throw std::runtime_error(
                    "source='binary': LightCurve.info currently supports single-source only");
                return PyLightCurveInfo{};
            },
            py::arg("times"), py::arg("params"))
        .def("info",
            [&](const LC& lc, const TimesArray& times, py::dict d) {
                if (lc.source_kind() == SKind::single) {
                    return compute_info(lc, times, params_from_dict(d));
                }
                throw std::runtime_error(
                    "source='binary': LightCurve.info currently supports single-source only");
                return PyLightCurveInfo{};
            },
            py::arg("times"), py::arg("params"))
	        .def("info",
	            [&](const LC& lc, const TimesArray& times, py::kwargs kw) {
	                if (lc.source_kind() == SKind::single) {
	                    py::dict d(kw);
	                    return compute_info(lc, times, params_from_dict(d));
                }
                throw std::runtime_error(
                    "source='binary': LightCurve.info currently supports single-source only");
                return PyLightCurveInfo{};
	            },
	            py::arg("times"))

	        .def("separation",
	            [](const LC& lc, py::args args, py::kwargs kw) {
	                return effective_binary_separation(
	                    lc, parse_geometry_request(lc, args, kw));
	            },
	            "Effective binary separation. time is required only when orbital motion is enabled.")

	        .def("caustics",
	            [](const LC& lc, py::args args, py::kwargs kw) {
	                return geometry_branches(
	                    lc, parse_geometry_request(lc, args, kw), false);
	            },
	            "Return caustic branch polylines. time is required only with orbital motion.")

	        .def("critical_curves",
	            [](const LC& lc, py::args args, py::kwargs kw) {
	                return geometry_branches(
	                    lc, parse_geometry_request(lc, args, kw), true);
	            },
	            "Return critical-curve branch polylines. time is required only with orbital motion.")

	        // source_trajectory(times, **params)
	        // Returns SourceTrajectory in the lens-plane frame.
	        // Active model terms (parallax, xallarap) are applied.
	        .def("source_trajectory",
	            [](const LC& lc, py::object times_obj, py::kwargs kw) -> PySourceTrajectory {
	                const lcbi_params p = lc.apply_coords(params_from_dict(py::dict(kw)));
	                TimesArray times(times_obj);
	                const std::vector<double> values = times_from_array(times);
	                const int n = static_cast<int>(values.size());

	                PySourceTrajectory result;
	                result.times = values;
	                result.x.resize(n);
	                result.y.resize(n);
	                {
	                    py::gil_scoped_release release;
	                    for (int i = 0; i < n; ++i) {
	                        const auto pos = lens_frame_source_position(lc, p, values[i]);
	                        result.x[i] = pos.x;
	                        result.y[i] = pos.y;
	                    }
	                }
	                return result;
	            }, py::arg("times"),
	            "Compute source trajectory in the lens-plane frame.\n"
	            "Applies all active model terms (parallax, xallarap).\n"
	            "Returns SourceTrajectory with times, x, and y lists (Einstein ring units).")

            .def("finite_source_geometry",
                [](const LC& curve, py::object times_obj, py::kwargs kw) {
                    TimesArray times(times_obj);
                    const std::vector<double> values = times_from_array(times);
                    const lcbi_params parameters = params_from_dict(py::dict(kw));
                    std::vector<lcbinint::magnification::FiniteSourceGeometry> geometry;
                    {
                        py::gil_scoped_release release;
                        geometry = curve.finite_source_geometry(
                            values, parameters);
                    }
                    PyFiniteSourceGeometry result;
                    for (const auto& item : geometry) {
                        result.separation.push_back(item.separation);
                        result.mass_ratio.push_back(item.mass_ratio);
                        result.source_x.push_back(item.source.x);
                        result.source_y.push_back(item.source.y);
                        result.source_radius.push_back(item.source_radius);
                        result.limb_darkening_c.push_back(item.limb_darkening_c);
                        result.limb_darkening_d.push_back(item.limb_darkening_d);
                        result.absolute_tolerance.push_back(item.absolute_tolerance);
                        result.relative_tolerance.push_back(item.relative_tolerance);
                    }
                    return result;
                }, py::arg("times"),
                "Return root-solve-free finite-source geometry using this curve's sky/site/model.")

        .def("__repr__", [](const LC& lc) {
            const auto& o = lc.options();
            std::string pt;
            if (o.vbm_compatible != 0 && o.center_of_mass == 0) pt = "vbm";
            else if (o.vbm_compatible != 0)                      pt = "vbm_center_of_mass";
            else if (o.center_of_mass != 0)                      pt = "center_of_mass";
            else                                                  pt = "lcbinint";
            const std::string lens = lc.lens_kind() == LKind::triple ? " lens='triple'" : "";
            const std::string src = lc.source_kind() == SKind::binary ? " source='binary'" : "";
            return "<lc.LightCurve param_type='" + pt
                + "' source_bins=" + std::to_string(o.source_bins) + lens + src + ">";
        });

    lc.def("_binary_images", &binary_images_to_python,
        py::arg("s"), py::arg("q"), py::arg("x"), py::arg("y"),
        "Return point-source binary-lens image positions in the VBM-compatible lens frame.");

    lc.def("binary_ray_shooting",
        [](double x, double y, double s, double q, double rho,
           const PyLimbDarkening& limb_darkening, lcbi_options options) {
            if (!(std::isfinite(x) && std::isfinite(y) && std::isfinite(s) &&
                  std::isfinite(q) && std::isfinite(rho)) ||
                q <= 0.0 || rho <= 0.0) {
                throw std::invalid_argument(
                    "binary_ray_shooting requires finite x, y, s, q and positive rho");
            }

            // This is the direct analogue of VBM's BinaryMag2(s, q, y1, y2,
            // rho): source coordinates are center-of-mass coordinates and the
            // finite-source calculation is forced to an inverse-ray method.
            options.vbm_compatible = 0;
            options.center_of_mass = 1;
            options.parallax_mode = 0;
            options.xallarap_param_type = LCBI_XALLARAP_NONE;
            if (options.mode == 4) options.mode = 1;

            auto params = lcbi_default_params();
            params.t0 = -x;
            params.tE = 1.0;
            params.umin = y;
            params.theta = 0.0;
            params.sep = s;
            params.q = q;
            params.rho = rho;
            params.limb_darkening_c = limb_darkening.c;
            params.limb_darkening_d = limb_darkening.d;

            const auto model_params = lcbinint::model::from_c_params(params);
            lcbinint::model::LensModel lens_model(
                model_params, lcbinint::model::from_c_options(&options));
            const auto result = lens_model.magnification(0.0);
            if (result.status != lcbinint::EvaluationStatus::ok ||
                !std::isfinite(result.magnification)) {
                throw std::runtime_error("binary_ray_shooting failed numerically");
            }
            return result.magnification;
        },
        py::arg("x"), py::arg("y"), py::kw_only(),
        py::arg("s"), py::arg("q"), py::arg("rho"),
        py::arg("limb_darkening") = PyLimbDarkening{},
        py::arg("options") = kDefaultOpts,
        R"(Evaluate a finite binary-lens source at direct lens-plane coordinates.

This is the low-level counterpart of VBMicrolensing's BinaryMag2: ``x`` and
``y`` are center-of-mass source coordinates, and ``rho`` must be positive.
The calculation uses inverse-ray integration; pass ``Options`` to choose the
Cartesian or polar grid and its resolution.)");

    lc.def("_binary_safety_diagnostic",
        [](double separation, double mass_ratio, double source_x, double source_y) {
            lcbinint::magnification::PointSourceMagnifier magnifier;
            return magnifier.binary_safety_diagnostic_cached(
                separation, mass_ratio, {source_x, source_y});
        },
        py::arg("s"), py::arg("q"), py::arg("x"), py::arg("y"),
        "Return local point-source safety indicators for a binary lens.");

    lc.def("_binary_caustic_clearance_lower_bound",
        [](double s, double q, double x, double y) {
            lcbinint::magnification::FiniteSourceMagnifier magnifier({});
            return magnifier.binary_caustic_clearance_lower_bound(s, q, {x, y});
        }, py::arg("s"), py::arg("q"), py::arg("x"), py::arg("y"),
        "Return a conservative continuous-caustic clearance; zero means unproved.");
}
