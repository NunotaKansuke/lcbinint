#include "lcbinint/model/orbital_motion.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace lcbinint::model {
namespace {

constexpr double kBranchEps = 1.0e-8;

double orbital_reference_time(const LensParameters& params)
{
    return params.tfix != 0.0 ? params.tfix : params.t0;
}

struct KeplerGeometry {
    double ar = 0., motion = 0., b = 0., c = 0.;
    bool valid = false;
};

KeplerGeometry make_kepler_geometry(
    double w1, double w2, double w3, double szs, double ar)
{
    if (!(ar > 0.5) || !std::isfinite(ar)) return {};
    ar += kBranchEps;
    const double r2 = 1. + szs*szs;
    const double speed2 = (w1*w1 + w3*w3) + w2*w2;
    const double motion = std::sqrt(speed2 / ((2.*ar-1.)*r2)) / ar;
    if (!(motion > 0.) || !std::isfinite(motion)) return {};

    // Express the reference phase directly in terms of radius and
    // radial velocity. Neither an apsis nor a circle needs a special axis.
    const double b = 1. - 1./ar;
    const double c = (w1 + szs*w3)/(motion*ar*ar*r2);
    const bool angular_momentum = w2 != 0. || szs*w1 != w3;
    return {ar, motion, b, c, angular_momentum && b*b+c*c < 1.};
}

} // namespace

double kepler_increment(double mean, double b, double c)
{
    // D - b sin(D) + c (1-cos(D)) = mean. Its derivative is at
    // least 1-e > 0 and the periodic correction is bounded by 2e.
    constexpr double turn = 6.28318530717958647693;
    constexpr double eps = 4.*std::numeric_limits<double>::epsilon();
    constexpr double invalid = std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(mean) || !(b*b + c*c < 1.)) return invalid;
    if (std::abs(mean) > .5*turn) mean = std::remainder(mean, turn);
    if (mean == 0.) return 0.;
    double lo = mean-2., hi = mean+2., d = mean;
    for (int i=0; i<96; ++i) {
        const double half = std::sin(.5*d), ch = std::cos(.5*d);
        const double sn = 2.*half*ch, versine = 2.*half*half, cs = 1.-versine;
        double residual = (d-mean) - b*sn + c*versine;
        double slope = (1.-b*cs) + c*sn;
        // Near periapsis D-sin(D) can be much smaller than D.
        if (b > .9 && std::abs(d) < .125) {
            const double u = d*d;
            const double cubic = d*u*(1./6.-u*(1./120.-u*(1./5040.-u*(1./362880.-u/39916800.))));
            residual = ((1.-b)*d + b*cubic) + c*versine - mean;
            slope = ((1.-b) + b*versine) + c*sn;
        }
        if (residual == 0.) return d;
        if (residual > 0.) hi=d;
        else lo=d;
        const double mid = .5*(lo+hi);
        if (mid == lo || mid == hi) return mid;
        if (i < 12 && slope > 0.) {
            // A Halley step normally converges cubically. Accept it only
            // inside the bracket; bisection also handles a singular step.
            const double denom = slope*slope - .5*residual*(b*sn + c*cs);
            const double next = denom > 0. ? d - residual*slope/denom : mid;
            if (next == d) return d;
            if (next > lo && next < hi) {
                if (std::abs(next-d) <= eps*std::abs(d)) return next;
                d = next;
                continue;
            }
        }
        d = mid;
    }
    return invalid;
}

bool kepler_orbit_is_valid(
    double w1, double w2, double w3, double szs, double ar)
{
    return make_kepler_geometry(w1, w2, w3, szs, ar).valid;
}

OrbitalState circular_orbital_motion_3d(
    double time,
    double separation,
    double angle,
    double w1,
    double w2,
    double w3,
    double reference_time)
{
    const double w13_sq = w1 * w1 + w3 * w3;
    const double w13 = std::sqrt(w13_sq);
    const double w123 = std::sqrt(w13_sq + w2 * w2);

    double w_orb = w2;
    double inc = 0.0;
    double phi0 = 0.0;
    if (w13 > kBranchEps) {
        const double w3_eff = w3 > kBranchEps ? w3 : kBranchEps;
        w_orb = w3_eff * w123 / w13;
        const double cos_inc_arg = std::clamp(w2 * w3_eff / (w13 * w123), -1.0, 1.0);
        inc = std::acos(cos_inc_arg);
        phi0 = std::atan2(-w1 * w123, w3_eff * w13);
    }

    const double c_phi0 = std::cos(phi0);
    const double s_phi0 = std::sin(phi0);
    const double c_inc = std::cos(inc);
    const double s_inc = std::sin(inc);
    const double den0 = std::sqrt(c_phi0 * c_phi0 + c_inc * c_inc * s_phi0 * s_phi0);
    const double s_true = separation / den0;

    const double c_angle0 = std::cos(angle);
    const double s_angle0 = std::sin(angle);
    const double c_om = (c_phi0 * c_angle0 + c_inc * s_angle0 * s_phi0) / den0;
    const double s_om = (c_phi0 * s_angle0 - c_inc * c_angle0 * s_phi0) / den0;

    const double phi = w_orb * (time - reference_time) + phi0;
    const double c_phi = std::cos(phi);
    const double s_phi = std::sin(phi);
    const double den = std::sqrt(c_phi * c_phi + c_inc * c_inc * s_phi * s_phi);

    OrbitalState state;
    // Preserve the exact caustic-cache key for a face-on rotation.
    state.separation = w13 > kBranchEps ? s_true * den : separation;
    const double sin_angle = (c_phi * s_om + c_inc * s_phi * c_om) / den;
    const double cos_angle = (c_phi * c_om - c_inc * s_phi * s_om) / den;
    state.angle = std::atan2(sin_angle, cos_angle);
    state.line_of_sight_separation = s_true * s_inc * s_phi;
    return state;
}

OrbitalState kepler_orbital_motion_3d(
    double time,
    double separation,
    double angle,
    double w1,
    double w2,
    double w3,
    double szs,
    double ar,
    double reference_time)
{
    // Reuse only the time-independent reference state.
    thread_local KeplerGeometry orbit;
    thread_local std::array<double,5> previous{};
    const std::array<double,5> key{w1,w2,w3,szs,ar};
    if (previous != key) {
        orbit = make_kepler_geometry(w1,w2,w3,szs,ar);
        previous = key;
    }
    if (!orbit.valid) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, nan, nan};
    }
    const double d = kepler_increment(orbit.motion*(time-reference_time), orbit.b, orbit.c);
    const double half = std::sin(.5*d), versine = 2.*half*half;
    // Lagrange f and g propagate the initial 3-D position and velocity.
    const double f = 1. - orbit.ar*versine;
    const double g = ((1.-orbit.b)*std::sin(d) + orbit.c*versine)/orbit.motion;
    const double x = f + w1*g, y = w2*g;
    OrbitalState state;
    state.separation = separation*std::sqrt(x*x+y*y);
    state.angle = angle + std::atan2(y,x);
    state.line_of_sight_separation = separation*(szs*f+w3*g);
    return state;
}

bool projected_separation_varies(const LensParameters& params)
{
    if (params.orbital_motion_mode == LCBI_ORBIT_CIRCULAR)
        return std::hypot(params.g1, params.g3) > kBranchEps;
    return params.orbital_motion_mode == LCBI_ORBIT_KEPLER;
}

OrbitalState orbital_state(const LensParameters& params, double time)
{
    const double reference_time = orbital_reference_time(params);
    switch (params.orbital_motion_mode) {
    case LCBI_ORBIT_CIRCULAR:
        return circular_orbital_motion_3d(
            time, params.sep, params.theta, params.g1, params.g2, params.g3,
            reference_time);
    case LCBI_ORBIT_KEPLER:
        return kepler_orbital_motion_3d(
            time, params.sep, params.theta, params.g1, params.g2, params.g3,
            params.lom_szs, params.lom_ar, reference_time);
    case LCBI_ORBIT_STATIC:
    default:
        return {params.sep, params.theta, 0.0};
    }
}

SourcePosition rotate_source_to_orbital_frame(SourcePosition source, double angle_delta)
{
    const double c = std::cos(angle_delta);
    const double s = std::sin(angle_delta);
    return {source.x * c + source.y * s, source.y * c - source.x * s};
}

} // namespace lcbinint::model
