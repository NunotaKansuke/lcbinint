#include "lcbinint/model/lens_model.hpp"

#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "lcbinint/model/orbital_motion.hpp"
#include "lcbinint/model/trajectory.hpp"
#include "lcbinint/model/triple_lens_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace lcbinint::model {
namespace {

bool has_unsupported_dynamic_effects(
    const LensParameters& params, const ComputationOptions& options)
{
    // xi_1/xi_2: amplitude or position for any xallarap mode; only invalid when NONE
    const bool unhandled_xi =
        (params.xi_1 != 0.0 || params.xi_2 != 0.0) &&
        options.xallarap_param_type == LCBI_XALLARAP_NONE;
    // piEN_xa/piEE_xa: only meaningful as xa_szs/xa_ar in KEPLER_VEL mode
    const bool unhandled_piEN_xa =
        (params.piEN_xa != 0.0 || params.piEE_xa != 0.0) &&
        options.xallarap_param_type != LCBI_XALLARAP_KEPLER_VEL;
    return unhandled_xi || unhandled_piEN_xa ||
           params.omega != 0.0 || params.v_sep != 0.0;
}

double wide_binary_offset(
    double separation,
    const LensParameters& params,
    const ComputationOptions& options)
{
    const double projected_separation = std::abs(separation);
    if (options.center_of_mass != 0 || projected_separation <= 1.0) {
        return 0.0;
    }
    const double q = std::abs(params.q);
    const double m2 = q / (1.0 + q);
    return m2 * projected_separation - m2 / projected_separation;
}

bool supports_binary_point_source(const LensParameters& params, const ComputationOptions& options)
{
    return !params.is_triple() && !has_unsupported_dynamic_effects(params, options) && params.rho == 0.0;
}

// Rotates `source` into the (possibly time-dependent) orbital frame and
// applies the wide-binary center-of-mass offset. Shared by
// finite_source_geometry() and magnification() so their reported source
// positions cannot drift apart the way result.source once did (see B1).
SourcePosition rotate_and_offset_source(
    SourcePosition source,
    double time,
    const LensParameters& params,
    const ComputationOptions& options,
    double cos_theta,
    double sin_theta,
    const OrbitalState& orbit,
    bool static_orbit,
    bool has_trajectory_perturbation)
{
    if (!static_orbit) {
        if (options.vbm_compatible != 0) {
            double tau = 0.0;
            double beta = 0.0;
            if (!has_trajectory_perturbation) {
                tau = (time - params.t0) / params.tE;
                beta = params.umin;
            } else {
                tau = source.x * cos_theta + source.y * sin_theta;
                beta = -source.x * sin_theta + source.y * cos_theta;
            }
            source = {
                tau * std::cos(orbit.angle) - beta * std::sin(orbit.angle),
                beta * std::cos(orbit.angle) + tau * std::sin(orbit.angle),
            };
        } else {
            source = rotate_source_to_orbital_frame(source, orbit.angle - params.theta);
        }
    }
    if (options.vbm_compatible == 0) {
        source.x -= wide_binary_offset(orbit.separation, params, options);
    }
    return source;
}

magnification::FiniteSourceSettings finite_source_settings(
    const LensParameters& params,
    const ComputationOptions& options)
{
    magnification::FiniteSourceSettings settings;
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
    settings.binary_integration_chart = options.binary_integration_chart;
    return settings;
}

// Lower bounds from projections onto the axes and diagonal unit vectors.
double projected_distance(SourcePosition p)
{
    const double x = std::abs(p.x), y = std::abs(p.y);
    return std::max({x, y, 0.7071*x + 0.7071*y});
}

// D is a lower bound on the source-to-pole distances throughout the disk.
// M bounds the normalized total mass. An image at least one unit from every
// pole lies within M of the source. Here the lens map in fixed-point form is
// a contraction on that ball, with shear <= M/(D-M)^2: one major image.
// Any other image lies within r=M/(D-1) of its nearest pole j. All other
// poles are at least h=delta-r away. The lens equation gives m_j/r_j >=
// L=D-r-M/h, so its shear is >= (L^2-M^2/h^2)/m_j = B/m_j when L>0.
// If B>M there is at most one image per such pole: subtract two putative
// lens equations; the same-pole term dominates their separation plus the
// other deflections. Sum the minor flux bounds using sum(m_j^2) <= M^2.
// Averaging the resulting pointwise bound preserves it for nonnegative LD.
double far_field_excess_bound(double distance, double separation, double radius)
{
    constexpr double mass = 1.01;
    // Round the input lower bounds inwards and leave slack in the final
    // estimate. Clip before taking powers; an overflowed distance is not
    // needed to certify even the most distant supported source.
    const double d = std::min(distance, 1e50) * 0.999 - radius;
    if (!(d > 4)) return INFINITY;
    const double r = mass / (d - 1);
    const double h = separation * 0.999 - r;
    if (!(h > r)) return INFINITY;
    const double deflection = mass / h;
    const double l = d - r - deflection;
    if (!(l > deflection + 1)) return INFINITY;
    const double b = (l - deflection) * (l + deflection);
    if (!(b > 1.1 * mass)) return INFINITY;
    const double shear = mass / ((d - mass) * (d - mass));
    const double minor = mass / b;
    return 1.001 * (shear*shear/(1-shear*shear) + minor*minor/(1-minor*minor));
}

bool allow_far_field(const LensParameters& p, const ComputationOptions& options,
                     const MagnificationExecutionPlan& plan)
{
    return plan.allow_far_field_value && options.mode > 0 && p.rho > 0 &&
        p.limb_darkening_c >= 0 && p.limb_darkening_c <= 1 && p.limb_darkening_d == 0;
}

bool accept_far_field(MagnificationResult& result, double bound,
                      const MagnificationExecutionPlan& plan)
{
    if (!std::isfinite(bound) ||
        !(bound <= std::max(plan.algebraic_boundary_atol, plan.algebraic_boundary_rtol))) return false;
    result.magnification = result.point_source_magnification = result.finite_source_magnification = 1.;
    result.finite_source_error_estimate = bound;
    result.finite_source_value_converged = true;
    result.finite_source_method = static_cast<int>(magnification::FiniteSourceMethod::point_source);
    result.finite_source_stop = "far_field_unit_bound";
    result.status = EvaluationStatus::ok;
    return true;
}

bool requires_finite_source_convergence(const ComputationOptions& options)
{
    // A fixed grid with no requested tolerance is an explicitly chosen
    // approximation and remains available for legacy diagnostics.  Automatic
    // integration, or any explicit tolerance, is an accuracy contract and
    // must fail closed when that contract is not met.
    return options.automatic_source_bins != 0
        || options.finite_source_tol > 0.0
        || options.finite_source_reltol > 0.0;
}

bool same_finite_source_settings(
    const magnification::FiniteSourceSettings& lhs,
    const magnification::FiniteSourceSettings& rhs)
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
        lhs.binary_integration_chart == rhs.binary_integration_chart;
}

std::shared_ptr<magnification::FiniteSourceMagnifier>
cached_finite_source_magnifier(
    const magnification::FiniteSourceSettings& settings)
{
    // LensModel is intentionally rebuilt for every public call because its
    // trajectory and physical parameters are call-specific. The expensive
    // finite-source geometry state is not: binary caustic branches, their
    // spatial index, and the limb-darkening table are keyed by settings and
    // lens geometry inside FiniteSourceMagnifier. Keep a small per-thread pool
    // so repeated LightCurve calls can retain those caches without sharing
    // mutable state between Python threads while the GIL is released.
    struct Entry {
        magnification::FiniteSourceSettings settings;
        std::shared_ptr<magnification::FiniteSourceMagnifier> magnifier;
    };
    constexpr std::size_t maximum_entries = 4;
    thread_local std::vector<Entry> entries;
    for (auto& entry : entries) {
        if (same_finite_source_settings(entry.settings, settings)) {
            return entry.magnifier;
        }
    }
    if (entries.size() >= maximum_entries) {
        entries.erase(entries.begin());
    }
    auto magnifier =
        std::make_shared<magnification::FiniteSourceMagnifier>(settings);
    entries.push_back({settings, magnifier});
    return magnifier;
}

} // namespace

LensModel::LensModel(
    LensParameters params,
    ComputationOptions options,
    std::shared_ptr<const obs::Site> site)
    : params_(params)
    , options_(options)
    , trajectory_(params_)
    , site_(std::move(site))
    , cos_theta_(std::cos(params_.theta))
    , sin_theta_(std::sin(params_.theta))
    , finite_magnifier_(cached_finite_source_magnifier(
          finite_source_settings(params_, options_)))
{
}

bool LensModel::finite_source_geometry(
    double time,
    magnification::FiniteSourceGeometry& output) const
{
    if (params_.is_triple() || has_unsupported_dynamic_effects(params_, options_)) {
        return false;
    }

    SourcePosition source;
    const bool has_parallax = options_.parallax_mode != 0 &&
        (params_.piEN != 0.0 || params_.piEE != 0.0);
    const bool has_xallarap = options_.xallarap_param_type != LCBI_XALLARAP_NONE &&
        params_.has_xallarap();
    if (!has_parallax && !has_xallarap) {
        const double tn = (time - params_.t0) / params_.tE;
        const double beta = params_.umin;
        if (options_.vbm_compatible != 0) {
            source.x = tn * cos_theta_ - beta * sin_theta_;
            source.y = tn * sin_theta_ + beta * cos_theta_;
        } else {
            source.x = beta * sin_theta_ + tn * cos_theta_;
            source.y = beta * cos_theta_ - tn * sin_theta_;
        }
    } else {
        source = trajectory_.source_position(
            time, options_.vbm_compatible != 0, options_.xallarap_param_type,
            has_parallax, site_.get());
    }

    const bool static_orbit = params_.orbital_motion_mode == LCBI_ORBIT_STATIC;
    const auto orbit = static_orbit ? OrbitalState {params_.sep, params_.theta, 0.0}
                                    : orbital_state(params_, time);
    if (!std::isfinite(orbit.separation) || !std::isfinite(orbit.angle)) {
        return false;
    }
    source = rotate_and_offset_source(
        source, time, params_, options_, cos_theta_, sin_theta_, orbit, static_orbit,
        has_parallax || has_xallarap);
    double tolerance = options_.finite_source_tol;
    if (!(std::isfinite(tolerance) && tolerance > 0.0)) tolerance = 1.0e-5;
    output.separation = orbit.separation;
    output.mass_ratio = (options_.vbm_compatible != 0 && params_.q != 0.0)
        ? 1.0 / params_.q : params_.q;
    output.source = source;
    output.source_radius = std::abs(params_.rho);
    output.limb_darkening_c = params_.limb_darkening_c;
    output.limb_darkening_d = params_.limb_darkening_d;
    output.absolute_tolerance = tolerance;
    output.relative_tolerance = options_.finite_source_reltol;
    return std::isfinite(output.separation) && std::isfinite(output.mass_ratio) &&
        std::isfinite(source.x) && std::isfinite(source.y);
}

MagnificationResult LensModel::magnification(double time) const
{
    return magnification_impl(time, nullptr);
}

MagnificationResult LensModel::magnification(
    double time, const MagnificationExecutionPlan& plan) const
{
    return magnification_impl(time, &plan);
}

MagnificationResult LensModel::magnification_source(
    SourcePosition source, const MagnificationExecutionPlan& plan) const
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    MagnificationResult result;
    result.magnification = nan;
    result.point_source_magnification = nan;
    result.finite_source_magnification = nan;
    result.source = source;
    result.image_count = 0;

    // This entry point is intentionally narrow: the caller supplies a source
    // position in the already-transformed, static binary-lens frame.  Keeping
    // dynamic trajectories and triples on the ordinary time-based path makes
    // it impossible to accidentally benchmark a direct XY call with a stale
    // orbital or parallax state.
    const bool has_parallax = options_.parallax_mode != 0 &&
        (params_.piEN != 0.0 || params_.piEE != 0.0);
    const bool has_xallarap = options_.xallarap_param_type != LCBI_XALLARAP_NONE &&
        params_.has_xallarap();
    if (params_.is_triple() || params_.orbital_motion_mode != LCBI_ORBIT_STATIC ||
        has_parallax || has_xallarap ||
        has_unsupported_dynamic_effects(params_, options_)) {
        result.status = EvaluationStatus::unsupported;
        return result;
    }
    if (!std::isfinite(source.x) || !std::isfinite(source.y) ||
        !std::isfinite(params_.sep)) {
        result.status = EvaluationStatus::numerical_error;
        return result;
    }

    const double effective_q = (options_.vbm_compatible != 0 && params_.q != 0.0)
        ? 1.0 / params_.q
        : params_.q;
    result.separation = params_.sep;
    result.mass_ratio = effective_q;

    if (supports_binary_point_source(params_, options_)) {
        const auto point = point_magnifier_.binary_mag0_cached(
            params_.sep, effective_q, source);
        result.point_source_magnification = point.magnification;
        result.image_count = point.image_count;
        result.root_candidate_count = point.root_candidate_count;
        result.root_used_warm_start = point.root_used_warm_start;
        result.root_used_cold_retry = point.root_used_cold_retry;
        result.root_max_residual = point.root_max_residual;
        result.magnification = point.magnification;
        result.status = std::isfinite(result.magnification)
            ? EvaluationStatus::ok
            : EvaluationStatus::numerical_error;
        return result;
    }

    const auto point_images = point_magnifier_.binary_images(
        params_.sep, effective_q, source);
    double point_source_magnification = 0.0;
    std::vector<SourcePosition> center_image_seeds;
    const bool plan_needs_image_seeds =
        plan.method == magnification::FiniteSourceMethod::inverse_ray_cartesian ||
        plan.method == magnification::FiniteSourceMethod::inverse_ray_polar ||
        plan.method == magnification::FiniteSourceMethod::inverse_ray_spine;
    if (plan_needs_image_seeds) center_image_seeds.reserve(point_images.size());
    for (const auto& image : point_images) {
        point_source_magnification += 1.0 / std::abs(image.jacobian_determinant);
        if (plan_needs_image_seeds) center_image_seeds.push_back(image.position);
    }
    result.point_source_magnification = point_source_magnification;
    result.image_count = static_cast<int>(point_images.size());

    const auto finite_result = finite_magnifier_->binary_mag_preplanned(
        params_.sep,
        effective_q,
        source,
        std::abs(params_.rho),
        point_source_magnification,
        plan.method,
        plan.resolution,
        &center_image_seeds,
        &point_magnifier_);
    result.magnification = finite_result.magnification;
    result.finite_source_magnification = finite_result.magnification;
    result.finite_source_error_estimate = finite_result.error_estimate;
    result.finite_source_method = static_cast<int>(finite_result.decision.method);
    result.finite_source_refinement_level = finite_result.refinement_level;
    result.finite_source_converged = finite_result.converged;
    result.point_source_quadrupole_indicator =
        finite_result.point_source_quadrupole_indicator;
    result.point_source_cusp_indicator = finite_result.point_source_cusp_indicator;
    result.point_source_ghost_indicator = finite_result.point_source_ghost_indicator;
    result.point_source_planetary_distance2 =
        finite_result.point_source_planetary_distance2;
    result.point_source_safety_tolerance = finite_result.point_source_safety_tolerance;
    result.point_source_ghost_count = finite_result.point_source_ghost_count;
    result.point_source_safety_flags = finite_result.point_source_safety_flags;
    result.caustic_distance = finite_result.caustic_distance;
    if (!std::isfinite(result.magnification) ||
        (!finite_result.converged && requires_finite_source_convergence(options_))) {
        result.status = EvaluationStatus::numerical_error;
        return result;
    }
    result.status = EvaluationStatus::ok;
    return result;
}

MagnificationResult LensModel::magnification_impl(
    double time, const MagnificationExecutionPlan* plan) const
{
    // A negative resolution is the per-epoch escape hatch used when warmup
    // could not certify a reference.  Only that epoch re-enters normal auto.
    if (plan != nullptr && plan->resolution < 0) plan = nullptr;
    if (plan != nullptr && plan->clear_binary_epoch_caches_before &&
        !binary_epoch_caches_cleared_) {
        finite_magnifier_->clear_binary_epoch_caches();
        binary_epoch_caches_cleared_ = true;
    }
    const bool use_algebraic_boundary = plan != nullptr &&
        plan->method == magnification::FiniteSourceMethod::algebraic_boundary_auto;
    SourcePosition source;
    const bool has_parallax = options_.parallax_mode != 0 &&
        (params_.piEN != 0.0 || params_.piEE != 0.0);
    const bool has_xallarap = options_.xallarap_param_type != LCBI_XALLARAP_NONE &&
        params_.has_xallarap();
    if (!has_parallax && !has_xallarap) {
        const double tn = (time - params_.t0) / params_.tE;
        const double beta = params_.umin;
        if (options_.vbm_compatible != 0) {
            source.x = tn * cos_theta_ - beta * sin_theta_;
            source.y = tn * sin_theta_ + beta * cos_theta_;
        } else {
            source.x = beta * sin_theta_ + tn * cos_theta_;
            source.y = beta * cos_theta_ - tn * sin_theta_;
        }
    } else {
        source = trajectory_.source_position(
            time, options_.vbm_compatible != 0, options_.xallarap_param_type,
            has_parallax, site_.get());
    }
    const bool static_orbit = params_.orbital_motion_mode == LCBI_ORBIT_STATIC;
    const auto orbit = static_orbit ? OrbitalState {params_.sep, params_.theta, 0.0}
                                    : orbital_state(params_, time);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    MagnificationResult result;
    result.magnification = nan;
    result.point_source_magnification = nan;
    result.finite_source_magnification = nan;
    result.source = source;
    result.image_count = 0;

    if (!std::isfinite(orbit.separation) || !std::isfinite(orbit.angle)) {
        result.status = EvaluationStatus::numerical_error;
        return result;
    }

    if (params_.is_triple()) {
        if (has_unsupported_dynamic_effects(params_, options_) || !static_orbit) {
            result.status = EvaluationStatus::unsupported;
            return result;
        }
        const auto geometry = options_.vbm_compatible != 0
            ? make_triple_lens_geometry_vbm(
                params_.sep, params_.q, params_.sep2, params_.ang, params_.q2)
            : make_triple_lens_geometry(
                params_.sep, params_.q, params_.q2, params_.sep2, params_.ang);
        if (use_algebraic_boundary && allow_far_field(params_, options_, *plan)) {
            double distance = INFINITY, separation = INFINITY, mass = 0;
            for (std::size_t j = 0; j < geometry.masses.size(); ++j) {
                const auto pole = geometry.lens_positions[j];
                if (!(geometry.masses[j] > 0 && std::isfinite(pole.x) && std::isfinite(pole.y))) {
                    distance = 0;
                    break;
                }
                mass += geometry.masses[j];
                distance = std::min(distance, projected_distance({source.x-pole.x, source.y-pole.y}));
                if (distance < 4) break;
                for (std::size_t k = 0; k < j; ++k) {
                    const auto other = geometry.lens_positions[k];
                    separation = std::min(separation, std::max(std::abs(pole.x-other.x), std::abs(pole.y-other.y)));
                }
            }
            if (std::isfinite(source.x) && std::isfinite(source.y) && mass < 1.01 &&
                accept_far_field(result, far_field_excess_bound(distance, separation, params_.rho), *plan))
                return result;
        }
        const auto point = point_magnifier_.triple_mag0(geometry, source);
        result.point_source_magnification = point.magnification;
        result.image_count = point.image_count;
        result.root_candidate_count = point.root_candidate_count;
        result.root_duplicate_count = point.root_duplicate_count;
        result.root_polish_failure_count = point.root_polish_failure_count;
        result.root_used_warm_start = point.root_used_warm_start;
        result.root_used_cold_retry = point.root_used_cold_retry;
        result.root_used_high_precision = point.root_used_high_precision;
        result.root_needs_high_precision = point.root_needs_high_precision;
        result.root_max_residual = point.root_max_residual;
        if (params_.rho == 0.0) {
            result.magnification = point.magnification;
            result.finite_source_magnification = point.magnification;
            result.status = std::isfinite(result.magnification)
                ? EvaluationStatus::ok
                : EvaluationStatus::numerical_error;
            return result;
        }

        const auto finite = use_algebraic_boundary
            ? finite_magnifier_->algebraic_boundary_triple_mag(geometry,source,std::abs(params_.rho),
                {plan->algebraic_boundary_atol,plan->algebraic_boundary_rtol}, &point_magnifier_,point.magnification)
            : finite_magnifier_->triple_mag(
            geometry,
            source,
            std::abs(params_.rho),
            point.magnification,
            &point_magnifier_);
        result.magnification = finite.magnification;
        result.finite_source_magnification = finite.magnification;
        result.finite_source_error_estimate = finite.error_estimate;
        result.finite_source_method = static_cast<int>(finite.decision.method);
        result.finite_source_refinement_level = finite.refinement_level;
        result.finite_source_converged = finite.converged;
        result.finite_source_value_converged=finite.value_converged;
        result.integral_support_certified=finite.integral_support_certified;
        result.seed_support_proven=finite.seed_support_proven;
        result.frontier_discovery_completed=finite.frontier_discovery_completed;
        result.finite_source_stop=finite.diagnostic_stop;
        result.finite_source_evaluations=finite.decision.estimated_evaluations;
        result.image_count = finite.image_count;
        result.status = std::isfinite(result.magnification)
                && (finite.converged || !requires_finite_source_convergence(options_))
            ? EvaluationStatus::ok
            : EvaluationStatus::numerical_error;
        return result;
    }

    if (!params_.is_triple() && !has_unsupported_dynamic_effects(params_, options_)) {
        auto source_for_magnification = rotate_and_offset_source(
            source, time, params_, options_, cos_theta_, sin_theta_, orbit, static_orbit,
            has_parallax || has_xallarap);
        result.source = source_for_magnification;
        const double effective_q = (options_.vbm_compatible != 0 && params_.q != 0.0)
            ? 1.0 / params_.q
            : params_.q;
        result.separation = orbit.separation;
        result.mass_ratio = effective_q;

        if (use_algebraic_boundary && allow_far_field(params_, options_, *plan) &&
            orbit.separation > 0 && std::isfinite(effective_q) && effective_q > 0 &&
            std::isfinite(source_for_magnification.x) && std::isfinite(source_for_magnification.y)) {
            // Both barycentric lens coordinates lie within one separation of
            // the origin, including when the projected orbit changes.
            const double distance = projected_distance(source_for_magnification) - orbit.separation;
            if (accept_far_field(result, far_field_excess_bound(distance, orbit.separation, params_.rho), *plan))
                return result;
        }
        if (supports_binary_point_source(params_, options_)) {
            const auto point =
                point_magnifier_.binary_mag0_cached(
                    orbit.separation, effective_q, source_for_magnification);
            result.point_source_magnification = point.magnification;
            result.image_count = point.image_count;
            result.root_candidate_count = point.root_candidate_count;
            result.root_used_warm_start = point.root_used_warm_start;
            result.root_used_cold_retry = point.root_used_cold_retry;
            result.root_max_residual = point.root_max_residual;
            result.magnification = point.magnification;
            result.status = std::isfinite(result.magnification)
                ? EvaluationStatus::ok
                : EvaluationStatus::numerical_error;
            return result;
        }

        double point_source_magnification = 0.0;
        int center_image_count = 0;
        const bool angular = use_algebraic_boundary && options_.mode > 0 &&
            options_.binary_integration_chart == BinaryIntegrationChart::angular &&
            (options_.vbm_compatible || options_.center_of_mass);
        if (!angular && (plan == nullptr || use_algebraic_boundary) && options_.mode > 0) {
            // Routing needs the local safety indicators as well as the
            // scalar magnification. Compute both from one validated root set;
            // binary_mag reuses this exact diagnostic. Image/seed vectors are
            // deferred until a finite-source integral actually needs them.
            const auto center = point_magnifier_.binary_safety_diagnostic_cached(
                orbit.separation, effective_q, source_for_magnification);
            point_source_magnification = center.magnification;
            center_image_count = center.image_count;
        } else if (!angular) {
            const auto point = point_magnifier_.binary_mag0_cached(
                orbit.separation, effective_q, source_for_magnification);
            point_source_magnification = point.magnification;
            center_image_count = point.image_count;
        }
        std::vector<SourcePosition> center_image_seeds;
        const bool plan_needs_image_seeds = plan != nullptr &&
            (plan->method == magnification::FiniteSourceMethod::inverse_ray_cartesian ||
             plan->method == magnification::FiniteSourceMethod::inverse_ray_polar ||
             plan->method == magnification::FiniteSourceMethod::inverse_ray_spine);
        if (plan_needs_image_seeds) {
            const auto point_images = point_magnifier_.binary_images(
                orbit.separation, effective_q, source_for_magnification);
            center_image_seeds.reserve(point_images.size());
            for (const auto& image : point_images) center_image_seeds.push_back(image.position);
        }
        result.point_source_magnification = point_source_magnification;
        result.image_count = center_image_count;

        // The algebraic-boundary route consumes the requested tolerances
        // directly and reports its own value/support convergence. The
        // empirical automatic-nbin domain applies only to the legacy unplanned
        // binary route. Retain the point-source estimate when that legacy
        // route is outside its calibrated domain so diagnostic callers still
        // receive a finite value together with the unsupported status.
        if (plan == nullptr && params_.rho != 0.0 && options_.mode > 0 &&
            options_.automatic_source_bins != 0 &&
            !magnification::binary_auto_tolerance_supported(
                options_.finite_source_tol,
                options_.finite_source_reltol)) {
            result.magnification = std::isfinite(point_source_magnification)
                ? point_source_magnification
                : 1.0;
            result.status = EvaluationStatus::unsupported_tolerance;
            result.finite_source_stop = "unsupported_tolerance";
            return result;
        }

        const auto finite_result = angular
            ? finite_magnifier_->angular_binary_value(orbit.separation, effective_q,
                source_for_magnification, std::abs(params_.rho), point_magnifier_,
                plan->algebraic_boundary_atol, plan->algebraic_boundary_rtol,
                point_source_magnification, center_image_count)
            : (plan == nullptr || use_algebraic_boundary)
            ? finite_magnifier_->binary_mag(
                orbit.separation,
                effective_q,
                source_for_magnification,
                std::abs(params_.rho),
                point_source_magnification,
                plan_needs_image_seeds ? &center_image_seeds : nullptr,
                true,
                &point_magnifier_,
                use_algebraic_boundary,
                plan == nullptr ? std::numeric_limits<double>::quiet_NaN()
                                : plan->algebraic_boundary_atol,
                plan == nullptr ? std::numeric_limits<double>::quiet_NaN()
                                : plan->algebraic_boundary_rtol,
                options_.vbm_compatible != 0 || options_.center_of_mass != 0)
            : finite_magnifier_->binary_mag_preplanned(
                orbit.separation,
                effective_q,
                source_for_magnification,
                std::abs(params_.rho),
                point_source_magnification,
                plan->method,
                plan->resolution,
                &center_image_seeds,
                &point_magnifier_);
        result.point_source_magnification = point_source_magnification;
        result.image_count = center_image_count;
        result.magnification = finite_result.magnification;
        result.finite_source_magnification = finite_result.magnification;
        result.finite_source_error_estimate = finite_result.error_estimate;
        result.finite_source_method = static_cast<int>(finite_result.decision.method);
        result.finite_source_refinement_level = finite_result.refinement_level;
        result.finite_source_evaluations =
            finite_result.decision.estimated_evaluations;
        result.finite_source_converged = finite_result.converged;
        result.point_source_quadrupole_indicator =
            finite_result.point_source_quadrupole_indicator;
        result.point_source_cusp_indicator = finite_result.point_source_cusp_indicator;
        result.point_source_ghost_indicator = finite_result.point_source_ghost_indicator;
        result.point_source_planetary_distance2 =
            finite_result.point_source_planetary_distance2;
        result.point_source_safety_tolerance = finite_result.point_source_safety_tolerance;
        result.point_source_ghost_count = finite_result.point_source_ghost_count;
        result.point_source_safety_flags = finite_result.point_source_safety_flags;
        result.caustic_distance = finite_result.caustic_distance;
        result.seed_support_proven = finite_result.seed_support_proven;
        result.frontier_discovery_completed =
            finite_result.frontier_discovery_completed;
        result.integral_support_certified = finite_result.integral_support_certified;
        result.finite_source_value_converged = finite_result.value_converged;
        result.center_image_count = finite_result.center_image_count;
        result.augmented_seed_count = finite_result.augmented_seed_count;
        result.finite_source_stop = finite_result.diagnostic_stop;
        if (!std::isfinite(result.magnification)
            || (!finite_result.converged
                && requires_finite_source_convergence(options_))) {
            result.status = EvaluationStatus::numerical_error;
            return result;
        }
        result.status = EvaluationStatus::ok;
    }

    return result;
}

} // namespace lcbinint::model
