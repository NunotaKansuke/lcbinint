#include "lcbinint/model/lens_model.hpp"

#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "lcbinint/model/orbital_motion.hpp"
#include "lcbinint/model/trajectory.hpp"
#include "lcbinint/model/triple_lens_geometry.hpp"

#include <cmath>
#include <cstdlib>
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
    const ComputationOptions& options,
    bool adaptive_caustic_bins)
{
    magnification::FiniteSourceSettings settings;
    settings.source_bins = options.source_bins;
    settings.caustic_bins = options.caustic_bins;
    // A full 1400-phase caustic is expensive to rebuild at every orbital-
    // motion epoch.  In automatic mode use a source-scale routing/support
    // mesh first, while retaining a full-resolution magnifier for fail-closed
    // retries when the coarse mesh cannot certify the requested tolerance.
    constexpr int kMinimumAutomaticCausticBins = 256;
    constexpr double kAutomaticCausticBinsScale = 1.4;
    static const bool disable_adaptive_caustic_bins =
        std::getenv("LCBININT_DIAGNOSTIC_DISABLE_AUTO_CAUSTIC_BINS") != nullptr;
    const double source_radius = std::abs(params.rho);
    if (adaptive_caustic_bins && !disable_adaptive_caustic_bins &&
        !params.is_triple() &&
        options.automatic_source_bins != 0 && source_radius > 0.0 &&
        options.caustic_bins > kMinimumAutomaticCausticBins) {
        const double required = kAutomaticCausticBinsScale / source_radius;
        if (std::isfinite(required) && required < options.caustic_bins) {
            settings.caustic_bins = std::max(
                kMinimumAutomaticCausticBins,
                static_cast<int>(std::ceil(required)));
        }
    }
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
    settings.bennett_delta_c = options.bennett_delta_c;
    return settings;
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
        lhs.bennett_delta_c == rhs.bennett_delta_c;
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
          finite_source_settings(params_, options_, true)))
    , exact_finite_magnifier_(cached_finite_source_magnifier(
          finite_source_settings(params_, options_, false)))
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
        plan.method == magnification::FiniteSourceMethod::adaptive_polar ||
        plan.method == magnification::FiniteSourceMethod::inverse_ray_spine;
    if (plan_needs_image_seeds) center_image_seeds.reserve(point_images.size());
    for (const auto& image : point_images) {
        point_source_magnification += 1.0 / std::abs(image.jacobian_determinant);
        if (plan_needs_image_seeds) center_image_seeds.push_back(image.position);
    }
    result.point_source_magnification = point_source_magnification;
    result.image_count = static_cast<int>(point_images.size());

    auto finite_result = finite_magnifier_->binary_mag_preplanned(
        params_.sep,
        effective_q,
        source,
        std::abs(params_.rho),
        point_source_magnification,
        plan.method,
        plan.resolution,
        &center_image_seeds,
        &point_magnifier_,
        plan.prepared_geometry.get());
    // The coarse mesh is an optimization, not a weaker accuracy contract.
    // Retry only refused/non-finite epochs with the configured full mesh.
    if ((!finite_result.converged ||
            !std::isfinite(finite_result.magnification)) &&
        exact_finite_magnifier_ != finite_magnifier_) {
        finite_result = exact_finite_magnifier_->binary_mag_preplanned(
            params_.sep,
            effective_q,
            source,
            std::abs(params_.rho),
            point_source_magnification,
            plan.method,
            plan.resolution,
            &center_image_seeds,
            &point_magnifier_,
            plan.prepared_geometry.get());
    }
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
    const bool use_seeded_radial_frontier = plan != nullptr &&
        plan->method == magnification::FiniteSourceMethod::holonomic_auto;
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
        const auto point = point_magnifier_.triple_mag0(geometry, source);
        result.point_source_magnification = point.magnification;
        result.image_count = point.image_count;
        result.root_candidate_count = point.root_candidate_count;
        result.root_duplicate_count = point.root_duplicate_count;
        result.root_polish_failure_count = point.root_polish_failure_count;
        result.root_used_warm_start = point.root_used_warm_start;
        result.root_used_cold_retry = point.root_used_cold_retry;
        result.root_used_high_precision = point.root_used_high_precision;
        result.root_used_quad_precision = point.root_used_quad_precision;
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

        const auto finite = finite_magnifier_->triple_mag(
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

        if ((plan == nullptr || use_seeded_radial_frontier) &&
            params_.rho != 0.0 && options_.mode > 0 &&
            options_.automatic_source_bins != 0 &&
            !magnification::binary_auto_tolerance_supported(
                options_.finite_source_tol,
                options_.finite_source_reltol)) {
            result.status = EvaluationStatus::unsupported_tolerance;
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
        double local_error = 0;
        if ((plan == nullptr || use_seeded_radial_frontier) && options_.mode > 0) {
            // Routing needs the local safety indicators as well as the
            // scalar magnification. Compute both from one validated root set;
            // binary_mag reuses this exact diagnostic. Image/seed vectors are
            // deferred until a finite-source integral actually needs them.
            const auto center = point_magnifier_.binary_safety_diagnostic_cached(
                orbit.separation, effective_q, source_for_magnification);
            point_source_magnification = center.magnification;
            center_image_count = center.image_count;
            local_error = (center.quadrupole_indicator + center.cusp_indicator) *
                          params_.rho * params_.rho;
        } else {
            const auto point = point_magnifier_.binary_mag0_cached(
                orbit.separation, effective_q, source_for_magnification);
            point_source_magnification = point.magnification;
            center_image_count = point.image_count;
        }
        std::vector<SourcePosition> center_image_seeds;
        const bool plan_needs_image_seeds = plan != nullptr &&
            (plan->method == magnification::FiniteSourceMethod::inverse_ray_cartesian ||
             plan->method == magnification::FiniteSourceMethod::inverse_ray_polar ||
             plan->method == magnification::FiniteSourceMethod::adaptive_polar ||
             plan->method == magnification::FiniteSourceMethod::inverse_ray_spine);
        if (plan_needs_image_seeds) {
            const auto point_images = point_magnifier_.binary_images(
                orbit.separation, effective_q, source_for_magnification);
            center_image_seeds.reserve(point_images.size());
            for (const auto& image : point_images) center_image_seeds.push_back(image.position);
        }
        result.point_source_magnification = point_source_magnification;
        result.image_count = center_image_count;

        auto evaluate_finite_source = [&](const auto& magnifier) {
            return (plan == nullptr || use_seeded_radial_frontier)
                ? magnifier->binary_mag(
                    orbit.separation,
                    effective_q,
                    source_for_magnification,
                    std::abs(params_.rho),
                    point_source_magnification,
                    plan_needs_image_seeds ? &center_image_seeds : nullptr,
                    true,
                    &point_magnifier_,
                    use_seeded_radial_frontier,
                    plan == nullptr ? std::numeric_limits<double>::quiet_NaN()
                                    : plan->holonomic_mu_atol,
                    plan == nullptr ? std::numeric_limits<double>::quiet_NaN()
                                    : plan->holonomic_mu_rtol,
                    options_.vbm_compatible != 0 || options_.center_of_mass != 0)
                : magnifier->binary_mag_preplanned(
                    orbit.separation,
                    effective_q,
                    source_for_magnification,
                    std::abs(params_.rho),
                    point_source_magnification,
                    plan->method,
                    plan->resolution,
                    &center_image_seeds,
                    &point_magnifier_,
                    plan->prepared_geometry.get());
        };
        auto initial_magnifier = finite_magnifier_;
        const double radius = std::abs(params_.rho);
        static const bool disable_mesh_adaptation =
            std::getenv("LCBININT_DIAGNOSTIC_DISABLE_AUTO_CAUSTIC_BINS") != nullptr;
        if (!disable_mesh_adaptation && plan == nullptr && !use_seeded_radial_frontier &&
            static_orbit && options_.mode == 4 && options_.automatic_source_bins &&
            options_.finite_source_reltol >= 1e-3 && params_.limb_darkening_d == 0 &&
            point_source_magnification >= 50 && radius > 0 &&
            30*local_error > std::max(options_.finite_source_tol,
                                      options_.finite_source_reltol*point_source_magnification)) {
            // Chord deviation scales quadratically with phase spacing on a
            // smooth branch. Propose a mesh at that scale and inspect its
            // geometry around this source before adopting it.
            auto settings = finite_magnifier_->settings();
            const double proposed = std::max(256.0, std::ceil(2.0/std::sqrt(radius)));
            if (proposed < settings.caustic_bins) {
                settings.caustic_bins = static_cast<int>(proposed);
                auto candidate = cached_finite_source_magnifier(settings);
                if (candidate->binary_disk_mesh_resolved(
                        orbit.separation, effective_q, source_for_magnification, radius))
                    initial_magnifier = std::move(candidate);
            }
        }
        auto finite_result = evaluate_finite_source(initial_magnifier);
        using Method = magnification::FiniteSourceMethod;
        if (initial_magnifier != finite_magnifier_ &&
            (!finite_result.converged || !std::isfinite(finite_result.magnification) ||
             (finite_result.decision.method != Method::inverse_ray_polar &&
              finite_result.decision.method != Method::inverse_ray_cartesian)))
            finite_result = evaluate_finite_source(finite_magnifier_);
        if ((!finite_result.converged ||
                !std::isfinite(finite_result.magnification)) &&
            exact_finite_magnifier_ != finite_magnifier_) {
            finite_result = evaluate_finite_source(exact_finite_magnifier_);
        }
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
