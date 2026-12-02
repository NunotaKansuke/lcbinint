#pragma once

#include "lcbinint/types.hpp"
#include "lcbinint/model/triple_lens_geometry.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <vector>

namespace lcbinint::magnification {

// All degree-ten candidates, including nonphysical roots, for branch enclosures.
bool triple_ray_seeds(const model::TripleLensGeometry&, SourcePosition,
                      std::array<std::complex<double>,10>&);

struct PointSourceResult {
    double magnification = 0.0;
    int image_count = 0;
    int root_candidate_count = 0;
    int root_duplicate_count = 0;
    int root_polish_failure_count = 0;
    int root_used_warm_start = 0;
    int root_used_cold_retry = 0;
    int root_used_high_precision = 0;
    int root_needs_high_precision = 0;
    double root_max_residual = 0.0;
};

struct PointSourceDerivativeResult {
    double magnification = 0.0;
    int image_count = 0;
    double derivative_error_indicator = 0.0;
};

struct PointSourceSafetyDiagnostic {
    double magnification = 0.0;
    int image_count = 0;
    double quadrupole_indicator = 0.0;
    double cusp_indicator = 0.0;
    double ghost_indicator = 0.0;
    int ghost_count = 0;
    double signed_quadrupole = 0.0;
};

struct BinaryImage {
    SourcePosition position;
    double jacobian_determinant = 0.0;
};

// Local lens derivatives already evaluated by the centre-image safety test.
struct BinaryQuadrupoleImage {
    Complex u, v, k, f2, f3;
    double determinant, numerator;
};

struct BinaryQuadrupoleImages {
    std::array<BinaryQuadrupoleImage,5> images;
    int count = 0;
};

struct BinaryImageCandidate {
    SourcePosition position;
    double jacobian_determinant = 0.0;
    double residual = 0.0;
    bool physical = false;
};

struct TripleImage {
    SourcePosition position;
    double jacobian_determinant = 0.0;
};

struct TripleImageCandidate {
    SourcePosition position;
    double jacobian_determinant = 0.0;
    double residual = 0.0;
    bool physical = false;
    // A guarded pole-local solve can resolve a displacement that is lost
    // when added to the lens position. Keep that representation for fields
    // and tangents; position is its rounded diagnostic projection.
    int local_origin = -1;
    SourcePosition local_offset {};
};

inline Complex triple_image_separation(
    const model::TripleLensGeometry& geometry,
    const TripleImageCandidate& image, std::size_t lens)
{
    const auto& target = geometry.lens_positions[lens];
    if (image.local_origin >= 0 &&
        static_cast<std::size_t>(image.local_origin) < geometry.lens_positions.size()) {
        const auto& origin = geometry.lens_positions[static_cast<std::size_t>(image.local_origin)];
        return {(origin.x - target.x) + image.local_offset.x,
                (origin.y - target.y) + image.local_offset.y};
    }
    return {image.position.x - target.x, image.position.y - target.y};
}

class PointSourceMagnifier {
public:
    PointSourceResult binary_mag0(double separation, double mass_ratio, SourcePosition source) const;
    PointSourceResult binary_mag0_cached(double separation, double mass_ratio, SourcePosition source) const;
    PointSourceDerivativeResult binary_mag0_with_derivatives(
        double separation,
        double mass_ratio,
        SourcePosition source) const;
    PointSourceDerivativeResult binary_mag0_with_derivatives_cached(
        double separation,
        double mass_ratio,
        SourcePosition source) const;
    PointSourceSafetyDiagnostic binary_safety_diagnostic_cached(
        double separation,
        double mass_ratio,
        SourcePosition source, BinaryQuadrupoleImages* quadrupole = nullptr) const;
    std::vector<BinaryImage> binary_safety_images(
        double separation, double mass_ratio, SourcePosition source) const;
    void binary_mag0_batch(
        double separation,
        double mass_ratio,
        const SourcePosition* sources,
        double* magnifications,
        std::size_t count,
        std::vector<BinaryImage>* images = nullptr) const;
    void binary_mag0_batch(
        double separation,
        double mass_ratio,
        const SourcePosition* sources,
        double* magnifications,
        std::size_t count,
        std::vector<BinaryImage>* images,
        const SourcePosition* center_seed) const;
    std::vector<BinaryImage> binary_images(double separation, double mass_ratio, SourcePosition source) const;
    std::vector<BinaryImageCandidate> binary_image_candidates(
        double separation,
        double mass_ratio,
        SourcePosition source) const;
    SourcePosition binary_lens_equation(double separation, double mass_ratio, SourcePosition image) const;
    PointSourceSafetyDiagnostic triple_safety_diagnostic(
        const model::TripleLensGeometry& geometry, SourcePosition source) const;
    PointSourceResult triple_mag0(
        const model::TripleLensGeometry& geometry,
        SourcePosition source) const;
    PointSourceDerivativeResult triple_mag0_with_derivatives(
        const model::TripleLensGeometry& geometry,
        SourcePosition source) const;
    std::vector<TripleImage> triple_images(
        const model::TripleLensGeometry& geometry,
        SourcePosition source) const;
    // A positive expected_images value must come from an independent count
    // proof. It requests additional root recovery, never synthetic roots.
    std::vector<TripleImageCandidate> triple_image_candidates(
        const model::TripleLensGeometry& geometry,
        SourcePosition source, int expected_images = 0) const;
    // Reuse the exact candidate set retained by triple_mag0 when a finite-
    // source caller immediately asks for centre-image seeds.  Probe sources
    // still take the ordinary solve path and refresh the one-entry cache.
    // The reference remains valid until the next triple candidate solve on
    // this magnifier.
    const std::vector<TripleImageCandidate>& triple_image_candidates_cached(
        const model::TripleLensGeometry& geometry,
        SourcePosition source, int expected_images = 0) const;
    // For a caller with a certified constant physical image count (hex
    // samples), continue all retained physical branches on the original
    // equation. Any failed residual/sign/distinctness check uses the full solve.
    const std::vector<TripleImageCandidate>& triple_image_candidates_continued_cached(
        const model::TripleLensGeometry& geometry,
        SourcePosition source, int expected_images) const;
    SourcePosition triple_lens_equation(
        const model::TripleLensGeometry& geometry,
        SourcePosition image) const;

private:
    PointSourceResult binary_mag0_impl(
        double separation,
        double mass_ratio,
        SourcePosition source,
        bool use_root_cache,
        bool evaluate_magnification = true) const;

    mutable bool root_cache_valid_ = false;
    mutable double root_cache_separation_ = 0.0;
    mutable double root_cache_mass_ratio_ = 0.0;
    mutable SourcePosition root_cache_source_ {};
    mutable std::array<SourcePosition, 5> root_cache_roots_ {};
    mutable bool root_cache_safety_valid_ = false;
    mutable bool root_cache_selection_valid_ = false;
    mutable PointSourceSafetyDiagnostic root_cache_safety_ {};
    mutable std::array<bool, 5> root_cache_physical_ {};
    mutable std::array<SourcePosition, 5> root_cache_image_derivative_ {};

    mutable bool triple_candidate_cache_valid_ = false;
    mutable model::TripleLensGeometry triple_candidate_cache_geometry_ {};
    mutable SourcePosition triple_candidate_cache_source_ {};
    mutable std::vector<TripleImageCandidate> triple_candidate_cache_;
    mutable PointSourceResult triple_candidate_cache_diagnostics_ {};
    mutable bool triple_warm_valid_ = false;
    mutable model::TripleLensGeometry triple_warm_geometry_ {};
    mutable std::array<Complex, 10> triple_warm_roots_ {};
};

} // namespace lcbinint::magnification
