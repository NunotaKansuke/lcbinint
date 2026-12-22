// Analytic point-source and hexadecapole tangents shared by the selector.
#include "lcbinint/magnification/algebraic_boundary_autodiff.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "binary_quadrupole.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>
namespace lcbinint::magnification::autodiff {
namespace {
using Jet = ForwardJet<5>;

// Contract d(1/|J|) with the inverse lens Jacobian once per image.
// For a source displacement b, dz = (b-k*conj(b))/J. This same
// contraction gives the implicit part of the q and separation partials.
Jet binary_point_gradient(const BinaryGeometry<double>& lens, double dm_dq,
    double da_ds, const std::vector<BinaryImage>& images)
{
    using namespace image_math;
    Jet total(0.);
    for (const auto& image : images) {
        const double x = image.position.x, y = image.position.y;
        const double xa = x - lens.a;
        const C u = C(xa, -y) / (xa*xa + y*y);
        const C v = C(x, -y) / (x*x + y*y);
        const C u2 = product(u,u), v2 = product(v,v);
        const C ku = lens.m1*u2, kv = lens.m2*v2;
        const C k = std::conj(ku+kv);
        const double J = 1. - std::norm(k);
        if (!(std::abs(J) > 1.e-14)) continue;
        const double mu = 1. / std::abs(J);
        const C w = (2.*mu/J)*k;
        const C root = product(-2.*w, product(ku,u) + product(kv,v));
        const C source = (root - std::conj(product(root,k)))/J;
        total.value += mu;
        total.derivative[0] += source.real();
        total.derivative[1] -= source.imag();
        total.derivative[3] += dm_dq*(real_product(source,lens.a + std::conj(u-v)) +
            real_product(w,u2-v2));
        total.derivative[4] += da_ds*(real_product(lens.m1*source,1. + std::conj(u2)) +
            real_product(product(2.*w,ku),u));
    }
    return total;
}

}  // namespace

AlgebraicBoundaryJacobian algebraic_boundary_multipole_jacobian(
    const std::array<double, 5>& params,
    const FrozenLensBranch& branch,
    double c,
    double d,
    bool use_hexadecapole,
    double authoritative_magnification,
    const std::array<std::vector<BinaryImage>, 13>* image_stencil)
{
    AlgebraicBoundaryJacobian out;
    for (auto& j : out.jacobian) j = std::numeric_limits<double>::quiet_NaN();
    out.magnification = authoritative_magnification;
    out.primal_magnification = authoritative_magnification;
    out.primal_success = std::isfinite(authoritative_magnification) &&
        authoritative_magnification > 0.0;
    // The point / multipole stencil has no quadrature error estimate in this
    // ABI. The caller reports this as an explicit unavailable diagnostic.
    out.value_error = std::numeric_limits<double>::quiet_NaN();

    const auto lens = make_geometry<double>(params, branch);
    const double sign = branch.q_below_one ? -1. : 1.;
    const double inv = 1. / (1. + params[3]);
    const double dm_dq = sign*inv*inv;
    const double da_ds = sign*branch.separation_sign;
    const PointSourceMagnifier point_magnifier;
    const double abs_sep = params[4];
    const double abs_q = params[3];
    const SourcePosition source_d{params[0], params[1]};

    const auto mag_at = [&](double ux, double uy) -> Jet {
        const auto gradient_at = [&](const std::vector<BinaryImage>& images) {
            Jet g = binary_point_gradient(lens, dm_dq, da_ds, images);
            g.derivative[2] = ux*g.derivative[0] + uy*g.derivative[1];
            return g;
        };
        if (image_stencil) {
            std::size_t index = 0;
            if (ux != 0.0 || uy != 0.0) {
                const bool diagonal = ux != 0.0 && uy != 0.0;
                const int quadrant = diagonal ? (uy > 0 ? (ux > 0 ? 0 : 1) : (ux < 0 ? 2 : 3))
                    : ux > 0 ? 0 : uy > 0 ? 1 : ux < 0 ? 2 : 3;
                const int ring = diagonal ? 2 : (std::abs(ux) == 0.5 || std::abs(uy) == 0.5) ? 1 : 0;
                index = 1 + 3 * quadrant + ring;
            }
            return gradient_at((*image_stencil)[index]);
        }
        const SourcePosition s{params[0]+ux*params[2], params[1]+uy*params[2]};
        const auto images = point_magnifier.binary_images(abs_sep, abs_q, s);
        return gradient_at(images);
    };

    if (!use_hexadecapole) {
        const auto images =
            point_magnifier.binary_images(abs_sep, abs_q, source_d);
        // One quintic image solve followed by one lens-map/Jacobian evaluation
        // per physical image.  These are actual point-driver work counts, not
        // availability sentinels; the caller adds its own primal solve work.
        out.diagnostics.root_solve_count = 1;
        out.diagnostics.lens_evaluation_count = static_cast<int>(images.size());
        const Jet mag_j = binary_point_gradient(lens, dm_dq, da_ds, images);
        // Report the reconstruction's own value so it is exactly the function
        // whose derivative this row carries (see the deep driver above).
        if (std::isfinite(mag_j.value) && mag_j.value > 0.0) {
            out.magnification = mag_j.value;
        }
        for (std::size_t p = 0; p < 5; ++p) out.jacobian[p] = mag_j.derivative[p];
        out.success = true;
        out.grad_reliable = true;
        return out;
    }

    // 13-point hexadecapole stencil (mirrors hexadecapole_binary): centre, the
    // rho ring at 0/90/180/270 deg, the rho/2 ring, and the rho ring at the
    // 45-deg diagonals.
    constexpr double kSqrtHalf = 0.70710678118654752440;
    const Jet a0 = mag_at(0.0, 0.0);
    const Jet a1_plus =
        0.25 * (mag_at(1.0, 0.0) + mag_at(0.0, 1.0)
                + mag_at(-1.0, 0.0) + mag_at(0.0, -1.0))
        - a0;
    const Jet a2_plus =
        0.25 * (mag_at(0.5, 0.0) + mag_at(0.0, 0.5)
                + mag_at(-0.5, 0.0) + mag_at(0.0, -0.5))
        - a0;
    const Jet a1_cross =
        0.25 * (mag_at(kSqrtHalf, kSqrtHalf) + mag_at(-kSqrtHalf, kSqrtHalf)
                + mag_at(-kSqrtHalf, -kSqrtHalf) + mag_at(kSqrtHalf, -kSqrtHalf))
        - a0;
    const Jet a2rho2 = (16.0 * a2_plus - a1_plus) / 3.0;
    const Jet a4rho4 = 0.5 * (a1_plus + a1_cross) - a2rho2;

    const double denominator = 15.0 - 5.0 * c - 3.0 * d;
    const double gamma = denominator != 0.0 ? 10.0 * c / denominator : 0.0;
    const double lambda = denominator != 0.0 ? 12.0 * d / denominator : 0.0;
    const Jet mag_j = a0
        + 0.5 * a2rho2 * (1.0 - 0.2 * gamma - lambda / 9.0)
        + a4rho4 / 3.0 * (1.0 - 11.0 * gamma / 35.0 - 7.0 * lambda / 39.0);

    if (std::isfinite(mag_j.value) && mag_j.value > 0.0) {
        out.magnification = mag_j.value;
    }
    for (std::size_t p = 0; p < 5; ++p) out.jacobian[p] = mag_j.derivative[p];
    out.success = true;
    out.grad_reliable = true;
    return out;
}

AlgebraicBoundaryJacobian algebraic_boundary_point_jacobian(
    const std::array<double, 5>& params,
    const FrozenLensBranch& branch,
    const std::vector<SourcePosition>& frozen_images,
    double authoritative_magnification)
{
    std::vector<BinaryImage> images;
    images.reserve(frozen_images.size());
    for (const auto& position : frozen_images) {
        images.push_back({position, 0.0});
    }
    return point_jacobian_from_images(params, branch, images, authoritative_magnification);
}

AlgebraicBoundaryJacobian point_jacobian_from_images(
    const std::array<double, 5>& params,
    const FrozenLensBranch& branch,
    const std::vector<BinaryImage>& images,
    double authoritative_magnification)
{
    AlgebraicBoundaryJacobian out;
    out.magnification = authoritative_magnification;
    out.primal_magnification = authoritative_magnification;
    out.primal_success = std::isfinite(authoritative_magnification) &&
        authoritative_magnification > 0.0;
    if (!out.primal_success || images.empty()) {
        out.unsafe_reason = images.empty()
            ? "point-source image set is empty"
            : "point-source magnification is not finite and positive";
        return out;
    }

    const auto lens = make_geometry<double>(params, branch);
    const double sign = branch.q_below_one ? -1. : 1.;
    const double inv = 1. / (1. + params[3]);
    const Jet mag_j = binary_point_gradient(lens, sign*inv*inv, sign*branch.separation_sign, images);
    if (!std::isfinite(mag_j.value) || mag_j.value <= 0.0) {
        out.unsafe_reason = "point-source ForwardJet reconstruction is invalid";
        return out;
    }
    for (std::size_t p = 0; p < 5; ++p) {
        if (!std::isfinite(mag_j.derivative[p])) {
            out.unsafe_reason = "point-source ForwardJet derivative is invalid";
            return out;
        }
        out.jacobian[p] = mag_j.derivative[p];
    }
    out.success = true;
    out.grad_reliable = true;
    out.diagnostics.lens_evaluation_count =
        static_cast<int>(images.size());
    return out;
}

}  // namespace lcbinint::magnification::autodiff
