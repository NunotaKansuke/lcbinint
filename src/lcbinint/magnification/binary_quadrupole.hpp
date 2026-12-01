#pragma once

#include "lcbinint/magnification/algebraic_boundary_autodiff.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace lcbinint::magnification::autodiff {

// Ratio of the brightness-weighted radial second moment to the uniform-disk
// moment for I(mu) = 1-c+c*mu.
inline double binary_quadrupole_limb_factor(double c)
{
    return (1.-7.*c/15.)/(1.-c/3.);
}

// On a caustic-free disk the quadratic term is rho² * factor * Laplacian(mu)/8.
// Differentiate its signed image sum in the same native frame as binary_images.
// All five partials share the center images and the lens derivatives through f''''.
// Like binary_images, the native separation uses its magnitude. The returned
// separation partial is with respect to |separation|.
inline AlgebraicBoundaryJacobian binary_quadrupole_jacobian(
    double separation, double mass_ratio, double rho, double c,
    const std::vector<BinaryImage>& images)
{
    using C = std::complex<double>;
    AlgebraicBoundaryJacobian out;
    const bool reflected = mass_ratio < 1.;
    const double q = reflected ? mass_ratio : 1./mass_ratio;
    const double da = reflected ? -1. : 1.;
    const double a = da*std::abs(separation);
    const double mass = 1./(1.+q), other = q*mass;
    const double inv_total = 1./(1.+mass_ratio);
    const double dm = da*inv_total*inv_total;
    const double factor = binary_quadrupole_limb_factor(c);
    const double rho_weight = rho*factor;
    const double disk_weight = rho*rho_weight;
    double point = 0., curvature = 0.;
    for (const auto& image : images) {
        const C z(image.position.x,image.position.y);
        const C u = 1./(z-a), v = 1./z;
        const C u2 = u*u, v2 = v*v, u3 = u2*u, v3 = v2*v;
        const C u4 = u2*u2, v4 = v2*v2, u5 = u4*u, v5 = v4*v;
        const C f1 = mass*u2+other*v2, f2 = -2.*(mass*u3+other*v3);
        const C f3 = 6.*(mass*u4+other*v4), f4 = -24.*(mass*u5+other*v5);
        const C k = std::conj(f1), k2 = k*k, k3 = k2*k;
        const double J = 1.-std::norm(f1);
        const double mu = 1./std::abs(J);
        const double h = 6.-6.*J+J*J;
        const double f2_sq = std::norm(f2), f3_real = (f3*k2).real();
        const double numerator = f2_sq*h-6.*(f2*f2*k3).real()-2.*J*f3_real;
        const double J2 = J*J;
        const double denominator = std::abs(J*J2*J2);
        const double coefficient = .5*numerator/denominator;
        point += mu;
        curvature += coefficient;

        // The differential of mu + disk_weight*coefficient has the form
        // Re(w1*df1 + w2*df2 + w3*df3). Include dJ = -2 Re(k*df1)
        // and differentiation of |J|^-5 before propagating through the root.
        const double scale = .5*disk_weight/denominator;
        const double dnum_dJ = f2_sq*(2.*J-6.)-2.*f3_real;
        const C dnum_dk = -18.*f2*f2*k2-4.*J*f3*k;
        const C w1 = (2.*mu/J)*k + scale*(std::conj(dnum_dk)-
            2.*(dnum_dJ-5.*numerator/J)*k);
        const C w2 = scale*(2.*h*std::conj(f2)-12.*f2*k3);
        const C w3 = (-2.*scale*J)*k2;
        const C root_weight = w1*f2+w2*f3+w3*f4;

        // Inverting the lens map sends a source displacement b to
        // dz=(b-k*conj(b))/J. Contract the root variation just once.
        const C source_weight = (root_weight-std::conj(root_weight*k))/J;
        out.jacobian[0] += source_weight.real();
        out.jacobian[1] -= source_weight.imag();
        out.jacobian[3] += dm*(source_weight*(a+std::conj(u-v))+
            w1*(u2-v2)-2.*w2*(u3-v3)+6.*w3*(u4-v4)).real();
        out.jacobian[4] += (da*mass)*(source_weight*(1.+std::conj(u2))+
            2.*w1*u3-6.*w2*u4+24.*w3*u5).real();
    }
    out.jacobian[2] = 2.*rho_weight*curvature;
    out.magnification = point+disk_weight*curvature;
    out.primal_magnification = out.magnification;
    out.primal_success = !images.empty() && std::isfinite(out.magnification) &&
        out.magnification > 0.;
    out.success = out.primal_success && std::all_of(out.jacobian.begin(),out.jacobian.end(),
        [](double x) {return std::isfinite(x);});
    out.grad_reliable = out.success;
    out.diagnostics.lens_evaluation_count = static_cast<int>(images.size());
    if (!out.success) {
        out.unsafe_reason = "nonfinite binary quadrupole or unresolved image set";
        out.jacobian.fill(std::numeric_limits<double>::quiet_NaN());
    }
    return out;
}

}  // namespace lcbinint::magnification::autodiff
