#pragma once

#include "lcbinint/magnification/algebraic_boundary_autodiff.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace lcbinint::magnification::autodiff {

// Lens derivatives are finite Cartesian products. Keep the two coordinates
// explicit so real contractions do not compute unused imaginary components.
// Nonfinite derivatives are rejected by the enclosing Jacobian checks.
namespace image_math {
using C = std::complex<double>;
inline double real_product(C a,C b)
{
    return a.real()*b.real()-a.imag()*b.imag();
}
inline C product(C a,C b)
{
    return {real_product(a,b),a.real()*b.imag()+a.imag()*b.real()};
}
} // namespace image_math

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
    const BinaryQuadrupoleImages& images)
{
    using namespace image_math;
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
    for (int i=0; i<images.count; ++i) {
        const auto& image = images.images[i];
        const C u = image.u, v = image.v;
        const C u2 = product(u,u), v2 = product(v,v), u3 = product(u2,u), v3 = product(v2,v);
        const C u4 = product(u2,u2), v4 = product(v2,v2), u5 = product(u4,u), v5 = product(v4,v);
        const C f2 = image.f2, f3 = image.f3, f4 = -24.*(mass*u5+other*v5);
        const C k = image.k, k2 = product(k,k), k3 = product(k2,k);
        const double J = image.determinant;
        const double mu = 1./std::abs(J);
        const double h = 6.-6.*J+J*J;
        const double f2_sq = std::norm(f2), f3_real = real_product(f3,k2);
        const double numerator = image.numerator;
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
        const C dnum_dk = product(product(-18.*f2,f2),k2)-product(4.*J*f3,k);
        const C w1 = (2.*mu/J)*k + scale*(std::conj(dnum_dk)-
            2.*(dnum_dJ-5.*numerator/J)*k);
        const C w2 = scale*(2.*h*std::conj(f2)-product(12.*f2,k3));
        const C w3 = (-2.*scale*J)*k2;
        const C root_weight = product(w1,f2)+product(w2,f3)+product(w3,f4);

        // Inverting the lens map sends a source displacement b to
        // dz=(b-k*conj(b))/J. Contract the root variation just once.
        const C source_weight = (root_weight-std::conj(product(root_weight,k)))/J;
        out.jacobian[0] += source_weight.real();
        out.jacobian[1] -= source_weight.imag();
        out.jacobian[3] += dm*(real_product(source_weight,a+std::conj(u-v))+
            real_product(w1,u2-v2)-real_product(2.*w2,u3-v3)+real_product(6.*w3,u4-v4));
        out.jacobian[4] += (da*mass)*(real_product(source_weight,1.+std::conj(u2))+
            real_product(2.*w1,u3)-real_product(6.*w2,u4)+real_product(24.*w3,u5));
    }
    out.jacobian[2] = 2.*rho_weight*curvature;
    out.magnification = point+disk_weight*curvature;
    out.primal_magnification = out.magnification;
    out.primal_success = images.count > 0 && std::isfinite(out.magnification) &&
        out.magnification > 0.;
    out.success = out.primal_success && std::all_of(out.jacobian.begin(),out.jacobian.end(),
        [](double x) {return std::isfinite(x);});
    out.grad_reliable = out.success;
    out.diagnostics.lens_evaluation_count = images.count;
    if (!out.success) {
        out.unsafe_reason = "nonfinite binary quadrupole or unresolved image set";
        out.jacobian.fill(std::numeric_limits<double>::quiet_NaN());
    }
    return out;
}

}  // namespace lcbinint::magnification::autodiff
