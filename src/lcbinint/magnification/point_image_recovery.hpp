#pragma once

#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "SkowronGould.h"
#include <array>
#include <cmath>
#include <complex>
#include <quadmath.h>

namespace lcbinint::magnification::recovery {

// Rebuild the elimination polynomial before losing the low bits of a weak
// companion or a nearly aligned source. The ordinary root solver supplies
// guesses only. All accepted images solve the original two real equations.
using Real = __float128;
using Z = std::complex<Real>;
using Wide = std::complex<long double>;
inline Wide wide(Z x)
{
    return {static_cast<long double>(x.real()), static_cast<long double>(x.imag())};
}
using Poly = std::array<Wide, 11>;

inline Poly product(const Poly& a, const Poly& b)
{
    Poly out{};
    for (int i = 0; i <= 10; ++i) if (a[i] != Wide{})
        for (int j = 0; i+j <= 10; ++j) if (b[j] != Wide{})
            out[i+j] += a[i]*b[j];
    return out;
}

template<std::size_t N>
struct Lens {
    static_assert(N == 2 || N == 3);
    static constexpr int degree = N*N+1;
    std::array<Z,N> pole;
    std::array<Real,N> mass;
    Z source;

    // Q = product(z-a_i), P/Q = conj(source) + sum m_i/(z-a_i).
    // Substitute P/Q for conj(z) in the original lens equation.
    Poly polynomial(Z origin) const
    {
        std::array<Poly,N> factors{};
        auto omit = [&](std::size_t skip) {
            Poly p{Wide(1)};
            for (std::size_t i = 0; i < N; ++i)
                if (i != skip) p = product(p, factors[i]);
            return p;
        };
        for (std::size_t i = 0; i < N; ++i)
            factors[i] = {wide(origin-pole[i]), Wide(1)};
        const auto q = omit(N);
        Poly p{};
        for (std::size_t i = 0; i < N; ++i) {
            const auto other = omit(i);
            for (std::size_t j = 0; j < N; ++j) p[j] += static_cast<long double>(mass[i])*other[j];
        }
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j <= N; ++j)
                factors[i][j] = p[j] + std::conj(wide(source-pole[i]))*q[j];
        auto result = product({wide(origin-source), Wide(1)}, omit(N));
        for (std::size_t i = 0; i < N; ++i) {
            const auto other = product(q, omit(i));
            for (int j = 0; j <= degree; ++j) result[j] -= static_cast<long double>(mass[i])*other[j];
        }
        return result;
    }

    // Discard nonphysical polynomial roots before spending binary128
    // iterations on them. The iterations use pole-local offsets to retain
    // tiny images. This stage supplies guesses only.
    bool polish(Z& z, int owner) const
    {
        const Z center = pole[owner];
        Wide x = wide(z-center);
        const auto w = wide(source-center);
        std::array<Wide,N> offsets;
        for (std::size_t i = 0; i < N; ++i) offsets[i] = wide(center-pole[i]);
        for (int step = 0; step < 20; ++step) {
            Wide f = x-w, shear{};
            for (std::size_t k = 0; k < N; ++k) {
                const Wide d = x+offsets[k];
                const auto r2 = std::norm(d);
                if (r2 == 0) return true;  // Retry the input seed in binary128.
                const auto inv = static_cast<long double>(mass[k])/r2;
                f -= inv*d;
                shear += (inv/r2)*(d*d);
            }
            const auto det = 1-std::norm(shear);
            if (!std::isfinite(det) || std::abs(det) < 1.e-8L) return true;
            const Wide correction = (f-shear*std::conj(f))/det;
            x -= correction;
            if (std::norm(correction) < 1.e-28L || std::norm(f) < 1.e-34L) {
                z = center+Z(x.real(), x.imag());
                return true;
            }
        }
        return false;
    }

    bool refine(Z& z, Real& det, Real& residual) const
    {
        for (int step = 0; step < 20; ++step) {
            Z f = z-source, shear{};
            for (std::size_t k = 0; k < N; ++k) {
                const Z d = z-pole[k];
                const Real r2 = std::norm(d);
                if (r2 == 0) return false;
                const Real weight = mass[k]/r2;
                f -= weight*d;
                shear += (weight/r2)*(d*d);
            }
            det = 1-std::norm(shear);
            if (det == 0 || !finiteq(det)) return false;
            residual = std::norm(f);
            const Z correction = (f-shear*std::conj(f))/det;
            if (residual < 1.e-34 && std::norm(correction) < 1.e-40*(1+std::norm(z)))
                return true;
            z -= correction;
        }
        return false;
    }

    int nearest_pole(Z z) const
    {
        int owner = 0;
        for (std::size_t i = 1; i < N; ++i)
            if (std::norm(z-pole[i]) < std::norm(z-pole[owner])) owner = int(i);
        return owner;
    }

    std::vector<TripleImageCandidate> solve() const
    {
        std::vector<TripleImageCandidate> images;
        images.reserve(degree);
        std::array<Z,degree> accepted{};
        int index = 0;
        auto add = [&](Z z) {
            Real det, residual;
            if (images.size() == degree) return;
            if (!polish(z, nearest_pole(z))) return;
            const auto duplicate = [&] {
                const Real threshold = 1.e-34*(1+std::norm(z));
                for (std::size_t i = 0; i < images.size(); ++i)
                    if (std::norm(z-accepted[i]) < threshold) return true;
                return false;
            };
            if (duplicate() || !refine(z, det, residual) || duplicate()) return;
            const int owner = nearest_pole(z);
            const auto offset = z-pole[owner];
            accepted[images.size()] = z;
            images.push_back({{double(z.real()), double(z.imag())}, double(det),
                double(sqrtq(residual)), true, owner,
                {double(offset.real()), double(offset.imag())}});
            index += det > 0 ? 1 : -1;
        };
        // A pole-centred polynomial resolves the faint companion next to
        // that pole even when its displacement rounds away in global axes.
        for (std::size_t k = 0; k < N; ++k) {
            const auto coeff = polynomial(pole[k]);
            std::array<::complex,degree+1> c;
            std::array<::complex,degree> roots;
            for (int i = 0; i <= degree; ++i)
                c[i] = {double(coeff[i].real()), double(coeff[i].imag())};
            int n = degree;
            while (n && c[n].re == 0 && c[n].im == 0) --n;
            if (!n) continue;
            cmplx_roots_gen(roots.data(), c.data(), n, true, false);
            for (int i = 0; i < n; ++i)
                add(pole[k]+Z(roots[i].re, roots[i].im));
            if (images.size() == degree) break;
        }
        // The signed count is necessary but cannot exclude a missed pair.
        if (index != 1-int(N) || images.size() < N+1) return {};
        return images;
    }
};

} // namespace lcbinint::magnification::recovery
