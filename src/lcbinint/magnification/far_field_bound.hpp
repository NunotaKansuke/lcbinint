#pragma once
#include "lcbinint/types.hpp"
#include <algorithm>
#include <cmath>

namespace lcbinint::magnification {
// Lower bounds from projections onto the axes and diagonal unit vectors.
inline double projected_distance(SourcePosition p)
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
inline double far_field_excess_bound(double distance, double separation, double radius)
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

}
