// Split critical points by their distance r2 to the lighter pole at zero.
// For r2>=R, |1-m1/r1^2|<=m2/r2^2 gives
//   |w-a*m2| <= m2*(s+2R)/R^2.
// For r2<=R<s, r1>=s-R and m2/r2^2<=1+m1/(s-R)^2 give
//   |w-(m1/a-a*m1)| <= R+sqrt(m2)*sqrt(1+m1/(s-R)^2)
//                              +m1*R/(s*(s-R)).
// Every caustic is therefore inside the union of these two disks. Intersect
// three dyadic choices of R by taking the largest clearance lower bound.
inline double binary_caustic_disk_clearance(
    double separation, double mass_ratio, SourcePosition source)
{
    const double s = std::abs(separation), q_input = std::abs(mass_ratio);
    if (!(s > 0.0 && q_input > 0.0) || !std::isfinite(s) ||
        !std::isfinite(q_input) || !std::isfinite(source.x) ||
        !std::isfinite(source.y)) return 0.0;
    const double q = std::min(q_input, 1.0/q_input);
    const double m1 = 1.0/(1.0+q), m2 = q*m1;
    const double a = q_input < 1.0 ? -s : s;
    const double center1 = a*m2, center2 = m1/a-a*m1;
    const double distance1 = std::hypot(source.x-center1, source.y);
    const double distance2 = std::hypot(source.x-center2, source.y);
    double clearance = 0.0;
    for (double fraction : {0.125, 0.25, 0.5}) {
        const double radius = fraction*s, gap = s-radius;
        const double cover1 = m2*(s+2.0*radius)/(radius*radius);
        const double cover2 = radius + std::sqrt(m2)*std::hypot(1.0, std::sqrt(m1)/gap)
            + m1*radius/(s*gap);
        if (!(std::isfinite(cover1) && std::isfinite(cover2) &&
              std::isfinite(distance1) && std::isfinite(distance2))) continue;
        const double roundoff = 1024.0*std::numeric_limits<double>::epsilon()*
            (1.0+std::abs(center1)+std::abs(center2)+distance1+distance2+cover1+cover2);
        clearance = std::max(clearance, std::min(distance1-cover1, distance2-cover2)-roundoff);
    }
    return clearance;
}

