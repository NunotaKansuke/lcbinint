// Standalone regressions and a stream interface for the high-precision audit.
#include "lcbinint/magnification/point_source_magnifier.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace lcbinint;
using namespace lcbinint::magnification;

namespace {

struct Case {
    double s, q, x, y, r, q2, angle;
    int count;
    double flux;
};

// Independent 85-digit solutions from tests/diagnostics/point_image_audit.py.
// Include folds, a cusp, the high-magnification limit and near-pole images.
constexpr Case cases[] = {
    {.1, 1e-12, 1e-9, 1e-10, 0, 0, 0, 3, 995034308.070749},
    {2., 1e-7, 2e-7, 8e-8, 0, 0, 0, 3, 13925664.192274213},
    {2., 1e-12, 2.5e-13, -2e-14, 0, 0, 0, 5, 7220521961262.793},
    {50., 1e-12, 1e-12, 1e-13, 0, 0, 0, 3, 20416463993.861313},
    {1., .1, -.4514442772713431, -3e-13, 0, 0, 0, 3, 41022597.29624051},
    {2.5, .01, .01747346093213742, -.0008696560399619176, 0, 0, 0, 5, 7149615.574184868},
    {.8, .001, 1e-5, 2e-6, 1.5, 1e-9, .72, 6, 1896.1704468384246},
    {1., 1e-6, 1e-5, 2e-6, 1.5, 1e-12, .72, 4, 52786.536316784084},
    {1.2, .001, 1e-5, 2e-6, 1.5, 1e-12, .72, 6, 1097.398966168436},
};

void require(bool ok, const Case& p)
{
    if (ok) return;
    std::cerr << "Point image regression at s=" << p.s << " q=" << p.q
              << " q2=" << p.q2 << " x=" << p.x << " y=" << p.y << '\n';
    throw std::runtime_error("image count, parity or magnification mismatch");
}

template<class Candidates>
void inspect(const Case& p, const PointSourceResult& point, const Candidates& images)
{
    const bool stream = p.count == 0;
    if (stream) std::cout << point.magnification << ' ' << point.image_count;
    int count = 0, index = 0;
    double flux = 0.;
    for (const auto& image : images) if (image.physical) {
        ++count;
        index += image.jacobian_determinant > 0. ? 1 : -1;
        flux += 1./std::abs(image.jacobian_determinant);
        if (stream) std::cout << ' ' << image.position.x << ' ' << image.position.y
                              << ' ' << image.jacobian_determinant << ' ' << image.residual;
    }
    if (stream) {
        std::cout << '\n';
        return;
    }
    require(index == (p.q2 ? -2 : -1) && point.image_count == p.count &&
            count == p.count && std::abs(flux/p.flux-1.) < 1.e-6 &&
            std::abs(point.magnification/p.flux-1.) < 1.e-6, p);
}

void check(const Case& p)
{
    PointSourceMagnifier solver;
    const SourcePosition source{p.x, p.y};
    if (p.q2) {
        const auto geometry = model::make_triple_lens_geometry_vbm(p.s,p.q,p.r,p.angle,p.q2);
        const auto point = solver.triple_mag0(geometry, source);
        inspect(p, point, solver.triple_image_candidates(geometry, source));
    } else {
        const double q = 1./p.q;
        const auto point = solver.binary_mag0_cached(p.s, q, source);
        inspect(p, point, solver.binary_image_candidates(p.s, q, source));
        if (p.count) {
            const auto safety = solver.binary_safety_diagnostic_cached(p.s, q, source);
            require(safety.image_count == p.count &&
                    std::abs(safety.magnification/p.flux-1.) < 1.e-6, p);
            const auto derivative = solver.binary_mag0_with_derivatives_cached(p.s, q, source);
            require(std::abs(derivative.magnification/p.flux-1.) < 1.e-6, p);
            double value;
            std::vector<BinaryImage> images;
            solver.binary_mag0_batch(p.s, q, &source, &value, 1, &images);
            require(int(images.size()) == p.count && std::abs(value/p.flux-1.) < 1.e-6, p);
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::string(argv[1]) == "--probe") {
        std::cout << std::setprecision(17);
        Case p{};
        while (std::cin >> p.s >> p.q >> p.x >> p.y >> p.r >> p.q2 >> p.angle) check(p);
        return std::cin.eof() ? 0 : 1;
    }
    for (const auto& p : cases) check(p);
}
