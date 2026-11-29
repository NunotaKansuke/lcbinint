#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "lcbinint/magnification/probe_diagnostics.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace lcbinint;
using namespace lcbinint::magnification;

namespace {

struct Measurement {
    double magnification = 0.0;
    double indicator = 0.0;
    double angular_error = 0.0;
    double radial_error = 0.0;
    bool met = false;
    std::size_t maps = 0;
    std::size_t columns = 0;
    std::size_t angular_refinements = 0;
    std::size_t radial_refinements = 0;
    std::size_t reused_columns = 0;
    int angular_depth = 0;
    std::string stop_reason;
};

struct RequestScope {
    AdaptivePolarRequest* previous;

    explicit RequestScope(AdaptivePolarRequest& request)
        : previous(adaptive_polar_request())
    {
        adaptive_polar_request() = &request;
    }

    ~RequestScope()
    {
        adaptive_polar_request() = previous;
    }
};

Measurement evaluate(
    const FiniteSourceMagnifier& magnifier,
    double separation,
    double native_mass_ratio,
    SourcePosition source,
    double rho,
    double point_magnification,
    const std::vector<SourcePosition>& seeds,
    const PointSourceMagnifier& point_magnifier,
    double relative_target,
    double absolute_flux)
{
    AdaptivePolarRequest request;
    request.relative_tolerance = relative_target;
    request.absolute_tolerance = relative_target * absolute_flux;
    request.initial_angular_ratio = 256.0;
    request.budget = 1000000;
    RequestScope scope(request);

    const auto result = magnifier.binary_mag_preplanned(
        separation,
        native_mass_ratio,
        source,
        rho,
        point_magnification,
        FiniteSourceMethod::inverse_ray_polar,
        4,
        &seeds,
        &point_magnifier);
    if (!request.executed) {
        throw std::runtime_error("adaptive polar controller was not executed");
    }
    if (std::isfinite(result.magnification) &&
        (result.converged != request.met ||
         result.error_estimate != request.error_indicator ||
         result.refinement_level != request.largest_angular_depth)) {
        throw std::runtime_error("FiniteSourceResult disagrees with the polar controller state");
    }

    return {
        result.magnification,
        request.error_indicator,
        request.angular_error,
        request.radial_error,
        request.met,
        request.maps,
        request.columns,
        request.angular_refinements,
        request.radial_refinements,
        request.reused_columns,
        request.largest_angular_depth,
        request.stop_reason,
    };
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "usage: polar_adaptive_six_panel_runner INPUT.tsv OUTPUT.tsv\n";
        return 2;
    }

    std::ifstream input(argv[1]);
    std::ofstream output(argv[2]);
    if (!input || !output) {
        std::cerr << "could not open input or output\n";
        return 2;
    }

    output << "sample_id\ttarget\tmagnification\tms\tconverged\tindicator"
              "\tangular_error\tradial_error\tmaps\tcolumns\tangular_refinements"
              "\tradial_refinements\treused_columns\tangular_depth\tstop_reason\n"
           << std::setprecision(17);

    std::string line;
    while (std::getline(input, line)) {
        int sample_id = -1;
        double separation = 0.0;
        double q = 0.0;
        double rho = 0.0;
        double x = 0.0;
        double y = 0.0;
        double limb_darkening = 0.0;
        std::istringstream fields(line);
        if (!(fields >> sample_id >> separation >> q >> rho >> x >> y >> limb_darkening)) {
            continue;
        }

        try {
            const SourcePosition source{x, y};
            PointSourceMagnifier point_magnifier;
            const auto images = point_magnifier.binary_images(
                separation, 1.0 / q, source);
            double point_magnification = 0.0;
            std::vector<SourcePosition> seeds;
            seeds.reserve(images.size());
            for (const auto& image : images) {
                point_magnification += 1.0 / std::abs(image.jacobian_determinant);
                seeds.push_back(image.position);
            }

            FiniteSourceSettings settings;
            settings.source_bins = 4;
            settings.polar_source_bins = 4;
            settings.caustic_bins = 1400;
            settings.grid_ratio = 4.0;
            settings.polar_grid_ratio = 4.0;
            settings.finite_mode = 1;
            settings.kinji_threshold = 0.0;
            settings.hex_threshold = 0.0;
            settings.adaptive_hex_threshold = 0.0;
            settings.limb_darkening_c = limb_darkening;
            settings.limb_darkening_d = 0.0;
            settings.automatic_source_bins = false;
            settings.max_source_bins = 4;
            const FiniteSourceMagnifier magnifier(settings);
            const double absolute_flux =
                std::acos(-1.0) * rho * rho * (1.0 - limb_darkening / 3.0);

            for (double target : {1.0e-3, 1.0e-4}) {
                // Warm the exact target request so fixed caustic/support setup is
                // outside the timed region, matching the Cartesian six-panel run.
                (void)evaluate(
                    magnifier, separation, 1.0 / q, source, rho,
                    point_magnification, seeds, point_magnifier, target,
                    absolute_flux);

                std::array<double, 3> times{};
                Measurement measured;
                for (double& milliseconds : times) {
                    const auto start = std::chrono::steady_clock::now();
                    measured = evaluate(
                        magnifier, separation, 1.0 / q, source, rho,
                        point_magnification, seeds, point_magnifier, target,
                        absolute_flux);
                    milliseconds = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start).count();
                }
                std::sort(times.begin(), times.end());
                output << sample_id << '\t' << target << '\t'
                       << measured.magnification << '\t' << times[1] << '\t'
                       << (measured.met ? 1 : 0) << '\t' << measured.indicator << '\t'
                       << measured.angular_error << '\t' << measured.radial_error << '\t'
                       << measured.maps << '\t' << measured.columns << '\t'
                       << measured.angular_refinements << '\t'
                       << measured.radial_refinements << '\t'
                       << measured.reused_columns << '\t' << measured.angular_depth
                       << '\t' << measured.stop_reason << '\n';
                output.flush();
            }
        } catch (const std::exception& error) {
            std::cerr << sample_id << ' ' << error.what() << '\n';
            for (double target : {1.0e-3, 1.0e-4}) {
                output << sample_id << '\t' << target
                       << "\tnan\tnan\t0\tinf\tinf\tinf\t0\t0\t0\t0\t0\texception\n";
            }
            output.flush();
        }
    }
    return 0;
}
