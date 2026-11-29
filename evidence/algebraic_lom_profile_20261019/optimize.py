from pathlib import Path
p=Path('src/lcbinint/magnification/finite_source_magnifier.cpp');s=p.read_text();Path('evidence/algebraic_lom_profile_20261019/before-finite.cpp').write_text(s)
a=s.index('std::vector<std::vector<SourcePosition>> build_binary_critical_curves(');b=s.index('\nstd::vector<std::vector<SourcePosition>> map_binary_critical_curves_to_caustics',a)
s=s[:a]+'''bool continue_critical_roots(const std::vector<Complex>& c, std::vector<Complex>& roots)
{
    constexpr double tolerance = 128.0*std::numeric_limits<double>::epsilon();
    for (auto& z : roots) {
        bool converged = false;
        for (int iteration = 0; iteration < 8; ++iteration) {
            Complex value = c[4], derivative = 0.0;
            for (int j = 3; j >= 0; --j) {
                derivative = derivative*z + value;
                value = value*z + c[j];
            }
            double scale = std::abs(c[4]);
            for (int j = 3; j >= 0; --j) scale = scale*std::abs(z)+std::abs(c[j]);
            if (std::abs(value) <= tolerance*scale) { converged = true; break; }
            if (!(std::abs(derivative) > 0.0)) break;
            z -= value/derivative;
            if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) break;
        }
        if (!converged) return false;
    }
    // Small individual residuals alone do not exclude duplicate roots.
    // Reconstruct the complete quartic before accepting continuation.
    std::array<Complex, 5> reconstructed{};
    std::array<double, 5> envelope{};
    reconstructed[0] = c[4]; envelope[0] = std::abs(c[4]);
    int degree = 0;
    for (const auto z : roots) {
        for (int j = degree+1; j >= 0; --j) {
            reconstructed[j] = (j > 0 ? reconstructed[j-1] : Complex{}) -
                (j <= degree ? z*reconstructed[j] : Complex{});
            envelope[j] = (j > 0 ? envelope[j-1] : 0.0) +
                (j <= degree ? std::abs(z)*envelope[j] : 0.0);
        }
        ++degree;
    }
    for (int j = 0; j < 5; ++j)
        if (!(std::abs(reconstructed[j]-c[j]) <=
              tolerance*(std::abs(c[j])+envelope[j]))) return false;
    return true;
}

std::vector<std::vector<SourcePosition>> build_binary_critical_curves(
    double separation, double mass_ratio, int bins)
{
    struct PhaseRoots {
        double separation = 0.0, mass_ratio = 0.0;
        int bins = 0;
        std::vector<std::vector<Complex>> roots;
    };
    thread_local PhaseRoots previous;
    const bool warm = previous.bins == bins && previous.mass_ratio == mass_ratio &&
        std::abs(separation-previous.separation) < 0.01*std::abs(separation);
    if (!warm) previous.roots.assign(bins/2+1, {});
    math::PolynomialRootSolver solver;
    for (int i = 0; i <= bins/2; ++i) {
        const Complex phase = std::polar(1.0, 2.0*kPi*i/bins);
        const auto coefficients = critical_curve_polynomial_coefficients(separation, mass_ratio, phase);
        auto& roots = previous.roots[i];
        if (!warm || roots.size() != 4 || !continue_critical_roots(coefficients, roots))
            roots = solver.solve(coefficients).roots;
    }
    previous.separation = separation; previous.mass_ratio = mass_ratio; previous.bins = bins;
    std::vector<std::vector<SourcePosition>> branches(4);
    for (auto& branch : branches) branch.reserve(bins);
    for (int i = 0; i < bins; ++i) {
        const bool reflected = i > bins/2;
        const auto& roots = previous.roots[reflected ? bins-i : i];
        std::vector<SourcePosition> points; points.reserve(4);
        for (const auto z : roots) points.push_back({z.real(), reflected ? -z.imag() : z.imag()});
        append_tracked_caustic_points(branches, std::move(points));
    }
    return merge_tracked_phase_branches(std::move(branches));
}
''' +s[b:]
s=s.replace('''        caustic_cache_grid_.assign(
            static_cast<std::size_t>(caustic_cache_grid_size_ * caustic_cache_grid_size_), {});''','''        caustic_cache_grid_.resize(
            static_cast<std::size_t>(caustic_cache_grid_size_ * caustic_cache_grid_size_));
        for (auto& cell : caustic_cache_grid_) cell.clear();''')
s=s.replace('''        caustic_cache_branch_grid_.assign(
            static_cast<std::size_t>(caustic_cache_grid_size_ * caustic_cache_grid_size_), {});''','''        caustic_cache_branch_grid_.resize(
            static_cast<std::size_t>(caustic_cache_grid_size_ * caustic_cache_grid_size_));
        for (auto& cell : caustic_cache_branch_grid_) cell.clear();''')
p.write_text(s)
