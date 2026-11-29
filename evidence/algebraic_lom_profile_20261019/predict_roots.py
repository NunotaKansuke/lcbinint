from pathlib import Path
p=Path('src/lcbinint/magnification/finite_source_magnifier.cpp');s=Path('evidence/algebraic_lom_profile_20261019/candidate3.cpp').read_text()
s=s.replace('''    for (auto& z : roots) {''','''    std::array<double, 5> coefficient_sizes;
    for (int j = 0; j < 5; ++j) coefficient_sizes[j] = std::abs(c[j]);
    for (auto& z : roots) {''',1)
s=s.replace('''            double scale = std::abs(c[4]);
            for (int j = 3; j >= 0; --j) scale = scale*std::abs(z)+std::abs(c[j]);''','''            const double z_size = std::abs(z);
            double scale = coefficient_sizes[4];
            for (int j = 3; j >= 0; --j) scale = scale*z_size+coefficient_sizes[j];''')
s=s.replace('''            z -= value/derivative;''','''            const double denominator = std::norm(derivative);
            if (!(denominator > 0.0 && std::isfinite(denominator))) return false;
            z -= Complex((value.real()*derivative.real()+value.imag()*derivative.imag())/denominator,
                         (value.imag()*derivative.real()-value.real()*derivative.imag())/denominator);''',1)
s=s.replace('''    for (const auto z : roots) {
        for (int j = degree+1;''','''    for (const auto z : roots) {
        const double z_size = std::abs(z);
        for (int j = degree+1;''',1).replace('''(j <= degree ? std::abs(z)*envelope[j] : 0.0);''','''(j <= degree ? z_size*envelope[j] : 0.0);''',1)
s=s.replace('''        std::vector<std::vector<Complex>> roots;
    };''','''        std::vector<std::vector<Complex>> roots;
        std::vector<std::array<std::array<Complex, 4>, 4>> predictors;
    };''',1)
a=s.index('    const bool warm = previous.bins == bins',s.index('build_binary_critical_curves('));b=s.index('    std::vector<std::vector<SourcePosition>> branches(4);',a)
s=s[:a]+'''    const bool warm = previous.bins == bins && previous.mass_ratio == mass_ratio &&
        std::abs(separation-previous.separation) < 0.001*std::abs(separation);
    if (!warm) {
        previous.roots.assign(bins/2+1, {});
        previous.predictors.resize(bins/2+1);
    }
    const double sign = std::abs(mass_ratio) < 1.0 ? -1.0 : 1.0;
    const double delta = sign*(std::abs(separation)-std::abs(previous.separation));
    const double a = sign*std::abs(separation);
    const double q = std::min(std::abs(mass_ratio),1.0/std::abs(mass_ratio));
    const double m1 = 1.0/(1.0+q), m2 = q*m1;
    math::PolynomialRootSolver solver;
    for (int i = 0; i <= bins/2; ++i) {
        const Complex phase = std::polar(1.0, 2.0*kPi*i/bins);
        const auto coefficients = critical_curve_polynomial_coefficients(separation, mass_ratio, phase);
        auto& roots = previous.roots[i];
        if (warm) {
            roots.resize(4);
            for (int j = 0; j < 4; ++j) {
                const auto& c = previous.predictors[i][j];
                roots[j] = ((c[3]*delta+c[2])*delta+c[1])*delta+c[0];
            }
        }
        if (!warm || !continue_critical_roots(coefficients, roots))
            roots = solver.solve(coefficients).roots;
        if (!warm && roots.size() == 4) for (int j = 0; j < 4; ++j) {
            const auto z = roots[j], u = z-a, h = m2-phase*z*z;
            const auto hz = -2.0*phase*z, hzz = -2.0*phase;
            const auto pz = hz*u*u+2.0*h*u+2.0*m1*z;
            const auto pzz = hzz*u*u+4.0*hz*u+2.0*h+2.0*m1;
            const auto pza = -2.0*hz*u-2.0*h;
            const auto first = 2.0*h*u/pz;
            const auto second = -(pzz*first*first+2.0*pza*first+2.0*h)/pz;
            const auto third = -((6.0*hzz*u+6.0*hz)*first*first*first +
                3.0*(-2.0*hzz*u-4.0*hz)*first*first+6.0*hz*first +
                3.0*(pzz*first+pza)*second)/pz;
            previous.predictors[i][j] = {z,first,second/2.0,third/6.0};
        }
    }
    // Predictors are only starting points. Every epoch still checks residuals
    // and the full reconstructed polynomial, with a cold-solve fallback.
    if (!warm) {
        previous.separation = separation; previous.mass_ratio = mass_ratio; previous.bins = bins;
    }
'''+s[b:]
p.write_text(s)
