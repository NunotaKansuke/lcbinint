from pathlib import Path
p=Path('tests/unit/test_core.cpp');s=p.read_text();Path('evidence/algebraic_lom_profile_20261019/before-test.cpp').write_text(s)
a=s.rindex('    return 0;')
s=s[:a]+'''    // Warm critical roots must reproduce all independent phase roots, including
    // odd phase counts, reciprocal masses and topology changes.
    for (int bins : {63, 64}) {
        lcbinint::magnification::FiniteSourceSettings settings;
        settings.caustic_bins = bins;
        lcbinint::magnification::FiniteSourceMagnifier finite(settings);
        for (double q_input : {1e-4, 0.1, 1.0, 10.0, 1e4}) {
            for (double s : {0.7, 0.700001, 1.999999, 2.0, 2.000001, 3.0, 0.7}) {
                const auto curves = finite.binary_critical_curve_branches(s, q_input);
                std::size_t count = 0;
                for (const auto& curve : curves) count += curve.size();
                if (count != static_cast<std::size_t>(4*bins)) return 98;
                const double q = std::min(q_input, 1.0/q_input);
                const double a = q_input < 1.0 ? -s : s;
                const double m1 = 1.0/(1.0+q), m2 = q*m1;
                for (int k = 0; k < bins; ++k) {
                    const auto phase = std::polar(1.0, 6.283185307179586*k/bins);
                    const auto roots = solver.solve({m2*a*a,-2.0*m2*a,
                        1.0-phase*a*a,2.0*phase*a,-phase});
                    for (const auto z : roots.roots) {
                        double nearest = std::numeric_limits<double>::infinity();
                        for (const auto& curve : curves) for (const auto pt : curve)
                            nearest = std::min(nearest,std::abs(z-lcbinint::Complex(pt.x,pt.y)));
                        if (!(nearest < 1e-7*(1.0+std::abs(z)))) return 99;
                    }
                }
            }
        }
    }

'''+s[a:];p.write_text(s)
