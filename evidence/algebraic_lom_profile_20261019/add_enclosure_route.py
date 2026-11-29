from pathlib import Path
p=Path('src/lcbinint/magnification/finite_source_magnifier.cpp');s=p.read_text();Path('evidence/algebraic_lom_profile_20261019/candidate2.cpp').write_text(s)
a=s.index('    double sampled_dist = binary_sampled_caustic_distance(',s.index('FiniteSourceResult FiniteSourceMagnifier::binary_mag('));b=s.index('    caustic_distance_out = refined_dist;',a)
block=s[a:b];block=block.replace('    double refined_dist = binary_caustic_distance(','    refined_dist = binary_caustic_distance(')
s=s[:a]+'''    const double proved_clearance = use_algebraic_boundary
        ? binary_caustic_clearance_lower_bound(
            separation, mass_ratio, source, 0.25*source_radius) : 0.0;
    double refined_dist = proved_clearance;
    if (!(proved_clearance > std::max(10.0, settings_.hex_threshold)*source_radius)) {
'''+block+'''    }
'''+s[b:]
p.write_text(s)
