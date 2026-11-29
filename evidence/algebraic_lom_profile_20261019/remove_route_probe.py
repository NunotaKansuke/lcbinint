from pathlib import Path
p=Path('src/lcbinint/magnification/finite_source_magnifier.cpp');s=p.read_text();old=Path('evidence/algebraic_lom_profile_20261019/before-finite.cpp').read_text()
a=s.index('    const double proved_clearance = use_algebraic_boundary',s.index('FiniteSourceResult FiniteSourceMagnifier::binary_mag('));b=s.index('    caustic_distance_out = refined_dist;',a)
x=old.index('    double sampled_dist = binary_sampled_caustic_distance(',old.index('FiniteSourceResult FiniteSourceMagnifier::binary_mag('));y=old.index('    caustic_distance_out = refined_dist;',x)
s=s[:a]+old[x:y]+s[b:];p.write_text(s)
