from pathlib import Path
p=Path('src/lcbinint/magnification/finite_source_magnifier.cpp');s=p.read_text();Path('evidence/algebraic_lom_profile_20261019/candidate3.cpp').write_text(s)
s=s.replace('''            separation, mass_ratio, 4, 32, width);''','''            separation, mass_ratio, 4, 512, width);''')
s=s.replace('''caustic_enclosure_ = detail::build_binary_caustic_enclosure(separation, mass_ratio);''','''caustic_enclosure_ = detail::build_binary_caustic_enclosure(separation, mass_ratio, 4, 512);''')
a=s.index('    const auto mapper = make_binary_lens_mapper(separation, mass_ratio);',s.index('std::vector<SourcePosition> FiniteSourceMagnifier::cached_binary_image_seeds('))
s=s[:a]+'''    if (binary_caustic_clearance_lower_bound(
            separation, mass_ratio, source, 0.25*source_radius) > source_radius) {
        std::vector<SourcePosition> seeds;
        if (center_image_seeds != nullptr) seeds = *center_image_seeds;
        else for (const auto& image : point_magnifier.binary_images(separation, mass_ratio, source))
            seeds.push_back(image.position);
        if (support_proven != nullptr) *support_proven = true;
        return seeds;
    }

'''+s[a:]
# Indent the detailed-geometry fallback as a block.
a=s.index('    double sampled_dist = binary_sampled_caustic_distance(',s.index('FiniteSourceResult FiniteSourceMagnifier::binary_mag('));b=s.index('    }\n    caustic_distance_out = refined_dist;',a)
s=s[:a]+''.join('    '+line if line.strip() else line for line in s[a:b].splitlines(True))+s[b:]
p.write_text(s)
