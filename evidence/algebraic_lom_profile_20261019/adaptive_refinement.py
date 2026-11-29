from pathlib import Path
s=Path('src/lcbinint/magnification/finite_source_magnifier.cpp').read_text()
a=s.index('bool continue_critical_roots(')
s=s[:a]+'''double refined_binary_caustic_clearance(
    double separation, double mass_ratio, SourcePosition source, double source_radius)
{
    struct Cover {
        double separation = 0.0, q = 0.0, width = 0.0;
        std::vector<detail::CausticEnclosureDisk> disks;
    };
    thread_local Cover cache;
    const double padding = 256.0*std::numeric_limits<double>::epsilon()*
        (1.0+std::abs(separation)+std::abs(cache.separation));
    if (cache.q != mass_ratio ||
        !(separation == cache.separation ||
          std::abs(separation-cache.separation)+padding <= cache.width)) {
        cache.separation = separation; cache.q = mass_ratio;
        cache.width = std::min(0.25*source_radius,0.001*std::abs(separation));
        cache.disks = detail::build_binary_caustic_enclosure(
            separation,mass_ratio,4,512,cache.width);
        if (cache.disks.empty() && cache.width > 0.0) {
            cache.width *= 0.125;
            cache.disks = detail::build_binary_caustic_enclosure(
                separation,mass_ratio,4,512,cache.width);
        }
        if (cache.disks.empty()) {
            cache.width = 0.0;
            cache.disks = detail::build_binary_caustic_enclosure(separation,mass_ratio,4,512);
        }
    }
    return detail::binary_caustic_enclosure_clearance(cache.disks,source);
}

'''+s[a:]
a=s.index('    const auto mapper = make_binary_lens_mapper(separation, mass_ratio);',s.index('std::vector<SourcePosition> FiniteSourceMagnifier::cached_binary_image_seeds('))
s=s[:a]+'''    if (source_radius > 0.0 && refined_binary_caustic_clearance(
            separation,mass_ratio,source,source_radius) > source_radius) {
        std::vector<SourcePosition> seeds;
        if (center_image_seeds != nullptr) seeds = *center_image_seeds;
        else for (const auto& image : point_magnifier.binary_images(separation,mass_ratio,source))
            seeds.push_back(image.position);
        if (support_proven != nullptr) *support_proven = true;
        return seeds;
    }

'''+s[a:]
s=s.replace('''    const double proved_clearance = use_algebraic_boundary''','''    double proved_clearance = use_algebraic_boundary''')
a=s.index('    double refined_dist = proved_clearance;',s.index('FiniteSourceResult FiniteSourceMagnifier::binary_mag('))
s=s[:a]+'''    if (use_algebraic_boundary &&
        !(proved_clearance > std::max(10.0,settings_.hex_threshold)*source_radius))
        proved_clearance = std::max(proved_clearance,refined_binary_caustic_clearance(
            separation,mass_ratio,source,source_radius));
'''+s[a:]
Path('evidence/algebraic_lom_profile_20261019/adaptive-candidate.cpp').write_text(s)
