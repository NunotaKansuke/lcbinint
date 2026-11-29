from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/seeded_radial_frontier_value.hpp');s=p.read_text().replace('#include <limits>', '#include "lcbinint/magnification/binary_local_seeds.hpp"\n\n#include <limits>')
s=s.replace('const auto positions = regular ? result.center_images : finite.cached_binary_image_seeds(','''const auto positions = [&]() {
        if(regular)return result.center_images;
        if(!finite.has_binary_caustic_geometry(separation,mass_ratio)) {
            auto local=magnification::detail::binary_local_image_seeds(
                separation,mass_ratio,source,source_radius);
            if(local.completed) {
                auto positions=result.center_images;
                positions.insert(positions.end(),local.seeds.begin(),local.seeds.end());
                result.support_proven=true;
                return positions;
            }
        }
        return finite.cached_binary_image_seeds(''')
s=s.replace('&result.support_proven, true);','&result.support_proven, true);\n    }();')
p.write_text(s)
