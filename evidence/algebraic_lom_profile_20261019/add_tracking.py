from pathlib import Path
p=Path('src/lcbinint/magnification/finite_source_magnifier.cpp');s=p.read_text();Path('evidence/algebraic_lom_profile_20261019/candidate1.cpp').write_text(s)
needle='''        std::array<int, 4> perm {0, 1, 2, 3}, best_perm = perm;'''
insert='''        std::array<int, 4> nearest{};
        unsigned used = 0;
        bool distinct = true;
        for (int i = 0; i < 4; ++i) {
            double closest = std::numeric_limits<double>::infinity();
            for (int j = 0; j < 4; ++j) {
                const double cost = distance_squared(branches[i].back(), points[j]);
                if (cost < closest) { closest = cost; nearest[i] = j; }
            }
            const unsigned bit = 1u << nearest[i];
            if (used & bit) distinct = false;
            used |= bit;
        }
        // Distinct row minima attain the assignment's global lower bound.
        if (distinct) {
            for (int i = 0; i < 4; ++i) branches[i].push_back(points[nearest[i]]);
            return;
        }
'''
assert s.count(needle)==1;s=s.replace(needle,insert+needle);p.write_text(s)
