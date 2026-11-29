from pathlib import Path
p=Path('src/lcbinint/magnification/binary_caustic_enclosure.hpp');s=p.read_text();a=s.index('inline std::vector<CausticEnclosureDisk> build_binary_caustic_enclosure(');b=s.index('\ninline double binary_caustic_enclosure_clearance(',a);old=s[a:b]
prefix=old[old.index('    const double s ='):old.index('    struct Interval')].replace('    constexpr double pi = 3.14159265358979323846;\n','')
body=old[old.index('        const Complex phase ='):old.index('        if (enclosed) {')];body=''.join(line[4:] if line.startswith('    ') else line for line in body.splitlines(True));body=body.replace('interval.center','phase_center').replace('interval.half_width','phase_half_width')
helper='''inline std::vector<CausticEnclosureDisk> cover_binary_caustic_phase(
    double separation, double mass_ratio, double phase_center, double phase_half_width,
    double separation_half_width)
{
'''+prefix+'''    math::PolynomialRootSolver solver;
'''+body+'''    if (!enclosed) return {};
    std::vector<CausticEnclosureDisk> cover(disks.begin(),disks.end());
    for (const auto& disk:disks) cover.push_back({{disk.first.x,-disk.first.y},disk.second});
    return cover;
}

inline std::vector<CausticEnclosureDisk> build_binary_caustic_enclosure(
    double separation, double mass_ratio, int max_depth = 4, int initial_intervals = 32,
    double separation_half_width = 0.0)
{
    if(initial_intervals<2 || initial_intervals%2!=0 || max_depth<0) return {};
    constexpr double pi=3.14159265358979323846;
    struct Interval {double center,half_width;int depth;};
    std::vector<Interval> pending;
    for(int k=initial_intervals/2-1;k>=0;--k)
        pending.push_back({2.0*pi*(k+0.5)/initial_intervals,pi/initial_intervals,0});
    std::vector<CausticEnclosureDisk> cover;
    while(!pending.empty()) {
        const auto interval=pending.back();pending.pop_back();
        const auto disks=cover_binary_caustic_phase(separation,mass_ratio,
            interval.center,interval.half_width,separation_half_width);
        if(!disks.empty()) cover.insert(cover.end(),disks.begin(),disks.end());
        else {
            if(interval.depth>=max_depth)return {};
            const double half=interval.half_width/2.0;
            pending.push_back({interval.center+half,half,interval.depth+1});
            pending.push_back({interval.center-half,half,interval.depth+1});
        }
    }
    return cover;
}
'''
s=s[:a]+helper+s[b:];p.write_text(s)
