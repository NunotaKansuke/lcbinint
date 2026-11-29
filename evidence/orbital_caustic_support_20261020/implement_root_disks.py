from pathlib import Path
h=Path('src/lcbinint/magnification/point_source_magnifier.hpp');s=h.read_text();needle='    SourcePosition binary_lens_equation(double separation, double mass_ratio, SourcePosition image) const;';s=s.replace(needle,'''    bool binary_source_disk_is_regular(
        double separation, double mass_ratio, SourcePosition source, double radius) const;
'''+needle);h.write_text(s)
p=Path('src/lcbinint/magnification/point_source_magnifier.cpp');s=p.read_text();a=s.index('SourcePosition PointSourceMagnifier::binary_lens_equation(')
s=s[:a]+'''bool PointSourceMagnifier::binary_source_disk_is_regular(
    double separation, double mass_ratio, SourcePosition source, double radius) const
{
    if (!(radius > 0.0) || !std::isfinite(radius)) return false;
    binary_mag0_cached(separation, mass_ratio, source);
    if (!root_cache_valid_ || root_cache_separation_ != separation ||
        root_cache_mass_ratio_ != mass_ratio ||
        root_cache_source_.x != source.x || root_cache_source_.y != source.y) return false;
    const auto geometry = make_fast_vbm_geometry(separation,mass_ratio,source);
    const double a = geometry.a;
    const Complex y(geometry.y.re,geometry.y.im), yc = std::conj(y);
    std::array<::complex,6> sg;
    binary_polynomial_coefficients(geometry,sg);
    std::array<Complex,6> c,reconstructed{};
    std::array<double,6> envelope{},errors{};
    std::array<Complex,5> roots;
    for (int j=0;j<6;++j) c[j]={sg[j].re,sg[j].im};
    if (!(std::abs(c[5])>0.0)) return false;
    for (int j=0;j<5;++j) {
        roots[j]={root_cache_roots_[j].x,root_cache_roots_[j].y};
        if (!std::isfinite(std::abs(roots[j]))) return false;
    }
    reconstructed[0]=c[5];envelope[0]=std::abs(c[5]);int degree=0;
    for (const auto z:roots) {
        for(int j=degree+1;j>=0;--j){
            reconstructed[j]=(j>0?reconstructed[j-1]:Complex{})-
                (j<=degree?z*reconstructed[j]:Complex{});
            envelope[j]=(j>0?envelope[j-1]:0.0)+
                (j<=degree?std::abs(z)*envelope[j]:0.0);
        }
        ++degree;
    }
    constexpr double padding=512.0*std::numeric_limits<double>::epsilon();
    const double formation=std::pow(1.0+std::abs(a)+std::abs(y),5);
    for(int j=0;j<6;++j) errors[j]=std::abs(c[j]-reconstructed[j])+
        padding*(formation+std::abs(c[j])+envelope[j]);
    for(int i=0;i<5;++i){
        const auto z=roots[i];std::array<double,4> gaps;int k=0;
        for(int j=0;j<5;++j)if(j!=i)gaps[k++]=std::abs(z-roots[j]);
        const double gap=*std::min_element(gaps.begin(),gaps.end());
        if (!(gap>0.0) || !std::isfinite(gap)) return false;
        const auto d=z*(z-a),n=yc*d+z-geometry.m2*a,m=n-a*d;
        bool proved=false;
        for(double fraction:{0.05,0.1,0.2,0.3,0.4,0.45}){
            const double r=fraction*gap,upper_z=std::abs(z)+r;
            double error=errors[5];for(int j=4;j>=0;--j)error=error*upper_z+errors[j];
            double lower=std::abs(c[5])*r;
            for(const double other:gaps)lower*=other-r;
            const double dd=r*(std::abs(2.0*z-a)+r);
            const double du=std::abs(d)+dd,nu=std::abs(n)+std::abs(yc)*dd+r;
            const double mu=std::abs(m)+std::abs(yc-a)*dd+r,zu=std::abs(z-y)+r;
            // P=(z-y)NM-D(N-m2*a*D), N=conj(y)D+z-m2*a, M=N-aD.
            // Bound P(y+delta)-P(y) for the entire source disk, not samples.
            const double upper=radius*(zu*du*(nu+mu)+nu*mu+du*du)+
                radius*radius*(zu*du*du+du*(nu+mu))+radius*radius*radius*du*du;
            if(std::isfinite(lower)&&std::isfinite(upper)&&std::isfinite(error)&&
                lower*(1.0-padding)>(upper+error)*(1.0+padding)) {proved=true;break;}
        }
        if(!proved)return false;
    }
    // Five disjoint one-root disks leave no multiple polynomial root in the
    // source disk. Every physical caustic would produce such a multiple root.
    return true;
}

'''+s[a:];p.write_text(s)
p=Path('src/lcbinint/magnification/finite_source_magnifier.cpp');s=p.read_text();a=s.index('    double sampled_dist = binary_sampled_caustic_distance(',s.index('FiniteSourceResult FiniteSourceMagnifier::binary_mag('));b=s.index('    caustic_distance_out = refined_dist;',a);block=s[a:b].replace('    double refined_dist = binary_caustic_distance(','    refined_dist = binary_caustic_distance(')
s=s[:a]+'''    const double regular_radius=std::max(10.0,settings_.hex_threshold)*source_radius;
    double refined_dist=regular_radius;
    if (!(use_algebraic_boundary && point_magnifier.binary_source_disk_is_regular(
            separation,mass_ratio,source,regular_radius))) {
'''+''.join('    '+line if line.strip() else line for line in block.splitlines(True))+'''    }
'''+s[b:];p.write_text(s)
p=Path('src/lcbinint/magnification/algebraic_boundary/seeded_radial_frontier_value.hpp');s=p.read_text();a=s.index('    const auto positions = finite.cached_binary_image_seeds(');b=s.index('    result.radial_seeds.reserve',a);s=s[:a]+'''    const bool regular=point.binary_source_disk_is_regular(
        separation,mass_ratio,source,source_radius);
    const auto positions = regular ? result.center_images : finite.cached_binary_image_seeds(
        point, separation, mass_ratio, source, source_radius,
        std::numeric_limits<double>::infinity(), &result.center_images,
        &result.support_proven, true);
    if(regular) result.support_proven=true;
'''+s[b:];p.write_text(s)
