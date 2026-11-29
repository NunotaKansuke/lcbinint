from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/root_pair.hpp');s=p.read_text();a=s.index('    int short_level() const');s=s[:a]+'''    // Rouché screen for a larger critical-chart cell. Roundoff bounds are
    // propagated alongside the Taylor shift; a failed screen retains the
    // incumbent unit cell. No parameter RHS or promoted arithmetic is used.
    bool analytic_disk(double center,double radius)const{
        if(!(radius>0&&std::isfinite(radius)&&std::isfinite(center)))return false;
        const double eps=std::numeric_limits<double>::epsilon(),gamma=512*eps;
        const auto safe=[&](const std::array<double,5>& c,int degree){std::array<double,5> a{},m{};int n=0;const double ac=std::abs(center);
            for(int j=degree;j>=0;--j){for(int k=n;k>0;--k){a[k]=a[k]*center+a[k-1];m[k]=m[k]*ac+m[k-1];}a[0]=a[0]*center+c[j];m[0]=m[0]*ac+std::abs(c[j]);if(n<degree)++n;}
            const double constant=std::abs(a[0])-gamma*m[0];double tail=0,power=1;for(int j=1;j<=degree;++j){power*=radius;tail+=(std::abs(a[j])+gamma*m[j])*power;}
            return constant>0&&std::isfinite(tail)&&(1+gamma)*tail<.4*constant;
        };
        std::array<double,5> q{};for(int j=0;j<5;++j)q[j]=pair.quotient[j].value;if(!safe(q,4)||!safe({1,0,1,0,0},2))return false;
        for(const auto& pole:poles)if(!safe({pole[0].value,pole[1].value,pole[2].value,0,0},2))return false;return true;
    }
''' +s[a:];p.write_text(s)
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/root_pair_angular.hpp');s=p.read_text();old='''            LCBININT_CHART_SCOPE(moments);
            for(int cell=0;cell<cells;++cell) {
                const FoldRadialMap map{ulo+(uhi-ulo)*cell/cells,ulo+(uhi-ulo)*(cell+1)/cells,
                    physical_ends&&j==0&&piece==0&&cell==0,
                    physical_ends&&j+1==retained->minima.size()&&piece+1==pieces&&cell+1==cells};''';new='''            LCBININT_CHART_SCOPE(moments);
            for(int cell=0;cell<cells;) {
                int next=cell+1;
#ifdef LCBININT_TRIPLE_ANALYTIC_ANGULAR_CELLS
                const bool touches_left=physical_ends&&j==0&&piece==0&&cell==0;
                const bool touches_right=physical_ends&&j+1==retained->minima.size()&&piece+1==pieces&&cell+2==cells;
                if(moving&&!touches_left&&!touches_right&&cell+2<=cells){const double middle=ulo+(uhi-ulo)*(cell+1)/cells,half=(uhi-ulo)/cells;
                    const double center_t=active.pair.mean.value+active.half_width*std::sinh(middle),radius_t=active.half_width*std::exp(std::abs(middle))*std::expm1(3*half);
                    if(active.analytic_disk(center_t,radius_t))next=cell+2;
                }
#endif
                const double fraction_lo=double(cell)/cells,fraction_width=double(next-cell)/cells;cell=next;
                const FoldRadialMap map{ulo+(uhi-ulo)*fraction_lo,ulo+(uhi-ulo)*(fraction_lo+fraction_width),
                    physical_ends&&j==0&&piece==0&&fraction_lo==0,
                    physical_ends&&j+1==retained->minima.size()&&piece+1==pieces&&cell==cells};'''
assert old in s;s=s.replace(old,new);s=s.replace('const double alpha=(cell+node[0])/cells,u=ulo+span*alpha','const double alpha=fraction_lo+fraction_width*node[0],u=ulo+span*alpha');s=s.replace('weight=rule.w[k]*span/cells*node[1]*density','weight=rule.w[k]*span*fraction_width*node[1]*density');p.write_text(s)
