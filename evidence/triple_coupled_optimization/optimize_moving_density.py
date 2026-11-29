from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/root_pair.hpp');s=p.read_text();a=s.index('    bool moving_critical_density(');b=s.index('    // Fixed-physical-angle',a)
s=s[:a]+'''    bool moving_critical_density(const J& u,J& out)const{
        const double v=pair.square.value;if(!(v<0))return false;
        const double h=std::sqrt(-v),sh=std::sinh(u.value),ch=std::cosh(u.value),t=pair.mean.value+h*sh,one=1+t*t;
        const auto& q=pair.quotient;double Q=q[4].value;for(int k=3;k>=0;--k)Q=Q*t+q[k].value;
        const double Qt=((4*q[4].value*t+3*q[3].value)*t+2*q[2].value)*t+q[1].value;
        std::array<double,2> pole{},inverse_pole{};double denominator_slope=6*t/one;
        for(int j=0;j<2;++j){const auto& a=poles[j];pole[j]=(a[2].value*t+a[1].value)*t+a[0].value;inverse_pole[j]=1/pole[j];denominator_slope+=(2*a[2].value*t+a[1].value)*inverse_pole[j];}
        const double ratio=Q/(one*one*one*pole[0]*pole[1]);if(!(ratio>0)||!std::isfinite(ratio))return false;
        out.value=2*inverse_rho*(-v)*ch*ch*std::sqrt(ratio);
        const double inverse_q=1/Q,slope=.5*(Qt*inverse_q-denominator_slope),motion_scale=h*ch,spread_scale=-sh/(2*h),coordinate_slope=2*sh/ch;
        // The scalar field and its logarithmic spatial derivative are shared
        // by all RHS. No eight-lane products/inverses of the denominator.
        for(int j=0;j<N;++j){double qp=q[4].dp[j];for(int k=3;k>=0;--k)qp=qp*t+q[k].dp[j];double pole_partial=0;
            for(int k=0;k<2;++k){const auto& a=poles[k];pole_partial+=((a[2].dp[j]*t+a[1].dp[j])*t+a[0].dp[j])*inverse_pole[k];}
            const double tp=pair.mean.dp[j]+spread_scale*pair.square.dp[j]+motion_scale*u.dp[j];
            out.dp[j]=out.value*(-rho.dp[j]*inverse_rho+pair.square.dp[j]/v+coordinate_slope*u.dp[j]+.5*(qp*inverse_q-pole_partial)+slope*tp);
            if(!std::isfinite(out.dp[j]))return false;
        }return std::isfinite(out.value);
    }
''' + s[b:];p.write_text(s)
