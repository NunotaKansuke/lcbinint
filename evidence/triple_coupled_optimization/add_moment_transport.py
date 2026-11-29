from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/root_pair_angular.hpp');s=p.read_text();a=s.index('                if(moving){using J=');b=s.index('                for(std::size_t k=0;k<rule.x.size();++k) {',a)
s=s[:a]+'''                if(moving){
                    // Integrate the local coefficient sensitivities with the
                    // flux. Pull back the shared coefficient packet once per
                    // cell instead of evaluating eight polynomial RHS/node.
                    std::array<double,16> moments{};const double span=uhi-ulo;
                    const FoldRadialMap normalized{0,1,map.left,map.right};
                    const double v=active.pair.square.value,h=active.half_width;
                    const auto& q=active.pair.quotient;
                    for(std::size_t k=0;k<rule.x.size();++k){const auto node=normalized(rule.x[k]);const double alpha=(cell+node[0])/cells,u=ulo+span*alpha,sh=std::sinh(u),ch=std::cosh(u),t=active.pair.mean.value+h*sh,one=1+t*t;
                        double Q=q[4].value;for(int d=3;d>=0;--d)Q=Q*t+q[d].value;
                        const double Qt=((4*q[4].value*t+3*q[3].value)*t+2*q[2].value)*t+q[1].value;
                        std::array<double,2> pole{},inverse_pole{};double denominator_slope=6*t/one;
                        for(int d=0;d<2;++d){const auto& p=active.poles[d];pole[d]=(p[2].value*t+p[1].value)*t+p[0].value;inverse_pole[d]=1/pole[d];denominator_slope+=(2*p[2].value*t+p[1].value)*inverse_pole[d];}
                        const double ratio=Q/(one*one*one*pole[0]*pole[1]);if(!(ratio>0)||!std::isfinite(ratio))return std::nullopt;
                        const double density=2*active.inverse_rho*(-v)*ch*ch*std::sqrt(ratio),weight=rule.w[k]*span/cells*node[1]*density;
                        const double slope=.5*(Qt/Q-denominator_slope),uslope=2*sh/ch+slope*h*ch;
                        moments[0]+=weight;moments[1]+=weight*slope;moments[2]+=weight*(1/v-slope*sh/(2*h));
                        double power=1;for(int d=0;d<5;++d){moments[3+d]+=.5*weight*power/Q;power*=t;}
                        for(int d=0;d<2;++d){double power=1;for(int e=0;e<3;++e){moments[8+3*d+e]-=.5*weight*power*inverse_pole[d];power*=t;}}
                        moments[14]+=weight*(uslope*(1-alpha)-1/span);moments[15]+=weight*(uslope*alpha+1/span);++work.evaluations;
                    }
                    result.flux+=moments[0];for(int k=0;k<N;++k){double partial=-moments[0]*active.rho.dp[k]*active.inverse_rho+moments[1]*active.pair.mean.dp[k]+moments[2]*active.pair.square.dp[k]+moments[14]*moving_lo.dp[k]+moments[15]*moving_hi.dp[k];
                        for(int d=0;d<5;++d)partial+=moments[3+d]*q[d].dp[k];for(int d=0;d<2;++d)for(int e=0;e<3;++e)partial+=moments[8+3*d+e]*active.poles[d][e].dp[k];
                        if(!std::isfinite(partial))return std::nullopt;result.gradient[k]+=partial;
                    }continue;
                }
''' + s[b:];p.write_text(s)
