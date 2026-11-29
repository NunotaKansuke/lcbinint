from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/root_pair_angular.hpp');s=p.read_text();start=s.index('template<int N,class Ray,class Work> std::optional<PairIntegral<N>> critical_arc(');body=s[start:s.index('\n} // namespace',start)]
r=body.replace('template<int N,class Ray,class Work> std::optional<PairIntegral<N>> critical_arc(', 'template<int N,class Ray,class Work> std::optional<PairIntegral<N>> critical_arc_reverse(')
r=r.replace('    LCBININT_COUPLED_SCOPE(chart);','    static_assert(N==8);if(!lower_motion||!upper_motion)return std::nullopt;\n    std::optional<root_pair_detail::Coefficients<0>> owned_scalar;if(!scalar_coefficients)scalar_coefficients=&owned_scalar;\n    LCBININT_COUPLED_SCOPE(chart);',1)
r=r.replace('root_pair_detail::Arc<N> canonical','root_pair_detail::Arc<0> canonical').replace('std::optional<root_pair_detail::Arc<N>> model','std::optional<root_pair_detail::Arc<0>> model')
r=r.replace('canonical.configure(R,p,minimum.center,motion,&coefficients,radial)','canonical.configure(R,p,minimum.center,{},scalar_coefficients,nullptr)').replace('minimum.error,*coefficients,work)','minimum.error,**scalar_coefficients,work)')
r=r.replace('root_pair_detail::Arc<N> active','root_pair_detail::Arc<0> active').replace('move_pair<N>(*model,basis,R,p,motion,&coefficients,radial,active)','move_pair<0>(*model,basis,R,p,{},scalar_coefficients,nullptr,active)')
a=r.index('            root_pair_detail::Jet<N> moving_lo');z=r.index('            if(!(uhi>ulo)',a);r=r[:a]+'            const bool moving=true;\n'+r[z:]
a=r.index('                for(std::size_t k=0;k<rule.x.size();++k) {\n                    const auto u=map(');z=r.index('            }\n            if(moving)',a);r=r[:a]+r[z:]
a=r.index('            if(moving){const auto& q=active.pair.quotient;');z=r.index('\n        }\n    }\n    return result;',a)
r=r[:a]+'''            const double shl=std::sinh(ulo),chl=std::cosh(ulo),shh=std::sinh(uhi),chh=std::cosh(uhi),v=active.pair.square.value;
            const double am=piece_moments[1]-piece_moments[14]/(h*chl)-piece_moments[15]/(h*chh);
            const double av=piece_moments[2]-piece_moments[14]*shl/(2*v*chl)-piece_moments[15]*shh/(2*v*chh);
            std::array<double,5> aq;for(int d=0;d<5;++d)aq[d]=piece_moments[3+d];const auto ap=root_pair_detail::factorization_adjoint(active,am,av,aq);if(!ap)return std::nullopt;
            root_pair_detail::Arc<N> physical;if(!physical.configure(R,p,basis,motion,&coefficients,radial))return std::nullopt;
            result.flux+=piece_moments[0];for(int k=0;k<N;++k){double partial=-piece_moments[0]*physical.rho.dp[k]*active.inverse_rho;
             for(int d=0;d<7;++d)partial+=(*ap)[d]*physical.polynomial[d].dp[k];for(int d=0;d<2;++d)for(int e=0;e<3;++e)partial+=piece_moments[8+3*d+e]*physical.poles[d][e].dp[k];
             if(j==0&&piece==0)partial+=piece_moments[14]*(1+tl*tl)/(2*h*chl)*(*lower_motion)[k];
             if(j+1==retained->minima.size()&&piece+1==pieces)partial+=piece_moments[15]*(1+th*th)/(2*h*chh)*(*upper_motion)[k];
             if(!std::isfinite(partial))return std::nullopt;result.gradient[k]+=partial;
            }
'''+r[z:]
Path('evidence/triple_coupled_optimization/reverse-angular-generated.inc').write_text(r)
s=s[:start]+'#ifdef LCBININT_TRIPLE_REVERSE_ANGULAR\n'+r+'\n#endif\n'+s[start:]
# Dispatch before the incumbent does any preparation; failures keep its fallback.
start=s.index('template<int N,class Ray,class Work> std::optional<PairIntegral<N>> critical_arc(');pos=s.index('    LCBININT_COUPLED_SCOPE(chart);',start)
s=s[:pos]+'''#ifdef LCBININT_TRIPLE_REVERSE_ANGULAR
    if constexpr(N==8)if(lower_motion&&upper_motion){const auto reverse=critical_arc_reverse<N>(ray,R,p,lo,hi,physical_ends,motion,work,coefficients,shared_radial,retained,quadrature_order,lower_motion,upper_motion,stationary,midpoint,scalar_coefficients);if(reverse)return reverse;}
#endif
'''+s[pos:]
s=s.replace('#include "root_pair.hpp"','#include "root_pair.hpp"\n#include "root_pair_reverse.hpp"');p.write_text(s)
