from pathlib import Path
p=Path(__file__).parent/'scalar-factor-src/lcbinint/magnification/algebraic_boundary/triple/radius_terms.hpp'
s=p.read_text().replace('#include "coupled_profile.hpp"','#include "coupled_profile.hpp"\n#include "root_pair.hpp"')
s=s.replace('std::vector<std::vector<RadiusSample<Gradient>>> samples_;','std::vector<std::vector<RadiusSample<Gradient>>> samples_;\n    std::vector<std::optional<root_pair_detail::Arc<0>>> scalar_factors_;\n    bool scalar_factors_ready_=false;')
needle='''                const double half=(arc.hi-arc.lo)*.5,mid=arc.lo+half;
                for(int k=1;k<(1<<lev);++k) {'''
repl='''                const double half=(arc.hi-arc.lo)*.5,mid=arc.lo+half;
                if constexpr(!Gradient)if(!scalar_factors_ready_) {
                    scalar_factors_.resize(topology.arcs.size());
                    if(sample_relative_tolerance_>2e-7 && !full_circle) {
                        std::optional<root_pair_detail::Coefficients<0>> coefficients;
                        for(std::size_t i=0;i<topology.arcs.size();++i) {
                            const auto& ends=topology.arcs[i];root_pair_detail::Arc<0> model;
                            if(!model.initialize(radius_,geometry_,ends.lo,ends.hi,{},&coefficients))continue;
                            const double angle=model.center+2*std::atan(model.pair.mean.value);
                            const auto physical=fixed_value(angle);
                            const double predicted=model.phi_from_factor(model.pair.mean.value,-model.pair.square.value);
                            if(!(physical.phi>0)||std::abs(predicted-physical.phi)+physical.roundoff>1e-8*physical.phi)continue;
                            scalar_factors_[i]=std::move(model);
                        }
                    }
                    scalar_factors_ready_=true;
                }
                for(int k=1;k<(1<<lev);++k) {'''
assert needle in s;s=s.replace(needle,repl)
needle='''                        const auto jet=[&] {
                            if constexpr(!Gradient)if(sample_relative_tolerance_>0)return fixed_value(theta);'''
repl='''                        if constexpr(!Gradient)if(scalar_factors_[a]) {
                            root_pair_detail::Jet<0> density;
                            if(scalar_factors_[a]->density(x,density)) {
                                sample.value=density.value;sample.roundoff=2e-8*std::abs(sample.value);sample.ready=true;++value_evaluations;
                            }
                        }
                        if(!sample.ready) {
                        const auto jet=[&] {
                            if constexpr(!Gradient)if(sample_relative_tolerance_>0)return fixed_value(theta);'''
assert needle in s;s=s.replace(needle,repl)
s=s.replace('''                        sample.ready=true;
                    } else ++reused_samples;''','''                        sample.ready=true;
                        }
                    } else ++reused_samples;''')
p.write_text(s)
