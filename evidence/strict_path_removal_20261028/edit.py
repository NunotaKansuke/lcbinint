from pathlib import Path
import re
R=Path('src/lcbinint/magnification/algebraic_boundary/triple')
def end_statement(s,i):
 par=br=cur=0;seen=False
 for j in range(i,len(s)):
  c=s[j]
  if c=='(':par+=1
  elif c==')':par-=1
  elif c=='[':br+=1
  elif c==']':br-=1
  elif c=='{':cur+=1;seen=True
  elif c=='}':
   cur-=1
   if seen and cur==0 and par==0 and br==0:return j+1
  elif c==';' and par==0 and br==0 and cur==0:return j+1
 raise RuntimeError(s[i:i+100])
def drop_strict(s,token):
 pattern='if constexpr(Gradient)if(!'+token+')'
 while pattern in s:
  a=s.index(pattern);b=end_statement(s,a+len(pattern));s=s[:a]+s[b:]
 return s
for name in ['integrator.hpp','fused_integrator.hpp']:
 p=R/name;s=p.read_text();s=drop_strict(s,'options.gradient_value_mesh')
 a=s.index('        bool gradient_ok=out.converged;');b=s.index('        if constexpr(Gradient)out.gradient_valid=',a)
 s=s[:a]+s[b:]
 s=s.replace('(!Gradient || (options.gradient_value_mesh?out.gradient_valid:gradient_ok))','(!Gradient || out.gradient_valid)')
 a=s.index('        bool gradient_radial_dominates=false;');b=s.index('        auto& panel=panels[worst];',a);s=s[:a]+s[b:]
 s=s.replace('(Gradient && !options.gradient_value_mesh)?gradient_radial_dominates:','')
 s=s.replace('    if constexpr(!Gradient)options.gradient_value_mesh=false;\n','')
 s=s.replace('if constexpr(Gradient)if(options.gradient_value_mesh)','if constexpr(Gradient)')
 s=s.replace(',options.gradient_value_mesh)',')')
 s=s.replace('options.gradient_value_mesh','Gradient')
 p.write_text(s)
# A single gradient dispatcher; the legacy radial body is value-only.
p=R/'integrator.hpp';s=p.read_text();a=s.index('template<bool Gradient=false>');b=s.index('    const bool loose_value=',a)
s=s[:a]+'''inline IntegrationResult<false> integrate_value(
    const Geometry& p,double limb,IntegrationOptions options={},
    const RadialEventPlan* supplied_plan=nullptr,ValueIntegralTrace* trace=nullptr) {
    constexpr bool Gradient=false;
    IntegrationResult<false> out;p.validate();
    if(trace)trace->relative_tolerance=options.relative_tolerance;
'''+s[b:];i=s.rindex('\n}');s=s[:i]+'''
template<bool Gradient=false> inline IntegrationResult<Gradient> integrate(
    const Geometry& p,double limb,IntegrationOptions options={},
    const RadialEventPlan* supplied_plan=nullptr,ValueIntegralTrace* trace=nullptr) {
    if constexpr(Gradient)return integrate_patterson<true>(p,limb,options,supplied_plan);
    else return integrate_value(p,limb,options,supplied_plan,trace);
}
'''+s[i:];p.write_text(s)
# All derivative panel/radius arithmetic uses the transported value mesh.
for name in ['radial_panel.hpp','radius_terms.hpp']:
 p=R/name;s=p.read_text();s=drop_strict(s,'gradient_value_mesh_')
 if name=='radial_panel.hpp':
  s=s.replace('    std::optional<bool> gradient_value_mesh;\n','')
  s=s.replace(',gradient_value_mesh_=false','').replace(',bool gradient_value_mesh=false','').replace(',gradient_value_mesh_(gradient_value_mesh)','')
  s=s.replace(' ||\n               (shared_->gradient_value_mesh && *shared_->gradient_value_mesh!=gradient_value_mesh_)','')
  s=s.replace(';shared_->gradient_value_mesh=gradient_value_mesh_','')
  s=s.replace('radius.set_gradient_value_mesh(gradient_value_mesh_);','')
  s=s.replace('if(!gradient_value_mesh_){next.df0[j]+=weight*(terms.df0[j]+motion_slope_[j]*terms.f0);next.dfh[j]+=weight*(terms.dfh[j]+motion_slope_[j]*terms.fh);}','')
  s=s.replace('if(!gradient_value_mesh_)inner_errors.gradient_error[j]+=error_limb_weight_*std::abs(weighth)*terms.gradient_error[j];','')
 else:
  s=s.replace(',gradient_value_mesh_=false','');a=s.index('    void set_gradient_value_mesh(');b=s.index('\n    }',a)+6;s=s[:a]+s[b:]
  s=s.replace('if(!gradient_value_mesh_)score=std::max(score,value.gradient_error[j]);','')
 s=s.replace('if constexpr(Gradient)if(gradient_value_mesh_)','if constexpr(Gradient)')
 s=s.replace('(!Gradient || gradient_value_mesh_)','true').replace('!Gradient || !gradient_value_mesh_','!Gradient')
 s=s.replace('gradient_value_mesh_ && ','').replace('gradient_value_mesh_&&','')
 s=s.replace('if(gradient_value_mesh_)','if constexpr(Gradient)')
 assert 'gradient_value_mesh' not in s,(name,[x for x in s.splitlines()if 'gradient_value_mesh' in x])
 p.write_text(s)
p=R/'integration_types.hpp';s=p.read_text().replace('    bool gradient_value_mesh=false;\n','');p.write_text(s)
# Remove obsolete option writes in all active callers/tests (not archives).
for base in [Path('src'),Path('tests')]:
 for p in base.rglob('*'):
  if p.suffix not in ['.hpp','.cpp']:continue
  s=p.read_text();new=re.sub(r'\b\w+\.gradient_value_mesh\s*=\s*[^;]+;','',s)
  if new!=s:p.write_text(new)
