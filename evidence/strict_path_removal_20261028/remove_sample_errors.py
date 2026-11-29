from pathlib import Path
import re
R=Path('src/lcbinint/magnification/algebraic_boundary')
for p in [R/'adaptive_epoch.hpp',R/'tangent/adaptive_epoch.hpp']:
 s=p.read_text()
 s=s.replace('(angular_deferred_requested && seed->angular_order==16\n                ? 32 : adaptive_detail::next_angular_order(seed->angular_order))','adaptive_detail::next_angular_order(seed->angular_order)')
 s=s.replace('(angular_deferred_requested && seed->angular_order==16\n                    ? 32 : adaptive_detail::next_angular_order(seed->angular_order))','adaptive_detail::next_angular_order(seed->angular_order)')
 a=s.index('    const bool seed_angular_upgrade=');b=s.index('    const bool use_nested_angular=',a);s=s[:a]+'''    bool use_angular_research=!physical_topology && angular_research_requested && arcs.arcs.size()==1;
'''+s[b:]
 if 'if(angular_deferred_requested && arcs.arcs.size()==1)'in s:
  a=s.index('                        // Deferred gradient mode');i=s.index('{',a);d=1;j=i+1
  while d:
   d+=(s[j]=='{')-(s[j]=='}');j+=1
  s=s[:a]+s[j:]
 # Full-circle derivative output contains no propagated error estimate.
 a=s.index('        const auto abs_map=',s.index('inline AdaptiveSample full_circle') if 'inline AdaptiveSample full_circle'in s else s.index('std::array<double,5> dfh{},edfh{}'))
 b=s.index('        for(int j=0;j<5;++j) {\n            out.value[j+1]',a)
 s=s[:a]+s[b:]
 # Remove derivative error accumulation and mapping in the general sample.
 if '        // Propagate absolute errors through the same linear map without cancellation.'in s:
  a=s.index('        if(adaptive_cfg && adaptive_cfg->fused_value_mesh) {',s.index('        auto d0=internal_to_user_jac') if '        auto d0=internal_to_user_jac'in s else s.index('        // Propagate absolute errors')) if 'tangent' in p.parts else s.index('        // Propagate absolute errors')
  b=s.index('\n    }\n    return out;',a)
  s=s[:a]+'''        for(int j=0;j<5;++j)out.value[j+1]=((1-u)*d0[j]+u*dh[j])/D;
        out.value[3]-=2*out.value[0]/p.rho;'''+s[b:]
 # Root version uses a different comment; remove its error-map block.
 if 'auto e0=abs_map(edf0)'in s:
  a=s.rindex('        auto abs_map=',0,s.index('auto e0=abs_map(edf0)'))
  b=s.index('\n    }\n    return out;',a)
  s=s[:a]+'''        for(int j=0;j<5;++j)out.value[j+1]=((1-u)*d0[j]+u*dh[j])/D;
        out.value[3]-=2*out.value[0]/p.rho;'''+s[b:]
 s=s.replace('dfh{},edfh{}','dfh{}').replace('df0{},dfh{},edf0{},edfh{}','df0{},dfh{}')
 # Remove all assignments to the old derivative-error accumulators.
 s=re.sub(r'\bedf[0h]\[j\]\s*(?:\+=|=)[^;]*;','',s)
 s=re.sub(r'\bedfh\.fill\([^;]+;','',s)
 s=re.sub(r'\bout\.(?:inner|geometry|roundoff)\[j\+1\]\s*(?:\+=|=)[^;]*;','',s)
 s=re.sub(r'\bout\.(?:inner|geometry|roundoff)\[3\]\s*\+=[^;]*;','',s)
 p.write_text(s)
