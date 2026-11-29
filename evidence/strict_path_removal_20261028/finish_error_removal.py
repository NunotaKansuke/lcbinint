from pathlib import Path
import re
R=Path('src/lcbinint/magnification/algebraic_boundary')
# Remove strict full-circle checks and derivative angular tolerance.
for p in [R/'adaptive_epoch.hpp',R/'tangent/adaptive_epoch.hpp']:
 s=p.read_text();a=s.index('        const bool strict=adaptive_cfg');b=s.index('        const auto level_meets=',a);s=s[:a]+s[b:]
 a=s.index('            if(!strict||!with_jac)return true;');b=s.index('            return true;',a+len('            if(!strict||!with_jac)return true;'));s=s[:a]+s[b:]
 s=re.sub(r'^\s*if\(policy==GradientPolicy::Strict\).*\n','\n',s,flags=re.M)
 s=re.sub(r'tol\.budget\(\s*[^,()]+,','tol.budget(',s)
 if 'tangent' in p.parts:
  a=s.index('                double gg=vg;');b=s.index('                auto coupled=',a);s=s[:a]+s[b:];s=s.replace('reciprocal,vg,gg)','reciprocal,vg)')
 p.write_text(s)
p=R/'tangent/fused_k.hpp';s=p.read_text().replace('double value_gate,double gradient_gate)','double value_gate)');a=s.index('        for(int j=0;j<5;++j)accepted=accepted&&');b=s.index('        if constexpr(N==3)',a);s=s[:a]+s[b:];p.write_text(s)
# Delete the obsolete derivative-error-controlled replay after its fixed replay.
p=R/'tangent/fused_gaussian.hpp';s=p.read_text().replace(' if(!cfg.gradient_adaptive) {',' {');a=s.index('\n struct Piece {',s.index('inline AdaptiveResult gaussian_replay('));s=s[:a]+'\n}\n}\n';s=re.sub(r'^\s*result\.estimated_abs_error_grad\[axis\]=[^;]+;\n','\n',s,flags=re.M);p.write_text(s)
for p in [R/'adaptive_radial.hpp',R/'tangent/adaptive_radial.hpp']:
 s=p.read_text().replace(' && !cfg.gradient_adaptive','').replace('const int error_components=cfg.fused_value_mesh?1:nc;','constexpr int error_components=1;')
 # No tolerance-met quality: only validity of the transported derivative.
 s=s.replace('enum class GradientQuality { NotRequested, ToleranceMet,\n                             FiniteUncertified, Invalid };','enum class GradientQuality { NotRequested, FiniteValid, Invalid };')
 s=s.replace('    case GradientQuality::ToleranceMet: return "ToleranceMet";\n','').replace('GradientQuality::FiniteUncertified','GradientQuality::FiniteValid').replace('return "FiniteUncertified"','return "FiniteValid"')
 s=s.replace('ToleranceMet','ValueConverged')
 # Old comments no longer describe the controller.
 a=s.index('    // ValueFirst deliberately reports');b=s.index('    const bool any_gradient_invalid=',a);s=s[:a]+s[b:]
 s=s.replace('&&\n              true','')
 p.write_text(s)
# Production and unit callers no longer have derivative tolerance knobs.
for base in [Path('src'),Path('tests')]:
 for p in base.rglob('*'):
  if p.suffix not in ['.hpp','.cpp']:continue
  s=p.read_text();s=re.sub(r'\b\w+\.(?:value_first_gradient_(?:node|round)_budget|gradient_adaptive)\s*=\s*[^;]+;','',s)
  s=re.sub(r'\b\w+\.tol\.grad_(?:atol|rtol)\.fill\([^;]+;','',s)
  s=s.replace('GradientQuality::FiniteUncertified','GradientQuality::FiniteValid')
  p.write_text(s) if s!=p.read_text() else None
# Triple packets carry gradients, without error estimates or precision flags.
for p in (R/'triple').glob('*.hpp'):
 s=p.read_text()
 if p.name=='radial_panel.hpp':
  a=s.index('        out.gradient_error[j]=');b=s.index('\n    }\n    return out;',a);s=s[:a]+s[b:]
 s=s.replace('df0{},dfh{},gradient_error{}','df0{},dfh{}').replace('    bool normalized_gradient_errors=false;\n','')
 s=re.sub(r'if constexpr\(Gradient\)\{(?:\w+\.normalized_gradient_errors=true;|\w+\.gradient_error.fill\(INFINITY\);)*\}','',s)
 s=re.sub(r'if constexpr\(Gradient\)\w+\.normalized_gradient_errors=true;','',s)
 s=re.sub(r'\b\w+\.gradient_error\.fill\(INFINITY\);','',s)
 s=re.sub(r'\b\w+\.normalized_gradient_errors=true;','',s)
 s=re.sub(r'^\s*sum\.gradient_error\[k\]\+=value\.gradient_error\[k\];\n','\n',s,flags=re.M)
 s=s.replace('total.gradient_error[j]=0;','')
 s=re.sub(r'            if constexpr\(Gradient\)if\(geometry_\.Y==0 && geometry_\.by==0\)\n                for\(int j:\{1,7\}\)next\.gradient_error\[j\]=0;\n','',s)
 s=s.replace(',gradient_reliable=false','').replace(',gradient_precision_checked=false','')
 p.write_text(s)
p=R/'fused_gradient.hpp';s=p.read_text().replace('    bool gradient_precision_checked=false;\n','');p.write_text(s)
# Precision/error fields are removed from public output, not set to infinity.
p=Path('python/bind_triple_algebraic.cpp');s=p.read_text();s='\n'.join(x for x in s.splitlines()if not any(k in x for k in ['out["gradient_reliable"]','out["gradient_precision_checked"]','out["canonical_gradient_error_estimate"]']))+'\n';s=s.replace('value_converged, gradient_valid, gradient_reliable and gradient_precision_checked.','value_converged, gradient_valid and support_complete.');p.write_text(s)
p=Path('python/bind_lc.cpp');s=p.read_text().replace('    output["gradient_precision_checked"] = false;\n','');p.write_text(s)
p=Path('tests/triple_algebraic/test_first_order.cpp');s=p.read_text().replace('true,false,0,true)','true,false,0)').replace('false,false,1,true)','false,false,1)');p.write_text(s)
p=Path('tests/triple_algebraic/test_integrator.cpp');s=p.read_text();s='\n'.join(x for x in s.splitlines()if 'normalized.gradient_error'not in x)+'\n';p.write_text(s)
