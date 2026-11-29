from pathlib import Path
import re
R=Path(__file__).resolve().parents[2]
base=R/'src/lcbinint/magnification/algebraic_boundary'
for tree in (base,base/'tangent'):
 p=tree/'epoch_jacobian.hpp';s=p.read_text();a=s.index('// dvec_internal order:');b=s.index('// The fused value + internal-Jacobian radial pass',a)
 ns='lcbinint::algebraic_boundary'+('::tangent' if tree.name=='tangent' else '')
 prefix='lcbinint/magnification/algebraic_boundary/'+('tangent/' if tree.name=='tangent' else '')
 kept='''#pragma once
// Parameter conversion shared by the value and tangent controllers.
#include <array>
#include <cmath>
'''+''.join(f'#include "{prefix}{name}.hpp"\n' for name in ['angular_rule','cells','fp_env','lens_frame','radius_terms','status'])+f'namespace {ns} {{\nconstexpr double kPi = 3.14159265358979323846;\nconstexpr double kSingularZetaTol = 1.0e-3;\n'+s[a:b]+'}\n'
 (tree/'parameter_tangents.hpp').write_text(kept);p.unlink()
 p=tree/'adaptive_radial.hpp';s=p.read_text().replace('epoch_jacobian.hpp','parameter_tangents.hpp');p.write_text(s)
 p=tree/'adaptive_epoch.hpp';s=p.read_text();a=s.index('inline AdaptiveResult epoch_adaptive_prepared(');s=s[:a]+'}\n';p.write_text(s)
# Prune copied dependencies that belonged only to the removed standalone solver.
seen=set();todo=[base/'seeded_radial_frontier_value.hpp',base/'source_disk_gradient.hpp',base/'fused_gradient.cpp']
while todo:
 p=todo.pop().resolve()
 if p in seen:continue
 seen.add(p)
 for inc in re.findall(r'^\s*#\s*include\s*"([^"]+)"',p.read_text(),re.M):
  options=[p.parent/inc,R/'src'/inc]
  q=next((x.resolve() for x in options if x.is_file()),None)
  if q and q.is_relative_to(base):todo.append(q)
removed=[]
for p in base.rglob('*.hpp'):
 if p.resolve() not in seen:removed.append(str(p.relative_to(base)));p.unlink()
(R/'evidence/backend_cleanup_20261018/pruned_headers.txt').write_text('\n'.join(sorted(removed))+'\n')
print('removed unused copied headers:',removed)
# Keep only settings/diagnostics fields actually consumed by the common route.
p=R/'src/lcbinint/magnification/algebraic_boundary.hpp';p.write_text('''#pragma once
#include <string>
namespace lcbinint::magnification {
struct AlgebraicBoundarySettings {
    double absolute_tolerance = 1.0e-8;
    double relative_tolerance = 1.0e-6;
};
struct AlgebraicBoundaryDiagnostics {
    int lens_evaluation_count = 0;
};
struct AlgebraicBoundaryResult {
    double magnification = 0.0;
    double error_estimate = 0.0;
    bool success = false;
    std::string unsafe_reason;
    AlgebraicBoundaryDiagnostics diagnostics;
    bool support_certified = false;
};
} // namespace lcbinint::magnification
''')
for n in ['python/bind_lc.cpp','python/bind_jax_ir.cpp']:
 p=R/n;s=p.read_text();s=re.sub(r'^\s*(?:ad_settings|algebraic_settings)\.critical_mass_ratio = .*;\n','\n',s,flags=re.M);p.write_text(s)
