from pathlib import Path
import re, subprocess
R=Path(__file__).resolve().parents[2]
def edit(name, fn):
 p=R/name;p.write_text(fn(p.read_text()))
# Retire the separate preplanned solver and its rolling-geometry ABI.
p=R/'src/lcbinint/magnification/finite_source_magnifier.cpp';s=p.read_text()
a=s.index('namespace {\n\n// FiniteSourceMethod::holonomic_binary dispatch');b=s.index('FiniteSourceResult FiniteSourceMagnifier::binary_mag_preplanned(',a);s=s[:a]+s[b:]
a=s.index('    if (method == FiniteSourceMethod::holonomic_binary) {');b=s.index('    if (method == FiniteSourceMethod::inverse_ray_cartesian',a);s=s[:a]+s[b:]
s=s.replace('    const PointSourceMagnifier* point_magnifier_hint,\n    holonomic::PreparedEpochGeometry* rolling_prepared) const','    const PointSourceMagnifier* point_magnifier_hint) const')
s=s.replace('    case FiniteSourceMethod::holonomic_binary:\n        return "holonomic_binary";\n','')
a=s.index('// ATPT holonomic binary engine');b=s.index('#include "lcbinint/magnification/holonomic/seeded_radial_frontier_value.hpp"',a);s=s[:a]+s[b:]
s=s.replace('lcbinint/magnification/holonomic/','lcbinint/magnification/algebraic_boundary/').replace('holonomic::','algebraic_boundary::')
p.write_text(s)
p=R/'src/lcbinint/magnification/finite_source_magnifier.hpp';s=p.read_text();s=re.sub(r'namespace lcbinint::holonomic \{\nstruct PreparedEpochGeometry;\n\}\n\n','',s);a=s.index('// Allocate an empty rolling');b=s.index('enum class FiniteSourceMethod',a);s=s[:a]+s[b:];a=s.index('    // ATPT holonomic');b=s.index('    // Result method',a);s=s[:a]+s[b:];s=s.replace('    algebraic_boundary,','    algebraic_boundary = 7, // Keep diagnostic method IDs stable; 6 is retired.');s=s.replace('const PointSourceMagnifier* point_magnifier_hint = nullptr,\n        holonomic::PreparedEpochGeometry* rolling_prepared = nullptr','const PointSourceMagnifier* point_magnifier_hint = nullptr');p.write_text(s)
p=R/'src/lcbinint/model/lens_model.hpp';s=p.read_text();s=re.sub(r'namespace lcbinint::holonomic \{\nstruct PreparedEpochGeometry;\n\}\n\n','',s);a=s.index('    // Phase E prepared-geometry');b=s.index('\n};',a);s=s[:a]+s[b:];p.write_text(s)
edit('src/lcbinint/model/lens_model.cpp',lambda s:s.replace('&point_magnifier_,\n        plan.prepared_geometry.get()', '&point_magnifier_').replace('&point_magnifier_,\n                plan->prepared_geometry.get()','&point_magnifier_'))
p=R/'python/bind_lc.cpp';s=p.read_text();a=s.index('    // Phase C step 2 part 3: attach ONE');b=s.index('    return plan;',a);s=s[:a]+s[b:];s=s.replace('methods[i] == static_cast<int>(Method::algebraic_boundary)', '(methods[i] > static_cast<int>(Method::source_plane_quadrature) &&\n             methods[i] != static_cast<int>(Method::algebraic_boundary_auto))');
# Remove the obsolete keyword and parameter throughout the private plan entry points.
s=s.replace(',\n    bool reuse_prepared_geometry = false','').replace(',\n    bool reuse_prepared_geometry','').replace(',\n                bool reuse_prepared_geometry','');s=s.replace(', reuse_prepared_geometry','').replace(',\n                    reuse_prepared_geometry','');s=s.replace(',\n            py::arg("reuse_prepared_geometry") = false','');p.write_text(s)
edit('python/lcbinint/warmup.py',lambda s:s.replace('HOLONOMIC = 6\n','').replace('    "holonomic_binary",\n',''))
edit('python/lcbinint/__init__.py',lambda s:s.replace('            "holonomic_gradient",\n',''))
# Retain only the point/hex analytic derivatives. The old radial GK derivative is retired.
p=R/'src/lcbinint/magnification/algebraic_boundary_autodiff.cpp';s=p.read_text();a=s.index('namespace {',s.index('AlgebraicBoundaryJacobian experimental_algebraic_boundary_jacobian'));s='''// Analytic point-source and hexadecapole tangents shared by the selector.
#include "lcbinint/magnification/algebraic_boundary_autodiff.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
namespace lcbinint::magnification::autodiff {
'''+s[a:];s=s.replace('namespace {\n','namespace {\nusing Jet = ForwardJet<5>;\n',1);p.write_text(s)
p=R/'src/lcbinint/magnification/algebraic_boundary_autodiff.hpp';s=p.read_text();a=s.index('// Forward-mode');b=s.index('#include',a);s=s[:a]+'// Forward-mode primitives and point/hex tangents for algebraic boundary.\n\n'+s[b:];a=s.index('// Analytic Jacobian driver.');b=s.index('struct AlgebraicBoundaryJacobian',a);s=s[:a]+'// Value/tangent result shared with the radial controller.\n\n'+s[b:];a=s.index('// params: [source_x, source_y, rho, q_raw, separation_raw].');b=s.index('// Analytic Jacobian of the shared point-source',a);s=s[:a]+s[b:];p.write_text(s)
# Rename the remaining active analytic helpers, which are no longer experimental routes.
for name in ['src/lcbinint/magnification/algebraic_boundary_autodiff.cpp','src/lcbinint/magnification/algebraic_boundary_autodiff.hpp','src/lcbinint/magnification/finite_source_magnifier.cpp','python/bind_lc.cpp']:
 edit(name,lambda s:s.replace('experimental_algebraic_boundary_point_jacobian','algebraic_boundary_point_jacobian').replace('experimental_algebraic_boundary_multipole_jacobian','algebraic_boundary_multipole_jacobian'))
# The retired integral has no remaining production callers.
p=R/'src/lcbinint/magnification/algebraic_boundary.hpp';s=p.read_text();s=s[:s.index('struct AlgebraicBoundaryLens')]+ '} // namespace lcbinint::magnification\n';p.write_text(s)
(R/'src/lcbinint/magnification/algebraic_boundary.cpp').unlink()
(R/'src/lcbinint/magnification/algebraic_boundary_physical.hpp').unlink()
# Directly compile the adopted tangent source. No source rewriting during builds.
p=R/'CMakeLists.txt';s=p.read_text().replace('    src/lcbinint/magnification/algebraic_boundary.cpp\n','');a=s.index('# libquadmath:');b=s.index('target_link_libraries(lcbinint_magnification',a);s=s[:a]+'# Explicit high-precision arithmetic used by boundary root/contact refinement.\n'+s[b:];a=s.index('# Both native C++ and Python use');b=s.index('target_link_libraries(lcbinint_fused_gradient PUBLIC',a);s=s[:a]+'''# The same optional tangent kernel is used by native C++ and Python.
add_library(lcbinint_fused_gradient STATIC
    src/lcbinint/magnification/algebraic_boundary/fused_gradient.cpp)
target_include_directories(lcbinint_fused_gradient PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/skowron_gould")
'''+s[b:];p.write_text(s)
p=R/'src/lcbinint/magnification/algebraic_boundary/fused_gradient.cpp';s=p.read_text().replace('lcbinint::algebraic_boundary_fused','lcbinint::algebraic_boundary::tangent');p.write_text(s)
# Delete only tracked legacy source files, preserving unrelated untracked research artifacts.
tracked=subprocess.check_output(['git','ls-files','-z','src/lcbinint/magnification/holonomic','python/lcbinint/holonomic_ref','python/bind_holonomic.cpp','python/lcbinint/holonomic_fused.py'],cwd=R).decode().split('\0')
for name in filter(None,tracked):
 p=R/name
 if p.is_file():p.unlink()
# Private obsolete binding already moved in the previous task: retire it too.
for p in (R/'benchmarks/holonomic/fused_gradient/archive').glob('*'):
 if p.is_file():p.unlink()
# Replace the removed compatibility-helper test with the supported scalar entry.
p=R/'tests/regression/test_algebraic_boundary_unified.py';s=p.read_text().replace('def test_historical_helper_is_only_an_adapter_to_the_shared_controller():\n    from lcbinint.holonomic_fused import lightcurve_gradient','def test_scalar_helper_uses_the_shared_controller():');s=s.replace('    historical = lightcurve_gradient(model, 0., p)\n    np.testing.assert_allclose(historical["grad_mu"], direct.gradients[0], rtol=1e-12, atol=1e-12)\n','');s=s.replace('    assert value["gradient_precision_checked"] is False','    np.testing.assert_array_equal(value["gradients"], direct.gradients[0])\n    assert value["gradient_precision_checked"] is False');p.write_text(s)
