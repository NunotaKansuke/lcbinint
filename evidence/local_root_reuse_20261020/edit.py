from pathlib import Path
import json,shutil,hashlib,subprocess
R=Path.cwd();E=R/'evidence/local_root_reuse_20261020';p=R/'src/lcbinint/magnification/point_source_magnifier.cpp';old=p.read_text()
(E/'point-before.cpp').write_text(old)
for name in ['lcbinint','lcbinint_jax']:shutil.copytree(R/'build-point-selector'/name,E/'baseline-native'/name,dirs_exist_ok=True)
files=list(R.glob('src/**/*.cpp'))+list(R.glob('src/**/*.hpp'))+list(R.glob('python/**/*.py'))
(E/'before.json').write_text(json.dumps({'source':{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()},indent=2))
needle='void apply_binary_image_predictor('
helper='''bool binary_root_step_is_local(
    const FastBinaryGeometry& previous, const FastBinaryGeometry& next)
{
    const double dx = next.y.re - previous.y.re;
    const double dy = next.y.im - previous.y.im;
    return dx * dx + dy * dy <= 0.25 * 0.25 &&
        previous.a * next.a > 0.0 &&
        std::abs(next.a - previous.a) <= 0.01 * (1.0 + std::abs(previous.a)) &&
        std::abs(next.m1 - previous.m1) <= 0.01;
}

'''
assert old.count(needle)==1;s=old.replace(needle,helper+needle)
s=s.replace('''    // Continuation remains useful for slowly changing orbital separation as
    // well as a static trajectory. The polynomial/Vieta and lens-residual
    // checks below make a geometry jump fail closed to the cold solver.
    const bool can_polish_from_cache =
        use_root_cache &&
        root_cache_valid_;''','''    // Cache ordering for caustic geometry need not preserve source locality.
    // Try continuation only in the predictor's local domain; the existing
    // complete-root and physical-residual checks still validate warm solves.
    const bool can_polish_from_cache = use_root_cache && root_cache_valid_ &&
        binary_root_step_is_local(make_fast_vbm_geometry(
            root_cache_separation_, root_cache_mass_ratio_, root_cache_source_),
            geometry);''')
s=s.replace('''        // Batch sources are spatially contiguous (hexadecapole rings, ring
        // quadrature), so the previous sample's roots are excellent starting
        // points; fall back to a cold solve when polishing drifts.
        if (warm) {''','''        if (warm && binary_root_step_is_local(previous_geometry, geometry)) {''')
s=s.replace('''    const bool can_polish_from_cache =
        root_cache_valid_;''','''    const bool can_polish_from_cache = root_cache_valid_ &&
        binary_root_step_is_local(make_fast_vbm_geometry(
            root_cache_separation_, root_cache_mass_ratio_, root_cache_source_),
            geometry);''')
assert s.count('binary_root_step_is_local(')==4
p.write_text(s)
(E/'gate.patch').write_text(subprocess.check_output(['diff','-u',str(E/'point-before.cpp'),str(p)],text=True) if False else '')
