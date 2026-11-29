from pathlib import Path
s=Path('src/lcbinint/magnification/finite_source_magnifier.cpp').read_text()
s='#include <chrono>\n#include <cstdio>\n'+s
pos=s.index('namespace lcbinint::magnification')
s=s[:pos]+'''namespace { struct ProfileCounters { double seconds[3]{}; long calls[3]{}; ~ProfileCounters(){ for(int i=0;i<3;++i)std::fprintf(stderr,"stage %d calls %ld seconds %.9g\\n",i,calls[i],seconds[i]); }} profile_counters; struct ProfileScope { int i; std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now(); ProfileScope(int k):i(k){} ~ProfileScope(){profile_counters.seconds[i]+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();profile_counters.calls[i]++;}}; }\n'''+s[pos:]
for name,i in [('build_binary_critical_curves(',0),('map_binary_critical_curves_to_caustics(',1)]:
 a=s.index(name);b=s.index('{',a);s=s[:b+1]+f'\n ProfileScope profile_scope({i});'+s[b+1:]
a=s.index('void FiniteSourceMagnifier::ensure_binary_caustic_cache(');b=s.index('if (!cache_matches) {',a)+len('if (!cache_matches) {');s=s[:b]+'\n ProfileScope profile_scope(2);'+s[b:]
Path('evidence/algebraic_lom_profile_20261019/instrumented.cpp').write_text(s)
