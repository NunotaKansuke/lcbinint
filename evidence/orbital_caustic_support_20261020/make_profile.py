from pathlib import Path
r=Path.cwd();e=r/'evidence/orbital_caustic_support_20261020';inc=e/'profile-include/lcbinint/magnification';inc.mkdir(parents=True,exist_ok=True)
(e/'profiling.hpp').write_text('''#include <chrono>\n#include <cstdio>\nstruct CausticStats {double seconds[6]{};long calls[6]{};~CausticStats(){for(int i=0;i<6;++i)std::fprintf(stderr,"stage %d calls %ld seconds %.9g\\n",i,calls[i],seconds[i]);}};inline CausticStats caustic_stats;struct CausticScope{int i;std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();CausticScope(int k):i(k){}~CausticScope(){caustic_stats.calls[i]++;caustic_stats.seconds[i]+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}};\n''')
def insert(s,name,i):
 a=s.index(name);b=s.index('{',a);return s[:b+1]+f'\n CausticScope profile_scope({i});'+s[b+1:]
s=(r/'src/lcbinint/magnification/finite_source_magnifier.cpp').read_text()
for name,i in [('build_binary_critical_curves(',0),('map_binary_critical_curves_to_caustics(',1),('FiniteSourceMagnifier::algebraic_boundary_deep_solve(',5)]:s=insert(s,name,i)
a=s.index('void FiniteSourceMagnifier::ensure_binary_caustic_cache(');b=s.index('if (!cache_matches) {',a)+len('if (!cache_matches) {');s=s[:b]+'\n CausticScope profile_scope(2);'+s[b:];(e/'profile-finite.cpp').write_text(s)
for name,func,i in [('binary_caustic_enclosure.hpp','cover_binary_caustic_phase(',4),('binary_caustic_tree.hpp','inline double binary_caustic_disk_clearance(',3)]:
 s=(r/'src/lcbinint/magnification'/name).read_text();s=insert(s,func,i);(inc/name).write_text(s)
s=(r/'evidence/algebraic_lom_profile_20261019/profile.cpp').read_text().replace('evidence/algebraic_lom_profile_20261019/driver-values.txt','evidence/orbital_caustic_support_20261020/profile-values.txt');(e/'profile.cpp').write_text(s)
