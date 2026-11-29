#include <cstdlib>
inline double caustic_width_factor=std::getenv("CAUSTIC_WIDTH_FACTOR")?std::atof(std::getenv("CAUSTIC_WIDTH_FACTOR")):0.125;
#include <chrono>
#include <cstdio>
struct CausticStats {double seconds[7]{};long calls[7]{};~CausticStats(){for(int i=0;i<7;++i)std::fprintf(stderr,"stage %d calls %ld seconds %.9g\n",i,calls[i],seconds[i]);}};inline CausticStats caustic_stats;struct CausticScope{int i;std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();CausticScope(int k):i(k){}~CausticScope(){caustic_stats.calls[i]++;caustic_stats.seconds[i]+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}};
