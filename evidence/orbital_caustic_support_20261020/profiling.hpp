#include <chrono>
#include <cstdio>
struct CausticStats {double seconds[6]{};long calls[6]{};~CausticStats(){for(int i=0;i<6;++i)std::fprintf(stderr,"stage %d calls %ld seconds %.9g\n",i,calls[i],seconds[i]);}};inline CausticStats caustic_stats;struct CausticScope{int i;std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();CausticScope(int k):i(k){}~CausticScope(){caustic_stats.calls[i]++;caustic_stats.seconds[i]+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}};
