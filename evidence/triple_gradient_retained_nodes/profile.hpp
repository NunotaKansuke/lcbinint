#include <chrono>
#include <array>
namespace shape_profile {
inline thread_local std::array<double,3> times{};
inline thread_local std::array<unsigned long,3> calls{};
struct Scope {int i;std::chrono::steady_clock::time_point t=std::chrono::steady_clock::now();Scope(int k):i(k){++calls[i];}~Scope(){times[i]+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();}};
}
extern "C" void profile_reset(){shape_profile::times={};shape_profile::calls={};}
extern "C" void profile_read(double* p){for(int i=0;i<3;++i){p[i]=shape_profile::times[i];p[3+i]=shape_profile::calls[i];}}
#define LCBININT_SHAPE_PROFILE
