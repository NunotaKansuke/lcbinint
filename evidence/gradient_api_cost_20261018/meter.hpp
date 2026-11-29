#pragma once
#include <array>
#include <chrono>
namespace meter {
inline thread_local std::array<double,12> ms{};
inline thread_local std::array<int,12> calls{},depth{};
struct Scope {int i; std::chrono::steady_clock::time_point start;
 Scope(int id):i(id),start(std::chrono::steady_clock::now()){++depth[i];}
 ~Scope(){if(--depth[i]==0){ms[i]+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();++calls[i];}}};
template<class F> auto measure(int i,F&& f){Scope s(i);return f();}
inline void reset(){ms.fill(0);calls.fill(0);}
}
