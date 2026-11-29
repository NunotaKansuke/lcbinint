#pragma once
#include <chrono>
#include <array>
namespace profile {inline std::array<double,12> seconds{};inline std::array<unsigned long,12> calls{};
struct Scope {int id;std::chrono::steady_clock::time_point start;Scope(int i):id(i),start(std::chrono::steady_clock::now()){++calls[id];}~Scope(){seconds[id]+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}};
}
