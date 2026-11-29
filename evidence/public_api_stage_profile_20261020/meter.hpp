#pragma once
#include <atomic>
#include <chrono>
#include <array>
namespace meter {
inline std::atomic<int> enabled{0};
inline std::atomic<int> root_policy{0};
inline std::array<std::atomic<long long>,32> ns{},calls{};
struct Frame {int id; long long child=0; Frame*parent;};
inline thread_local Frame*current=nullptr;
struct Scope {
 bool on; Frame frame; std::chrono::steady_clock::time_point start;
 Scope(int id,int level=1):on(enabled.load(std::memory_order_relaxed)>=level),frame{id,0,current}{if(on){start=std::chrono::steady_clock::now();current=&frame;}}
 ~Scope(){if(on){auto dt=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();ns[frame.id].fetch_add(dt-frame.child,std::memory_order_relaxed);calls[frame.id].fetch_add(1,std::memory_order_relaxed);current=frame.parent;if(current)current->child+=dt;}}
};
template<class F>auto measure(int id,F&&f){Scope s(id);return f();}
}
