#include "meter.hpp"
extern "C" {
__attribute__((visibility("default"))) void stage_root_policy(int value){meter::root_policy=value;}
__attribute__((visibility("default"))) void stage_reset(int level){meter::enabled=0;for(int i=0;i<32;++i){meter::ns[i]=0;meter::calls[i]=0;}meter::enabled=level;}
__attribute__((visibility("default"))) long long stage_ns(int i){return meter::ns[i];}
__attribute__((visibility("default"))) long long stage_calls(int i){return meter::calls[i];}
}
