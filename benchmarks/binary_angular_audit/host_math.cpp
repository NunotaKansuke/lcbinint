// GNU ld --wrap applies only to this diagnostic executable. Record one
// warmed pass and replay its actual libm arguments outside the solver.
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <vector>

namespace {
bool recording=false;
std::vector<double> sine,cosine,paired;
std::vector<long double> extended;
std::vector<std::array<double,2>> norms;

template<class Args,class Fn>
void replay(const char* name,const Args& args,Fn call) {
    if(args.empty())return;
    std::array<double,7> durations;
    for(auto& ns:durations) {
        const auto start=std::chrono::steady_clock::now();
        for(const auto& x:args)call(x);
        const auto end=std::chrono::steady_clock::now();
        ns=std::chrono::duration<double,std::nano>(end-start).count()/args.size();
    }
    std::sort(durations.begin(),durations.end());
    std::cout<<name<<','<<args.size()<<','<<durations[3]<<','<<durations.back()<<'\n';
}
}
extern "C" {
double __real_sin(double);
double __real_cos(double);
void __real_sincos(double,double*,double*);
void __real_sincosl(long double,long double*,long double*);
double __real_hypot(double,double);
double __wrap_sin(double x) {
    if(recording)sine.push_back(x);
    return __real_sin(x);
}
double __wrap_cos(double x) {
    if(recording)cosine.push_back(x);
    return __real_cos(x);
}
void __wrap_sincos(double x,double* s,double* c) {
    if(recording)paired.push_back(x);
    __real_sincos(x,s,c);
}
void __wrap_sincosl(long double x,long double* s,long double* c) {
    if(recording)extended.push_back(x);
    __real_sincosl(x,s,c);
}
double __wrap_hypot(double x,double y) {
    if(recording)norms.push_back({x,y});
    return __real_hypot(x,y);
}
}
void record_math(bool enabled) {recording=enabled;}
void report_math() {
    std::cout<<"function,calls,median_ns_per_call,worst_run_ns_per_call\n";
    replay("sin",sine,__real_sin);
    replay("cos",cosine,__real_cos);
    replay("sincos",paired,[](double x){double s,c;__real_sincos(x,&s,&c);});
    replay("sincosl",extended,[](long double x){long double s,c;__real_sincosl(x,&s,&c);});
    replay("hypot",norms,[](auto xy){__real_hypot(xy[0],xy[1]);});
}
