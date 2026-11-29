#include "lcbinint/magnification/algebraic_boundary/triple/event_surface.hpp"
#include <random>
#include <iostream>
#include <cstring>
using namespace lcbinint::algebraic_boundary::triple::surface_detail;
int main(){std::mt19937_64 rng(491872);std::size_t coefficients=0;
for(int trial=0;trial<4000;++trial){Tensor parent;parent.nr=trial%9;parent.nt=(trial/9)%7;
for(auto&row:parent.b)for(auto&v:row){auto draw=[&](){return std::ldexp(double(int(rng()%2001)-1000)/1000,int(rng()%2071)-1070);};double a=draw(),b=draw();v={std::min(a,b),std::max(a,b)};}
if(trial%7==0)for(auto&row:parent.b)for(auto&v:row)v={-0.,0.};
for(int axis:{0,1}){auto old=split_weight<0>(parent,axis,I(.5));auto next=split(parent,axis,I(.5));
for(int side:{0,1}){const auto&a=side?old.second:old.first;const auto&b=side?next.second:next.first;
for(int i=0;i<=a.nr;++i)for(int j=0;j<=a.nt;++j){if(std::memcmp(&a.b[i][j],&b.b[i][j],sizeof(I))){std::cerr<<"mismatch "<<trial<<" "<<axis<<" "<<side<<" "<<i<<" "<<j<<"\n";return 1;}++coefficients;}}}}
std::cout<<"PASS "<<coefficients<<" interval coefficient pairs bitwise identical; avx2="<<bool(__builtin_cpu_supports("avx2"))<<"\n";
}
