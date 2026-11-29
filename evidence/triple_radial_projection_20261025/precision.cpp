#include "support_resultant64.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/support_resultant.hpp"
#include <chrono>
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int count(resultant_detail::Coefficients b){struct Node{resultant_detail::Coefficients b;int depth;};std::vector<Node>pending{{b,0}};int solved=0,tests=0,unknown=0;while(!pending.empty()){auto n=pending.back();pending.pop_back();if(++tests>256){++unknown;continue;}if(resultant_detail::excludes(n.b))continue;int prev=0,v=0;bool good=true;for(auto x:n.b){auto s=x.sign();if(s==2){good=false;break;}if(s){if(prev&&prev!=s)++v;prev=s;}}if(good&&v==1&&n.depth>=6){++solved;continue;}if(n.depth>=12){++unknown;continue;}auto h=resultant_detail::split(n.b);pending.push_back({h.first,n.depth+1});pending.push_back({h.second,n.depth+1});}std::cout<<" solved="<<solved<<" unknown="<<unknown<<" tests="<<tests;return unknown;}
int main(){Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};double lo=.47572172651621586,hi=1.4230160099112599;lo=interval_detail::down(lo*lo);hi=interval_detail::up(hi*hi);
for(int tier:{64,80}){auto t=std::chrono::steady_clock::now();auto b=tier==64?resultant64_detail::bernstein(p,lo,hi):resultant_detail::bernstein(p,lo,hi);double dt=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();std::cout<<tier<<" construct="<<dt;count(b);std::cout<<"\n";}}
