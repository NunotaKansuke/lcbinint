#include <bits/stdc++.h>
#include "lcbinint/magnification/point_source_magnifier.hpp"
using namespace lcbinint;
int main(){std::vector<std::array<double,4>> data;std::ifstream in("evidence/algebraic_lom_profile_20261019/geometry.txt");double s,q,x,y;while(in>>s>>q>>x>>y)data.push_back({s,q,x,y});std::stable_sort(data.begin(),data.end(),[](auto a,auto b){return a[0]<b[0];});
for(int rep=0;rep<5;++rep){magnification::PointSourceMagnifier point;auto start=std::chrono::steady_clock::now();double sum=0;std::vector<double> vals;for(auto g:data){auto v=point.binary_safety_diagnostic_cached(g[0],g[1],{g[2],g[3]});sum+=v.magnification;vals.push_back(v.magnification);}std::cout<<std::setprecision(17)<<"seconds "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<" sum "<<sum<<'\n';if(rep==0){std::ofstream out(std::getenv("POINT_OUTPUT"));out<<std::setprecision(17);for(double v:vals)out<<v<<'\n';}}
}
