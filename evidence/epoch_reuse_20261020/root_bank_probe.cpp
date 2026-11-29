#include "lcbinint/magnification/point_source_magnifier.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
using namespace lcbinint;
struct Row {double s,x,y;};
struct State {magnification::PointSourceMagnifier point;Row previous{};int age=-1;};
int main(int argc,char**argv) {
 std::ifstream input(argv[1],std::ios::binary);std::uint64_t n;double q;input.read((char*)&n,8);input.read((char*)&q,8);std::vector<Row> rows(n);input.read((char*)rows.data(),n*sizeof(Row));
 if(!input)return 1;
 std::vector<int> order(n);std::iota(order.begin(),order.end(),0);std::stable_sort(order.begin(),order.end(),[&](int a,int b){return rows[a].s<rows[b].s;});
 std::vector<double> reference(n);const double m1=1/(1+q);
 for(int rep=-1;rep<5;++rep)for(int k=0;k<6;++k) {
  const int bank_sizes[]={1,4,8,16,32,64};const int size=bank_sizes[rep<0?0:(k+rep)%6];if(rep<0&&k>0)continue;
  std::vector<State> bank(size);std::vector<double> values(n);int nearby=0;
  const auto start=std::chrono::steady_clock::now();const auto cpu=std::clock();
  for(int step=0;step<int(n);++step) {
   const int index=order[step];const auto& row=rows[index];int best=-1,oldest=0;double distance=.25*.25;
   for(int i=0;i<size;++i) {
    if(bank[i].age<bank[oldest].age)oldest=i;
    if(bank[i].age<0||std::abs(row.s-bank[i].previous.s)>.01*(1+bank[i].previous.s))continue;
    const auto& prev=bank[i].previous;double dx=(row.x-prev.x)-m1*(row.s-prev.s),dy=row.y-prev.y,d=dx*dx+dy*dy;
    if(d<=distance){distance=d;best=i;}
   }
   if(best<0)best=oldest;else ++nearby;
   auto& state=bank[best];values[index]=state.point.binary_safety_diagnostic_cached(row.s,q,{row.x,row.y}).magnification;state.previous=row;state.age=step;
  }
  const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();double cpu_seconds=double(std::clock()-cpu)/CLOCKS_PER_SEC;double error=0;
  if(rep<0)reference=values;else for(int i=0;i<int(n);++i)error=std::max(error,std::abs(values[i]-reference[i])/std::max(1.,std::abs(reference[i])));
  std::cout<<"{\"rep\":"<<rep<<",\"bank\":"<<size<<",\"seconds\":"<<seconds<<",\"cpu_seconds\":"<<cpu_seconds<<",\"nearby\":"<<nearby<<",\"max_scaled_difference\":"<<error<<"}"<<std::endl;
  if(error>1e-8)return 2;
 }
}
