#include "lcbinint/magnification/binary_caustic_tree.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
using namespace lcbinint;
struct Row {double s,x,y;};
int main(int argc,char**argv){
 std::ifstream f(argv[1],std::ios::binary);std::uint64_t n;double q;f.read((char*)&n,8);f.read((char*)&q,8);std::vector<Row> a(n);f.read((char*)a.data(),n*sizeof(Row));if(!f)return 1;
 std::vector<int> order(n);std::iota(order.begin(),order.end(),0);std::stable_sort(order.begin(),order.end(),[&](int i,int j){return a[i].s<a[j].s;});double rho=std::stod(argv[2]);
 for(int rep=0;rep<3;++rep){magnification::detail::clear_binary_caustic_tree_cache();auto start=std::chrono::steady_clock::now();int accepted=0;double total=0;for(int i:order){const auto& r=a[i];double lower=magnification::detail::binary_caustic_disk_clearance(r.s,q,{r.x,r.y},3*rho,rho);accepted+=lower>3*rho;total+=lower;}std::cout<<"{\"rep\":"<<rep<<",\"seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<",\"accepted\":"<<accepted<<",\"sum_lower_bounds\":"<<total<<"}"<<std::endl;}
}
