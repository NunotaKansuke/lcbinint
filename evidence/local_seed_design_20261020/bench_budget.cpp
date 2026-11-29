#include "lcbinint/magnification/binary_local_seeds.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <chrono>
using namespace lcbinint;
int main(){struct Row{double s,q,x,y;};std::vector<Row> rows;std::ifstream f("evidence/source_root_clearance_20261020/seed-geometry-baseline.csv");std::string line;std::getline(f,line);while(std::getline(f,line)){for(char& c:line)if(c==',')c=' ';std::istringstream in(line);int i;Row row;in>>i>>row.s>>row.q>>row.x>>row.y;rows.push_back(row);}for(int budget:{128,192,256,512,1024}){auto start=std::chrono::steady_clock::now();int count=0;long nodes=0;for(auto row:rows){auto r=magnification::detail::binary_local_image_seeds(row.s,row.q,{row.x,row.y},.0012494568390355699,budget);count+=r.completed;nodes+=r.nodes;}std::cout<<budget<<','<<count<<','<<nodes<<','<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';}}
