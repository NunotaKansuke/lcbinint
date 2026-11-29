#include "lcbinint/magnification/point_source_magnifier.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
using namespace lcbinint;
int main(){std::ifstream f("evidence/source_root_clearance_20261020/seed-geometry-baseline.csv");std::string line;std::getline(f,line);magnification::PointSourceMagnifier point;while(std::getline(f,line)){for(char& c:line)if(c==',')c=' ';std::istringstream in(line);int index;double s,q,x,y;in>>index>>s>>q>>x>>y;std::cout<<index<<','<<point.binary_images(s,q,{x,y}).size()<<'\n';}}
