#include "lcbinint/magnification/algebraic_boundary/radial_support_seeds.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::exact_support_detail;
int main(){auto zero=Dyadic(0)*Dyadic(.1);std::cout<<"zero exponent="<<zero.e<<std::endl;try{auto result=angular_roots({Dyadic(1),Dyadic(0),Dyadic(0),Dyadic(0),zero});std::cout<<"completed="<<result.completed<<" roots="<<result.boxes.size()<<std::endl;return result.completed&&result.boxes.empty()?0:2;}catch(const std::exception& error){std::cout<<"exception="<<error.what()<<std::endl;return 1;}}
