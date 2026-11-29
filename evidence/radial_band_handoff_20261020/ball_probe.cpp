#include "ball_bernstein.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <chrono>
using namespace lcbinint::algebraic_boundary;
namespace exact=lcbinint::algebraic_boundary::exact_support_detail;
namespace bound=ball_bernstein_experiment;
int main(){std::vector<PrimaryFrame> rows;std::ifstream f("evidence/source_root_clearance_20261020/seed-geometry-baseline.csv");std::string line;std::getline(f,line);while(std::getline(f,line)){for(char& c:line)if(c==',')c=' ';std::istringstream in(line);int index;double s,q,x,y;in>>index>>s>>q>>x>>y;rows.push_back(PrimaryFrame::from({x,y,.0012494568390355699,q,s,true}));}
 std::cout<<"rep,precision,completed,refused,old_seconds,new_with_fallback_seconds\n";
 for(int rep=0;rep<5;++rep)for(int precision:{128,192,224}){double old_time=0,new_time=0;int completed=0,refused=0;for(auto pf:rows){exact::Result old;bound::Result candidate;double ot=0,nt=0;auto baseline=[&](){auto t=std::chrono::steady_clock::now();old=exact::isolate(pf);ot=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();};auto proposal=[&](){auto t=std::chrono::steady_clock::now();auto first=bounded_bernstein_experiment::initial(pf);candidate=bound::isolate_box(first,precision);if(!candidate.completed){auto fallback=exact::isolate_bernstein(std::move(first));if(!fallback.completed)throw std::runtime_error("fallback failed");}nt=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();};if(rep%2){proposal();baseline();}else{baseline();proposal();}old_time+=ot;new_time+=nt;if(!old.completed)return 1;if(!candidate.completed){++refused;continue;}++completed;if(candidate.boxes.size()!=old.boxes.size())return 2;for(std::size_t i=0;i<old.boxes.size();++i){auto&a=old.boxes[i];auto&b=candidate.boxes[i];if(!(b.lo<=a.hi&&b.hi>=a.lo))return 3;if((a.b[0]>0?1:-1)!=bound::sign(b.b[0],b.radius)||(a.b[14]>0?1:-1)!=bound::sign(b.b[14],b.radius))return 4;}}
 std::cout<<rep<<','<<precision<<','<<completed<<','<<refused<<','<<old_time<<','<<new_time<<'\n'<<std::flush;
 }
}
