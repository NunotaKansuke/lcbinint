#include "lcbinint/magnification/algebraic_boundary/radial_support_plan.hpp"
#include "lcbinint/magnification/binary_local_seeds.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <chrono>
using namespace lcbinint;using namespace lcbinint::algebraic_boundary;
struct Row{double s,q,x,y;};
int main(){std::vector<Row> rows;std::ifstream f("evidence/source_root_clearance_20261020/seed-geometry-baseline.csv");std::string line;std::getline(f,line);while(std::getline(f,line)){for(char& c:line)if(c==',')c=' ';std::istringstream in(line);int index;Row r;in>>index>>r.s>>r.q>>r.x>>r.y;rows.push_back(r);}
 std::cout<<"rep,budget,local_completed,radial_completed,seconds\n";
 for(int rep=0;rep<5;++rep){std::vector<int> budgets{0,16,32,64,128,192};std::rotate(budgets.begin(),budgets.begin()+rep,budgets.end());if(rep%2)std::reverse(budgets.begin(),budgets.end());for(int budget:budgets){magnification::detail::clear_binary_caustic_tree_cache();double seconds=0;int local_completed=0,radial_completed=0;
  for(auto r:rows){const double rho=.0012494568390355699;magnification::detail::binary_caustic_disk_clearance(r.s,r.q,{r.x,r.y},rho,rho);auto start=std::chrono::steady_clock::now();auto local=budget?magnification::detail::binary_local_image_seeds(r.s,r.q,{r.x,r.y},rho,budget):magnification::detail::BinaryLocalSeedResult{};local_completed+=local.completed;if(!local.completed){auto radial=exact_support_detail::radial_plan(PrimaryFrame::from({r.x,r.y,rho,r.q,r.s,true}));if(!radial.completed)return 1;++radial_completed;}seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}
  std::cout<<rep<<','<<budget<<','<<local_completed<<','<<radial_completed<<','<<seconds<<'\n'<<std::flush;
 }}
}
