from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/patterson_stream.hpp');s=p.read_text();a=s.index(' bool build_curve(')
s=s[:a]+''' struct RuleView {const std::vector<double>& x;const std::vector<double>& w;const std::vector<double>& interp;};
 static RuleView integration_rule(int level,bool weighted,bool limb=false){
  if(weighted){const auto& q=limb?linear_radial_rule(level):radial_rule(level,true);return {q.x,q.w,q.interp};}
  const auto& q=patterson_rule(level);return {q.x,q.w,q.interp};
 }
''' +s[a:];s=s.replace('const auto& rule=patterson_rule(level);if(rule.x.size()>7)','const auto rule=integration_rule(level,weighted_&&cell.kind==0);if(rule.x.size()>7)');s=s.replace('for(auto& cell:cells_){for(double x:probes.x)','for(auto& cell:cells_){const auto final_probes=integration_rule(2,weighted_&&cell.kind==0);for(double x:final_probes.x)');s=s.replace('const auto& rule=weighted?weighted_patterson_rule(lev,1):patterson_rule(lev);const auto& limb_rule=weighted?weighted_patterson_rule(lev,2):rule;','const auto rule=integration_rule(lev,weighted);const auto limb_rule=integration_rule(lev,weighted,true);');s=s.replace('const int minimum=map_.a>=tuning.selected_lo&&map_.b<=tuning.selected_hi?tuning.minimum_radial:3;','const int minimum=weighted_&&!uniform_?4:(map_.a>=tuning.selected_lo&&map_.b<=tuning.selected_hi?tuning.minimum_radial:3);');p.write_text(s)
