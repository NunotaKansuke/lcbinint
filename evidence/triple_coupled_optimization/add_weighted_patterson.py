from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/patterson_rule.hpp');s=p.read_text();pos=s.rfind('\n}')
s=s[:pos]+'''
// Same nested nodes, with endpoint weights integrated analytically in a
// Chebyshev basis. mode1: sqrt(1-x*x), mode2: 1-x*x. Only the certified
// isolated fold component selects these rules.
inline PattersonRule make_weighted_patterson(int level,int mode){
 PattersonRule out=patterson_rule(level);const int n=int(out.x.size());std::array<std::array<long double,32>,31> a{};
 const long double pi=std::acos(-1.L);const auto moment=[](int j)->long double{return j%2?0:2.L/(1.L-j*j);};
 for(int k=0;k<n;++k){long double before=1,current=out.x[k];a[0][k]=1;if(n>1)a[1][k]=current;for(int j=2;j<n;++j){const long double next=2.L*out.x[k]*current-before;a[j][k]=next;before=current;current=next;}}
 for(int j=0;j<n;++j)a[j][n]=mode==1?(j==0?pi/2:(j==2?-pi/4:0)):(.5L*moment(j)-.25L*(moment(j+2)+moment(std::abs(j-2))));
 for(int j=0;j<n;++j){int pivot=j;for(int k=j+1;k<n;++k)if(std::abs(a[k][j])>std::abs(a[pivot][j]))pivot=k;std::swap(a[j],a[pivot]);const auto d=a[j][j];if(d==0)throw std::runtime_error("weighted Patterson singular");for(int k=j;k<=n;++k)a[j][k]/=d;
  for(int i=0;i<n;++i)if(i!=j){const auto factor=a[i][j];for(int k=j;k<=n;++k)a[i][k]-=factor*a[j][k];}}
 for(int k=0;k<n;++k)out.w[k]=double(a[k][n]);return out;
}
inline const PattersonRule& weighted_patterson_rule(int level,int mode){
 static const std::array<PattersonRule,5> uniform{make_weighted_patterson(1,1),make_weighted_patterson(2,1),make_weighted_patterson(3,1),make_weighted_patterson(4,1),make_weighted_patterson(5,1)};
 static const std::array<PattersonRule,5> limb{make_weighted_patterson(1,2),make_weighted_patterson(2,2),make_weighted_patterson(3,2),make_weighted_patterson(4,2),make_weighted_patterson(5,2)};
 return (mode==1?uniform:limb).at(level-1);
}
''' +s[pos:];p.write_text(s)
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/patterson_stream.hpp');s=p.read_text();s=s.replace('weighted_(false){zero_errors_','weighted_(weighted){zero_errors_');s=s.replace(' void real_cells(){',' void real_cells(){\n  if(weighted_){cells_.push_back({0,{map_.a,map_.b,false,false},0,1});return;}');s=s.replace('if(charts_checked_)return false;','if(charts_checked_||weighted_)return false;');s=s.replace('const auto& rule=patterson_rule(lev);const auto& limb_rule=rule;','const auto& rule=weighted?weighted_patterson_rule(lev,1):patterson_rule(lev);const auto& limb_rule=weighted?weighted_patterson_rule(lev,2):rule;');s=s.replace('tuning.minimum_radial:3;','(weighted_?2:tuning.minimum_radial):(weighted_?2:3);');p.write_text(s)
