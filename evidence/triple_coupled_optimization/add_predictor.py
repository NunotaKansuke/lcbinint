from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/patterson_stream.hpp')
s=p.read_text();s=s.replace('struct Cell {int kind=0;FoldRadialMap coordinates;double center=0,scale=1;};','''// Hermite interpolation is only a root predictor. Every predicted endpoint
 // still passes physical Newton, orientation, membership and disjointness.
 struct Curve {int n=0,count=0;std::array<double,7> x{},w{},d{};std::array<std::array<std::array<double,4>,3>,7> data{};};
 struct Cell {int kind=0;FoldRadialMap coordinates;double center=0,scale=1;std::shared_ptr<Curve> curve;};''')
pos=s.index(' bool proposal(')
s=s[:pos]+''' bool build_curve(Cell& cell,int level){
  const auto& rule=patterson_rule(level);if(rule.x.size()>7)return false;
  auto curve=std::make_shared<Curve>();curve->n=int(rule.x.size());
  for(int k=0;k<curve->n;++k){const auto node=mapped(cell,rule.x[k]);auto it=context_->points.find(node[0]);if(it==context_->points.end()||it->second.anchor.radius!=node[0])return false;const auto& anchor=it->second.anchor;
   if(!anchor.count||anchor.count>3||(k&&int(anchor.count)!=curve->count))return false;curve->count=int(anchor.count);curve->x[k]=rule.x[k];
   std::array<bool,3> used{};
   for(int a=0;a<curve->count;++a){int selected=a;double shift=0;
    if(k){double best=INFINITY;for(int b=0;b<curve->count;++b)if(!used[b]){const auto& arc=anchor.arcs[b];const double mean=.5*(arc.lo+arc.hi),ref=curve->data[k-1][a][0],delta=std::remainder(mean-ref,2*std::acos(-1.));if(std::abs(delta)<best){best=std::abs(delta);selected=b;shift=ref+delta-mean;}}}
    used[selected]=true;const auto& arc=anchor.arcs[selected];const double jac=(cell.kind==3?-1:1)*node[1];
    curve->data[k][a]={.5*(arc.lo+arc.hi)+shift,.5*(arc.hi-arc.lo),.5*jac*(arc.dlo+arc.dhi),.5*jac*(arc.dhi-arc.dlo)};
   }
  }
  double largest=0;for(int j=0;j<curve->n;++j){double w=1,d=0;for(int k=0;k<curve->n;++k)if(k!=j){const double dx=curve->x[j]-curve->x[k];w/=dx;d+=1/dx;}curve->w[j]=w;curve->d[j]=d;largest=std::max(largest,std::abs(w));}for(int j=0;j<curve->n;++j)curve->w[j]/=largest;
  cell.curve=std::move(curve);return true;
 }
 bool predict(const Cell& cell,double x,AngularTopology& result)const{
  if(!cell.curve||!band_)return false;const auto& c=*cell.curve;std::array<double,7> l{};double sum=0;
  for(int k=0;k<c.n;++k){const double dx=x-c.x[k];if(std::abs(dx)<8*std::numeric_limits<double>::epsilon())return false;l[k]=c.w[k]/dx;sum+=l[k];}if(!std::isfinite(sum)||sum==0)return false;
  result=*band_;result.arcs.resize(c.count);
  for(int a=0;a<c.count;++a){double mean=0,half=0;for(int k=0;k<c.n;++k){const double dx=x-c.x[k],lk=l[k]/sum,h=(1-2*dx*c.d[k])*lk*lk,q=dx*lk*lk;mean+=h*c.data[k][a][0]+q*c.data[k][a][2];half+=h*c.data[k][a][1]+q*c.data[k][a][3];}if(!(half>0&&std::isfinite(mean)&&std::isfinite(half)))return false;result.arcs[a]={mean-half,mean+half};}return true;
 }
''' + s[pos:]
s=s.replace('bool point(double R,Point*& output){','bool point(double R,Point*& output,const AngularTopology* predicted=nullptr){')
s=s.replace('AngularTopology topology;double seed_radius=R;Anchor anchor;if(!proposal(R,topology,seed_radius,anchor))return false;','AngularTopology topology;double seed_radius=R;Anchor anchor;if(predicted&&found==context_->points.end())topology=*predicted;else if(!proposal(R,topology,seed_radius,anchor))return false;',1)
s=s.replace('   complex_cells();\n  }','''   complex_cells();
   for(auto& cell:cells_){for(double x:probes.x){Point* geometry=nullptr;if(!geometry_point(mapped(cell,x)[0],geometry))return false;}build_curve(cell,2);}
  }''')
s=s.replace('for(const auto& cell:cells_){const double start0','for(auto& cell:cells_){const double start0')
s=s.replace('Point* cached=nullptr;if(!point(node[0],cached))return false;','AngularTopology predicted;const bool predicted_ok=predict(cell,x,predicted);Point* cached=nullptr;if(!point(node[0],cached,predicted_ok?&predicted:nullptr))return false;')
s=s.replace('    const std::array<double,2> cell_value','    if(lev==3)build_curve(cell,3);\n    const std::array<double,2> cell_value')
p.write_text(s)
