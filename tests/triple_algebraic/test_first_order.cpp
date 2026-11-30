#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
// A narrow image arc near the real-axis lens in public triple case 508.
static void check_pole_limb_node() {
 using Q=local_precision::Q;
 const double r=10.000000000009305, mass=101.+1e-8;
 Geometry p{-.91802067001104448,-.39668484446513819,1.,1e-8/mass,100./mass,10.,5.,0.};
 const Q mid=Q(3.4435914146792998e-14),half=Q(8.6809234251379966e-14);
 std::array<Q,8> dm{},dh{};
 std::array<double,8> dr{},tangent{};
 for(int j=0;j<8;++j){dm[j]=mid*(j+1);dh[j]=-half/(j+1);dr[j]=1e-12*(j+1);}
 shape_gradient_detail::PoleLimbArc arc(r,p,half,dm,dh,1e-5),strict(r,p,half,dm,dh,1e-20);
 for(double x:{-.5,0.,.5}){
  const Q theta=mid+half*x;const double shape=1-x*x;
  double flux=0;
  require(arc.node(theta,x,shape,p,dr,flux,tangent),"near-pole enclosed node");
  const auto q=local_precision::evaluate<true>(Q(r),theta,p);
  const Q root=sqrtq(q.phi/shape),reference=Q(r)*half*root;
  require(fabsq(flux-reference)<=1e-10*fabsq(reference),"near-pole flux versus binary128");
  for(int j=0;j<8;++j){
   const Q dphi=q.dp[j]+q.dR*dr[j]+q.dtheta*(dm[j]+x*dh[j]);
   const Q expected=(dr[j]*half+r*dh[j])*root+r*half*dphi/(2*shape*root);
   require(fabsq(tangent[j]-expected)<=1e-10*(fabsq(expected)+1./r),"near-pole tangent versus binary128");
  }
  require(!strict.node(theta,x,shape,p,dr,flux,tangent),"tight gate requests binary128");
 }
}
int main(){
 check_pole_limb_node();
 int physical_fields=0;
 for(int i=0;i<720;++i){Geometry p{.1+.02*std::sin(i*.41),.15,.015+.3*(1+std::sin(i*.27)),.2,.08,1.,-.4,.6};const double R=.1+1.8*(i+.5)/720,theta=i*.618;shape_gradient_detail::Ray ray(p,R);double ea,eb,curvature;const auto x=ray.sample<true,true>(theta,ea),y=ray.sample<true,true>(theta,eb,&curvature);const auto check=[&](double a,double b){require(std::isfinite(a)&&std::abs(a-b)<=2e-13*(1+std::abs(b)),"real physical kernel versus curvature reference");++physical_fields;};check(x.phi,y.phi);check(x.dR,y.dR);check(x.dtheta,y.dtheta);check(ray.angular_slope(theta),y.dtheta);check(ea,eb);for(int j=0;j<8;++j)check(x.dp[j],y.dp[j]);
  for(bool radial:{false,true}){shape_gradient_detail::Ray::Core core;double error=0;
   if(radial)ray.sample<false,true>(theta,error,nullptr,&core);else ray.sample<false,false>(theta,error,nullptr,&core);
   Evaluation<true> retained;ray.add_parameters(retained,core);check(retained.phi,x.phi);check(retained.dR,x.dR);check(retained.dtheta,x.dtheta);for(int j=0;j<8;++j)check(retained.dp[j],x.dp[j]);
  }
 }
 const int degrees[]={1,5,11,23,47};int moments=0;
 for(int level=1;level<=5;++level){const auto& q=patterson_rule(level);for(int power=0;power<=degrees[level-1];++power){long double sum=0;for(std::size_t k=0;k<q.x.size();++k)sum+=(long double)q.w[k]*std::pow((long double)q.x[k],power);const long double exact=power%2?0:2.L/(power+1);require(std::abs(sum-exact)<2e-14L,"Patterson analytic moment");++moments;}
  if(level>1){const auto& old=patterson_rule(level-1);for(std::size_t j=0;j<old.x.size();++j)require(q.x[2*j+1]==old.x[j],"bitwise nested radial nodes");}
 }
 int embedded_moments=0;
 for(int level=3;level<=5;++level){const auto& q=patterson_rule(level);const auto& e=embedded_patterson_detail::embedded_radial_rule(level);for(double w:e.weights)require(w>0,"positive embedded Patterson weights");for(int d=0;d<int(e.slots.size());++d){double sum=0;for(std::size_t j=0;j<e.slots.size();++j)sum+=e.weights[j]*std::pow(q.x[e.slots[j]],d);require(std::abs(sum-(d%2?0:2./(d+1)))<2e-13,"embedded Patterson polynomial moment");++embedded_moments;}}
 packet_cache_detail::DyadicPacketCache<double> packets;unsigned evaluations=0;
 for(unsigned level=1;level<=8;++level){packets.prepare(level);for(unsigned k=1;k<(1u<<level);++k){const auto index=packet_cache_detail::slot(level,k);const double coordinate=double(k)/(1u<<level);if(!packets.contains(index)){packets[index]=coordinate;++evaluations;}require(packets[index]==coordinate,"nested packet identity");}packets.finish(level);require(evaluations==(1u<<level)-1,"one packet evaluation per new dyadic node");}
 Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};const double a=.89,b=.90;
 const auto panel=[&](const Geometry& geometry){PattersonPanel<true> out(geometry,a,b,false,false,{},nullptr,0,1e-8,true,false,0);auto topology=angular_topology((a+b)*.5,geometry);require(topology.completed,"fixed band topology");out.set_certified_band(topology,a,b);return out;};
 auto g=panel(p);require(g.refine(3,2),"first order coarse panel");const auto coarse=g.work().evaluations;require(g.refine(5,2),"first order retained refinement");const auto fine=g.work().evaluations;require(fine>coarse,"refinement adds tangent work");require(g.refine(5,2)&&g.work().evaluations==fine,"same request reuses complete packets");auto fresh=panel(p);require(fresh.refine(5,2),"fresh fine panel");require(fresh.work().evaluations==fine,"incremental refinement computes each packet once");
 double Geometry::* fields[]={&Geometry::X,&Geometry::Y,&Geometry::rho,&Geometry::m1,&Geometry::m2,&Geometry::a,&Geometry::bx,&Geometry::by};
 for(int j=0;j<8;++j)for(double h:{1e-5,3e-6}){auto plus=p,minus=p;plus.*fields[j]+=h;minus.*fields[j]-=h;RadialPanel<> vp(plus,a,b),vm(minus,a,b);require(vp.refine(7,2)&&vm.refine(7,2),"independent value panels");const double fd=(vp.result().f0-vm.result().f0)/(2*h),actual=g.result().df0[j];if(std::abs(actual-fd)>2e-7+2e-5*std::abs(fd)){std::cerr<<j<<" "<<h<<" "<<actual<<" "<<fd<<"\n";return 1;}}
 PattersonPanel<true> ld(p,a,b,false,false,{},nullptr,0,1e-8,false,false,1);auto ld_band=angular_topology((a+b)*.5,p);require(ld_band.completed,"LD fixed band topology");ld.set_certified_band(ld_band,a,b);require(ld.refine(5,4),"LD fixed band transport");
 for(int j=0;j<8;++j)for(double h:{1e-5,3e-6}){auto plus=p,minus=p;plus.*fields[j]+=h;minus.*fields[j]-=h;RadialPanel<> vp(plus,a,b),vm(minus,a,b);require(vp.refine(7,7)&&vm.refine(7,7),"independent LD value panels");const double fd=(vp.result().fh-vm.result().fh)/(2*h),actual=ld.result().dfh[j];require(std::abs(actual-fd)<=2e-7+2e-5*std::abs(fd),"LD first order versus independent scalar FD");}
 // The same first-order physical packets must also work with Fejer nodes.
 // Compare against the independent value-only radial/angular implementation.
 for(double limb:{0.,1.}){
  FejerPanel<true> fg(p,a,b,false,false,{},nullptr,0,1e-8,limb==0,false,limb);
  fg.set_certified_band(ld_band,a,b);require(fg.refine(3,4),"Fejer coarse transport");
  const auto old_work=fg.work().evaluations;require(fg.refine(5,4),"Fejer nested upgrade");
  const auto new_work=fg.work().evaluations;require(new_work>old_work,"Fejer upgrade adds packets");
  require(fg.refine(5,4)&&fg.work().evaluations==new_work,"Fejer retains tangent packets");
  for(int j=0;j<8;++j)for(double h:{1e-5,3e-6}){
   auto plus=p,minus=p;plus.*fields[j]+=h;minus.*fields[j]-=h;
   RadialPanel<> vp(plus,a,b),vm(minus,a,b);
   require(vp.refine(7,7)&&vm.refine(7,7),"independent Fejer value references");
   const double fd=limb==0?(vp.result().f0-vm.result().f0)/(2*h):(vp.result().fh-vm.result().fh)/(2*h);
   const double actual=limb==0?fg.result().df0[j]:fg.result().dfh[j];
   require(std::abs(actual-fd)<=2e-7+2e-5*std::abs(fd),"Fejer first order versus scalar FD");
  }
 }
 // Regression: three discovery positions miss a nearby complex fold on
 // this geometry. Growing the Fejer lattice must revisit the chart search.
 {
  Geometry q{.11679707353164853,.06909304634121483,.26444043517414206,
      .07859522928565225,.019793312681219057,1.244802050913814,
      -.6129645179471843,.41248665883383057};
  IntegrationOptions options;options.absolute_tolerance=0;options.relative_tolerance=1e-3;
  const auto fg=integrate_fejer_first_order(q,0,options);
  require(fg.converged&&fg.gradient_valid,"Fejer complex-fold discovery regression");
  options.relative_tolerance=1e-8;options.maximum_refinements=1000;
  for(double h:{1e-5,3e-6}){
   auto plus=q,minus=q;plus.m2+=h;minus.m2-=h;
   const auto vp=integrate_value(plus,0,options),vm=integrate_value(minus,0,options);
   require(vp.converged&&vm.converged,"complex-fold independent scalar references");
   const double fd=(vp.magnification-vm.magnification)/(2*h);
   require(std::abs(fg.normalized.df0[4]-fd)<=1e-4+2e-4*std::abs(fd),"complex-fold scalar FD regression");
  }
 }
 // Check all five fields of the complex Newton system on the real slice
 // against independent automatic differentiation of the physical lens map.
 for(bool chart:{false,true})for(double r:{.4,.9,1.4})for(double t:{-.7,-.1,.2,.8}){
  const auto ref=physical_detail::physical(r,t,p,chart);
  require(bool(ref),"physical event reference");
  const auto jet=shape_gradient_detail::complex_event(r,t,p,chart);
  const auto near=[](Complex x,double y){return std::abs(x-y)<3e-12*(1+std::abs(y));};
  require(near(jet.v,ref->v)&&near(jet.r,ref->r)&&near(jet.t,ref->t)&&
          near(jet.rt,ref->rt)&&near(jet.tt,ref->tt),"stationary event versus physical jet");
 }
 int root_components=0;double root_worst=0;
 for(double r:{.45,.65,.85,1.05,1.25})for(double angle:{-2.,-1.,0.,1.,2.}){const auto pair=shape_gradient_detail::radial_complex_pair(r,angle,.25,1.5,p,true);if(!pair||!pair->material)continue;
  for(int j=0;j<8;++j)for(double h:{1e-5,3e-6}){auto plus=p,minus=p;plus.*fields[j]+=h;minus.*fields[j]-=h;const auto hi=shape_gradient_detail::radial_complex_pair(r,angle,.25,1.5,plus),lo=shape_gradient_detail::radial_complex_pair(r,angle,.25,1.5,minus);if(!hi||!lo||std::abs(hi->center-pair->center)>.01||std::abs(lo->center-pair->center)>.01)continue;
   for(auto comparison:{std::pair<double,double>{pair->center_motion[j],(hi->center-lo->center)/(2*h)},std::pair<double,double>{pair->scale_motion[j],(hi->scale-lo->scale)/(2*h)}}){root_worst=std::max(root_worst,std::abs(comparison.first-comparison.second)/(1+std::abs(comparison.second)));++root_components;}
  }
 }
 require(root_components>=32&&root_worst<2e-6,"holomorphic stationary-root transport FD");
 std::cout<<embedded_moments<<" embedded moments, "<<physical_fields<<" physical fields, "<<moments<<" moments, retained first-order packets, 32 independent U/LD scalar FD checks, "<<root_components<<" stationary-root FD components\n";
}
