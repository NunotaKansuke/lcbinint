#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include <quadmath.h>
#include <iostream>
namespace tr=lcbinint::algebraic_boundary::triple;
using Q=__float128;using C=tr::coefficient_detail::C<Q>;
Q norm(C a){return a.re*a.re+a.im*a.im;}
C inv_conj(C a){return a*C{1/norm(a)};}
int main(){
 tr::Geometry p{.1,.15,.03,.2,.08,1.,-.4,.6};
 // Deliberately rounded proposals: proof must enclose a true solution rather
 // than trusting the accuracy of the point-solver coordinates.
 const tr::Complex proposals[]={{-.349704,.504915},{.660864,-.0497144},{1.30026,-.0920091},{.278257,1.00088}};
 int balls=0,checks=0;
 for(auto proposal:proposals){
  auto ball=tr::regular_support_detail::image_ball(proposal,p);if(!ball)continue;++balls;
  auto lens=p.lenses();auto masses=p.masses();int pole=0;double largest=-1;
  for(int j=0;j<3;++j){double strength=masses[j]/std::norm(proposal-lens[j]);if(strength>largest){largest=strength;pole=j;}}
  const Q m[3]={Q(1)-Q(p.m1)-Q(p.m2),Q(p.m1),Q(p.m2)};
  tr::Complex kdouble{};for(int j=0;j<3;++j){auto v=tr::inverse_conjugate(proposal-lens[j]);kdouble+=masses[j]*v*v;}
  const C k0{Q(kdouble.real()),Q(kdouble.imag())};const Q det=Q(1-std::norm(kdouble));
  bool newton_valid=true,dominant_valid=true;

  for(int i=0;i<16;++i)for(int k=0;k<16;++k){
   Q phi=2*acosq(Q(-1))*i/16,angle=2*acosq(Q(-1))*k/16;
   C z{Q(proposal.real())+Q(ball->r)*cosq(phi),Q(proposal.imag())+Q(ball->r)*sinq(phi)};
   C source{Q(p.X)+Q(p.rho)*cosq(angle),Q(p.Y)+Q(p.rho)*sinq(angle)};
   C H=z-source,shear{};
   for(int j=0;j<3;++j)if(j!=pole){auto v=inv_conj(z-C{Q(lens[j].real()),Q(lens[j].imag())});H=H-C{m[j]}*v;shear=shear+C{m[j]}*v*v;}
   C image=C{Q(lens[pole].real()),Q(lens[pole].imag())}+C{m[pole]}*inv_conj(H);
   C displacement=image-C{Q(proposal.real()),Q(proposal.imag())};
   Q contraction=m[pole]*(1+sqrtq(norm(shear)))/norm(H);
   dominant_valid=dominant_valid && norm(displacement)<Q(ball->r)*Q(ball->r) && contraction<1;
   const auto own=inv_conj(z-C{Q(lens[pole].real()),Q(lens[pole].imag())});
   const C f=H-C{m[pole]}*own,kappa_at_sample= shear+C{m[pole]}*own*own;
   const C mapped=z-(f-k0*tr::coefficient_detail::conj(f))*C{1/det};
   const C delta=mapped-C{Q(proposal.real()),Q(proposal.imag())};
   const C alpha=C{1}-(C{1}-k0*tr::coefficient_detail::conj(kappa_at_sample))*C{1/det},beta=(kappa_at_sample-k0)*C{-1/det};
   newton_valid=newton_valid && norm(delta)<Q(ball->r)*Q(ball->r) && sqrtq(norm(alpha))+sqrtq(norm(beta))<1;
   ++checks;
  }
  if(!newton_valid && !dominant_valid)throw std::runtime_error("IFT proof lost independent promoted map samples");
 }
 if(!balls)throw std::runtime_error("IFT proof fixture was not exercised");
 std::cout<<"PASS: "<<balls<<" certified IFT disks; "<<checks<<" independent quad self-map and contraction boundary samples\n";
}
