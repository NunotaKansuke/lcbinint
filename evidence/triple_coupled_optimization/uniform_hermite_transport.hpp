#pragma once
#include "fused_radius.hpp"
namespace lcbinint::algebraic_boundary::triple::fused_detail {
// Implicit endpoint differentiation. The radial direction is the actual
// quadrature coordinate, including its material chart motion. Physical
// spatial/parameter jets are independent of that chart and may be retained.
template<class T> Mixed uniform_endpoint_transport(const Jet<T>& f,const Mixed& R,T theta){
 const T inv=T(1)/f.t,tr=-f.r*inv;Mixed out{double(theta)};out.r=double(tr*T(R.r));
 for(int j=0;j<8;++j){const T tp=-(f.p[j]+f.r*T(R.p[j]))*inv;
  const T mixed=-((f.rp[j]+f.rr*T(R.p[j])+f.rt*tp)*T(R.r)+f.r*T(R.rp[j])+(f.tp[j]+f.rt*T(R.p[j])+f.tt*tp)*T(out.r))*inv;
  out.p[j]=double(tp);out.rp[j]=double(mixed);
 }return out;
}
}
