#pragma once
namespace lcbinint::algebraic_boundary::triple::shape_gradient_detail {
// Remove the two physical endpoint roots as well as the complex conjugate
// pair. Endpoint motion is combined with the factor before quadrature;
// no separately singular coefficient/end-motion moments are formed.
template<class Work> std::optional<PairIntegral<8>> double_deflated_critical(
 const root_pair_detail::Arc<8>& a,const root_pair_detail::Jet<8>& lower,const root_pair_detail::Jet<8>& upper,int order,Work& work){
 using J=root_pair_detail::Jet<8>;using root_pair_detail::root;
 const J h=root(-a.pair.square);const auto sinhj=[](const J& x){J y(std::sinh(x.value));const double c=std::cosh(x.value);for(int j=0;j<8;++j)y.dp[j]=c*x.dp[j];return y;};
 const J tl=a.pair.mean+h*sinhj(lower),th=a.pair.mean+h*sinhj(upper),sum=tl+th,product=tl*th;
 if(!(th.value>tl.value))return std::nullopt;
 const auto& q=a.pair.quotient;std::array<J,3> cofactor{J{},J{},q[4]};cofactor[1]=q[3]+sum*cofactor[2];cofactor[0]=q[2]+sum*cofactor[1]-product*cofactor[2];
 const double mid=.5*(tl.value+th.value),old=(((q[4].value*mid+q[3].value)*mid+q[2].value)*mid+q[1].value)*mid+q[0].value;
 const double reduced=(mid-tl.value)*(mid-th.value)*((cofactor[2].value*mid+cofactor[1].value)*mid+cofactor[0].value);
 if(!(old>0&&std::abs(old-reduced)<=1e-7*old))return std::nullopt;
 const double span=upper.value-lower.value,v=a.pair.square.value,H=h.value;if(!(span>0&&v<0))return std::nullopt;
 std::array<double,14> total{};const int cells=std::max(1,int(std::ceil(span)));
 for(int cell=0;cell<cells;++cell){const bool left=cell==0,right=cell+1==cells;const FoldRadialMap unit{0,1,left,right};
#ifdef LCBININT_TRIPLE_DOUBLE_DEFLATED_LOW_ORDER
  const auto& rule=gauss_rule(left||right?8:4);
#else
  const auto& rule=gauss_rule(left||right?std::max(16,2*order):order);
#endif
  for(std::size_t k=0;k<rule.x.size();++k){const auto node=unit(rule.x[k]);const double alpha=(cell+node[0])/cells,u=lower.value+span*alpha,sh=std::sinh(u),ch=std::cosh(u),t=a.pair.mean.value+H*sh,one=1+t*t;
   const double S=(cofactor[2].value*t+cofactor[1].value)*t+cofactor[0].value,St=2*cofactor[2].value*t+cofactor[1].value;
   const double fl=2*H*std::sinh(.5*span*alpha)*std::cosh(.5*(u+lower.value)),fr=2*H*std::sinh(.5*span*(1-alpha))*std::cosh(.5*(upper.value+u));
   std::array<double,2> inv{};double den=one*one*one,denSlope=6*t/one;
   for(int d=0;d<2;++d){const auto& p=a.poles[d];const double b=(p[2].value*t+p[1].value)*t+p[0].value;if(!(b>0))return std::nullopt;inv[d]=1/b;den*=b;denSlope+=(2*p[2].value*t+p[1].value)*inv[d];}
   const double ratio=-fl*fr*S/den;if(!(ratio>0&&std::isfinite(ratio)))return std::nullopt;
   const double f=2*a.inverse_rho*(-v)*ch*ch*std::sqrt(ratio),w=rule.w[k]*span/cells*node[1]*f,T=.5*(St/S-denSlope),base=2*sh/ch+T*H*ch;
   const double C=.25*(alpha/std::tanh(.5*span*alpha)+(1-alpha)/std::tanh(.5*span*(1-alpha))),L=std::tanh(.5*(u+lower.value)),U=std::tanh(.5*(upper.value+u));
   total[0]+=w;total[1]+=w*T;total[2]+=w*(1.5/v-T*sh/(2*H));
   double power=1;for(int d=0;d<3;++d){total[3+d]+=.5*w*power/S;power*=t;}
   for(int d=0;d<2;++d){power=1;for(int e=0;e<3;++e){total[6+3*d+e]-=.5*w*power*inv[d];power*=t;}}
   total[12]+=w*(base*(1-alpha)-C+.25*((2-alpha)*L+(1-alpha)*U)-1/span);
   total[13]+=w*(base*alpha+C+.25*(alpha*L+(1+alpha)*U)+1/span);++work.evaluations;
  }
 }
 PairIntegral<8> out;out.flux=total[0];for(int j=0;j<8;++j){double d=-total[0]*a.rho.dp[j]*a.inverse_rho+total[1]*a.pair.mean.dp[j]+total[2]*a.pair.square.dp[j]+total[12]*lower.dp[j]+total[13]*upper.dp[j];for(int k=0;k<3;++k)d+=total[3+k]*cofactor[k].dp[j];for(int k=0;k<2;++k)for(int e=0;e<3;++e)d+=total[6+3*k+e]*a.poles[k][e].dp[j];if(!std::isfinite(d))return std::nullopt;out.gradient[j]=d;}return out;
}
}
