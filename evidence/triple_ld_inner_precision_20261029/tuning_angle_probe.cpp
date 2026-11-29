#define LCBININT_TRIPLE_DIAGNOSTIC_TUNING 1
#include "lcbinint/magnification/algebraic_boundary/triple/integrator.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/frame.hpp"
#include "lcbinint/model/triple_lens_geometry.hpp"
#include <iostream>
#include <iomanip>
#include <ctime>
using namespace lcbinint;namespace tr=algebraic_boundary::triple;
double cpu(){timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(){int id,j;double t0,u0,tE,alpha,s,q,q2,sep,ang,rho,limb,tol,t;std::cout<<std::setprecision(17);while(std::cin>>id>>j>>t0>>u0>>tE>>alpha>>s>>q>>q2>>sep>>ang>>rho>>limb>>tol>>t){auto g=model::make_triple_lens_geometry_vbm(s,q,sep,ang,q2);std::array<tr::Complex,3>l;for(int k=0;k<3;++k)l[k]={g.lens_positions[k].x,g.lens_positions[k].y};double tau=(t-t0)/tE;tr::Complex source(tau*std::cos(alpha)-u0*std::sin(alpha),tau*std::sin(alpha)+u0*std::cos(alpha));auto f=tr::primary_frame<true>(l,source,rho,g.masses[1],g.masses[2]);tr::PreparedRegularSupport prep;tr::IntegrationOptions opt;opt.absolute_tolerance=0;opt.relative_tolerance=tol;auto plan=prep.plan(f.geometry,tol,opt.event_box_budget,false);for(int method=0;method<7;++method){tr::patterson_tuning={};
if(method==1)tr::patterson_tuning.minimum_radial=4;
if(method==2)tr::patterson_tuning.minimum_radial=5;
if(method==3)tr::patterson_tuning.critical_order=12;
if(method==4)tr::patterson_tuning.chart_width=.5;
if(method==5){tr::patterson_tuning.minimum_radial=5;tr::patterson_tuning.critical_order=12;}
if(method==6){tr::patterson_tuning.minimum_radial=5;tr::patterson_tuning.chart_width=.5;}
tr::patterson_records.clear();double start=cpu();auto r=tr::integrate<true>(f.geometry,limb,opt,plan.completed?&plan:nullptr);double elapsed=cpu()-start;auto physical=f.pullback(r.normalized.df0);double dt0=-(physical[0]*std::cos(alpha)+physical[1]*std::sin(alpha))/tE;double lens_angle=tr::lens_parameter_pullback(physical,s,q,q2,sep,ang,true)[4];double dalpha=physical[0]*(-tau*std::sin(alpha)-u0*std::cos(alpha))+physical[1]*(tau*std::cos(alpha)-u0*std::sin(alpha));std::cout<<"{\"case\":"<<id<<",\"epoch\":"<<j<<",\"controller\":"<<method<<",\"seconds\":"<<elapsed<<",\"converged\":"<<r.converged<<",\"valid\":"<<r.gradient_valid<<",\"reason\":\""<<r.reason<<"\",\"mu\":"<<r.magnification<<",\"t0\":"<<dt0<<",\"alpha\":"<<dalpha<<",\"rho\":"<<physical[2]<<",\"ang\":"<<lens_angle<<"}\n"<<std::flush;}}}
