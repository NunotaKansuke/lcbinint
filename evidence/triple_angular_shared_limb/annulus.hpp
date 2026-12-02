// Bound the main images to an annulus, and bound the curvature of the
// squared source distance along its rays. All coordinates are lens units.
struct Annulus {
    Trial& trial;
    double lo,hi,second,noise;
    int nodes=0;
    bool prepare(double displacement){
        auto& g=trial.g;auto mass=g.masses();auto lens=g.lenses();
        if(g.domain.count!=2)return false;
        double m=mass[0],src=std::abs(Complex(g.X,g.Y)-lens[0]);
        double d=g.rho+src;
        for(int j=1;j<3;j++){
            double R=0;for(int i=0;i<2;i++)if(std::abs(g.domain.center[i]-lens[j])<1e-12*(1+std::abs(lens[j])))R=g.domain.radius[i];
            if(R==0)return false;d+=mass[j]/R;
        }
        d=d*1.02+1e-12;
        for(int iteration=0;iteration<8;iteration++){
            double upper=.5*(d+std::hypot(d,2*sqrt(m))),lower=m/upper;
            hi=upper+displacement;lo=lower-displacement;
            double next=g.rho+src;
            for(int j=1;j<3;j++){
                double dist=std::abs(lens[j]-lens[0]);
                double gap=std::max(lower-dist,dist-upper);
                for(int k=0;k<2;k++)if(std::abs(g.domain.center[k]-lens[j])<1e-12*(1+dist))gap=std::max(gap,g.domain.radius[k]);
                next+=mass[j]/gap;
            }
            next=next*1.02+1e-12;
            if(next>=d)break;
            d=next;
        }
        if(lo<=displacement)return false;
        double near=lo-displacement;
        double J=m*2*displacement/std::pow(near,3),K=3*m*displacement/std::pow(near,4);
        double A=std::max(std::abs(lo-m/lo),std::abs(hi-m/hi)),W=A+src+displacement+m*displacement/(lo*near);
        for(int j=1;j<3;j++){double dist=std::max(std::abs(lens[j])-hi,lo-std::abs(lens[j]));
            if(dist<=0)return false;
            // Keep the whole annulus outside the pole-isolating disks.
            for(int i=0;i<2;i++)if(std::abs(g.domain.center[i]-lens[j])<1e-12*(1+std::abs(lens[j])) && dist<=g.domain.radius[i])return false;
            W+=mass[j]/dist;J+=mass[j]/(dist*dist);K+=mass[j]/(dist*dist*dist);
        }
        double minwr=1+m/(hi*hi)-J,wr=1+m/(lo*lo)+J,wt=A+hi*J;
        double rr=minwr*minwr-2*W*(m/std::pow(lo,3)+K);
        if(minwr<=0 || rr<=1e-8)return false;
        double tr=wt*wr+W*(1+m/(lo*lo)+J+2*hi*K);
        second=1.001*(wt*wt+W*(A+hi*J+2*hi*hi*K)+tr*tr/rr);
        noise=5e-15*(1+hi+std::hypot(g.X,g.Y))*(W+g.rho);
        return std::isfinite(second);
    }
    struct Sample {double t,r,f,ft;};
    Sample at(double t){
        if(++nodes>80000)throw 23;
        double a=lo,b=hi,r=.5*(a+b);Jet v{};
        for(int k=0;k<55;k++){
            v=evaluate_event(trial.g,r,t);
            if(!(v.hr>0))throw 23;
            if(v.h<0)a=r;else b=r;
            double next=r-v.h/v.hr;
            if(std::abs(next-r)<2e-15*(1+r))break;
            r=next>a && next<b?next:.5*(a+b);
        }
        return {t,r,v.f,v.ft};
    }
    void events(Sample a,Sample b,int depth,std::vector<double>& cuts){
        double half=(b.t-a.t)*.5;auto mid=at(a.t+half);
        if(std::abs(mid.f)>std::abs(mid.ft)*half+second*half*half/2+noise)return;
        if(std::abs(mid.ft)>second*half+noise){
            if((a.f<0)==(b.f<0))return;
            for(int k=0;k<52;k++){
                double t=(a.t+b.t)/2;if(t==a.t || t==b.t)break;
                auto sample=at(t);if((sample.f<0)==(a.f<0))a=sample;else b=sample;
            }
            cuts.push_back((a.t+b.t)/2);return;
        }
        if(depth>=48)throw 24;
        events(a,mid,depth+1,cuts);events(mid,b,depth+1,cuts);
    }
    double root(double t,double a,double b,double r,bool lower){
        for(int k=0;k<64;k++){
            auto j=evaluate_event(trial.g,r,t);
            if((j.f>0)==lower)a=r;else b=r;
            double next=r-j.f/j.h;
            if(std::abs(next-r)<2e-15*(1+r))return r;
            r=next>a && next<b?next:(a+b)/2;
        }
        return r;
    }
    std::array<double,2> endpoints(double t){
        auto min=at(t);if(min.f>=0)throw 25;
        double h=sqrt(-2*min.f/evaluate_event(trial.g,min.r,t).hr);
        double l=root(t,lo,min.r,std::max(lo,min.r-h),true);
        double r=root(t,min.r,hi,std::min(hi,min.r+h),false);
        if(!(l<r))throw 25;
        return {l,r};
    }
    double uniform_panel(double a,double span,double lo_u,double hi_u){
        double mid=.5*(hi_u+lo_u),half=.5*(hi_u-lo_u),sum=0;
        for(int j=0;j<8;j++)for(int sign:{-1,1}){
            double u=mid+sign*half*Rule::abscissa()[j];
            auto [l,r]=endpoints(a+span*(1+sin(u))/2);
            sum+=Rule::weights()[j]*cos(u)*(r-l)*(r+l);
        }
        return .25*span*half*sum;
    }
    double refine_uniform(double a,double span,double lo_u,double hi_u,double coarse,int depth){
        double mid=(lo_u+hi_u)*.5;
        double left=uniform_panel(a,span,lo_u,mid),right=uniform_panel(a,span,mid,hi_u);
        double fine=left+right;
        if(std::abs(fine-coarse)<2e-9*std::abs(fine))return fine;
        if(depth>=6)throw 25;
        return refine_uniform(a,span,lo_u,mid,left,depth+1)+refine_uniform(a,span,mid,hi_u,right,depth+1);
    }
    int integrate(int phase,double* out){
        std::vector<double> cuts{0};events(at(0),at(2*M_PI),0,cuts);cuts.push_back(2*M_PI);
        int cells=phase%2?24:16;
        for(size_t i=1;i<cuts.size();i++){
            double a=cuts[i-1],b=cuts[i],w=b-a;if(at((a+b)/2).f>=0)continue;
            if(!trial.grad && !trial.c){
                double lo_u=-.5*M_PI,hi_u=.5*M_PI;
                out[0]+=refine_uniform(a,w,lo_u,hi_u,uniform_panel(a,w,lo_u,hi_u),0);
                continue;
            }
            for(int k=0;k<cells;k++)for(int slot=0;slot<16;slot++){
                int j=slot<8?7-slot:slot-8;double sign=slot<8?-1:1;
                double u=M_PI*((k+.5+.5*sign*Rule::abscissa()[j])/cells-.5);
                double t=a+w*(1+sin(u))/2;auto [l,r]=endpoints(t);
                auto v=trial.interval_slice(t,{l,r});
                double weight=w*M_PI*cos(u)*Rule::weights()[j]/(4*cells);
                for(int m=0;m<9;m++)out[m]+=weight*v[m];
            }
        }
        for(int j=0;j<9;j++)out[j]/=M_PI*trial.g.rho*trial.g.rho*(1-trial.c/3.);
        if(trial.grad)out[3]-=2*out[0]/trial.g.rho;
        return nodes;
    }
};
