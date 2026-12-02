// Descartes' rule on the radial interval, using a Bernstein subdivision.
// An ambiguous sign or a close pair goes to the original eigensolve.
struct RadialIsolator {
    using Coeff=std::array<double,9>;
    std::array<double,8> root{};
    int size=0;
    static int changes(const Coeff& b,const Coeff& err){
        int n=0,prev=0;
        for(int i=0;i<=8;i++){double x=b[i];
            if(!std::isfinite(x) || !(std::abs(x)>err[i]))return -1;
            int sign=x>0?1:-1;if(prev && prev!=sign)n++;
            prev=sign;
        }
        return n;
    }
    bool visit(const double* p,const Coeff& b,const Coeff& err,double lo,double hi,int depth){
        int v=changes(b,err);
        if(v==0)return true;
        if(v<0 || depth==42)return false;
        if(v==1){
            double a=lo,h=hi,x=.5*(a+h);
            for(int j=0;j<48;j++){
                double f=p[8],df=0;
                for(int k=7;k>=0;k--){df=df*x+f;f=f*x+p[k];}
                if(!std::isfinite(f) || !std::isfinite(df))return false;
                if((f>0)==(b.front()>0))a=x;else h=x;
                double step=f/df;
                if(std::abs(step)<2e-13*(1+std::abs(x)) || h-a<4e-13*(1+std::abs(x)))break;
                double next=x-step;x=(a<next && next<h)?next:.5*(a+h);
                if(j==47)return false;
            }
            if(size==8)return false;
            root[size++]=x;return true;
        }
        Coeff t=b,l,r,e=err,el,er;l[0]=b[0];r[8]=b[8];el[0]=e[0];er[8]=e[8];
        for(int i=1;i<=8;i++){
            for(int j=0;j<=8-i;j++){t[j]=.5*(t[j]+t[j+1]);e[j]=.5*(e[j]+e[j+1])+4e-16*std::abs(t[j]);}
            l[i]=t[0];r[8-i]=t[8-i];el[i]=e[0];er[8-i]=e[8-i];
        }
        double m=.5*(lo+hi);
        return visit(p,l,el,lo,m,depth+1) && visit(p,r,er,m,hi,depth+1);
    }
    bool solve(const double* p,double hi){
        const double bin[]={1,8,28,56,70,56,28,8,1};
        // p(hi*t) in the degree-eight Bernstein basis on [0,1].
        Coeff b{},err{};double pow=1;
        for(int j=0;j<=8;j++){
            double c=p[j]*pow/bin[j],choose=1;
            for(int k=j;k<=8;k++){b[k]+=c*choose;err[k]+=2e-14*std::abs(c*choose);choose*=double(k+1)/(k+1-j);}
            pow*=hi;
        }
        return visit(p,b,err,0.,hi,0);
    }
};
