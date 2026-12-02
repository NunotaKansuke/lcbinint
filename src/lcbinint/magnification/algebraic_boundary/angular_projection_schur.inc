// Included within both scalar and vector arithmetic namespaces: each instance
// must inherit its caller's floating-point and instruction-set target.
template<class B, class D>
inline void projection_schur_matrix(const D& u,const D& v,const D& n,const D& re,const D& im,
                                    const B& a,const B& m,const B& X,const B& Y,const B& rho,
                                    B (&b)[5][5]) {
    const B xa=X*a-B(1),ya=Y*a;
    const B nr[]{m*a,xa*B(u)+ya*B(v),-(X*B(re)-Y*B(im)+a*B(n)),B(n*u)};
    const B ni[]{B(0),ya*B(u)-xa*B(v),-(Y*B(re)+X*B(im)),B(-n*v)};
    const B dr[]{B(0),-rho*a*B(u),rho*B(re)};
    const B di[]{B(0),rho*a*B(v),rho*B(im)};
    B c[7];
    c[0]=nr[0]*nr[0];
    c[1]=scale_power(nr[0],2.)*nr[1];
    c[2]=nr[1]*nr[1]+ni[1]*ni[1]+scale_power(nr[0],2.)*nr[2]-(dr[1]*dr[1]+di[1]*di[1]);
    c[3]=scale_power(nr[0]*nr[3]+nr[1]*nr[2]+ni[1]*ni[2]-dr[1]*dr[2]-di[1]*di[2],2.);
    c[4]=nr[2]*nr[2]+ni[2]*ni[2]+scale_power(nr[1]*nr[3]+ni[1]*ni[3],2.)-(dr[2]*dr[2]+di[2]*di[2]);
    c[5]=scale_power(nr[2]*nr[3]+ni[2]*ni[3],2.);
    c[6]=B(n*n*n);
    // Schur complement of the last pivot of Bezout(P,P'). Removing
    // c6 from the last row and column leaves the constant pivot 6.
    // The reduced entries 6 B_ij - (i+1)(j+1)c_(i+1)c_(j+1) share
    // products along each anti-diagonal and are invariant under reversal.
    for(int side=0;side<2;++side) {
        const auto ci=[&](int i)->const B&{return c[side?6-i:i];};
        const auto set=[&](int i,int j,B v){if(side)b[4-j][4-i]=v;else b[i][j]=v;};
        set(0,0,B(5)*(ci(1)*ci(1))-B(12)*(ci(0)*ci(2)));
        set(0,1,scale_power(ci(1)*ci(2),4.)-B(18)*(ci(0)*ci(3)));
        const B ac4=-B(24)*(ci(0)*ci(4)),bc3=ci(1)*ci(3);
        set(0,2,ac4+B(3)*bc3);
        set(1,1,ac4-B(12)*bc3+scale_power(ci(2)*ci(2),8.));
        const B ac5=-B(30)*(ci(0)*ci(5)),bc4=ci(1)*ci(4);
        set(0,3,ac5+scale_power(bc4,2.));
        set(1,2,ac5-B(18)*bc4+B(6)*(ci(2)*ci(3)));
    }
    const B ac6=-B(36)*(c[0]*c[6]),bc5=c[1]*c[5],cc4=c[2]*c[4];
    b[0][4]=ac6+bc5;
    const B inner=ac6-B(24)*bc5;
    b[1][3]=inner+scale_power(cc4,4.);
    b[2][2]=inner-B(12)*cc4+B(9)*(c[3]*c[3]);
}
