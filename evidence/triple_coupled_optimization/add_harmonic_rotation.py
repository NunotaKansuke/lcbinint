from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/root_pair.hpp');s=p.read_text();a=s.index('template<class T> std::array<T,7> spectrum_coefficients(');b=s.index('// Point-owned radial coefficient tape.',a);block=s[a:b];block=block.replace('spectrum_coefficients(','spectrum_harmonics(',1);q=block.index('    return {h0+T(2)');block=block[:q]+'''    return {h0,h1.re,h1.im,h2.re,h2.im,h3.re,h3.im};
}
// Rotate the three Fourier harmonics before conversion to the sextic. This
// replaces a 7x7 polynomial chart transform for every parameter RHS.
template<class T> std::array<T,7> harmonic_polynomial(std::array<T,7> h,double co=1,double si=0){
    if(co!=1||si!=0){const double c2=co*co-si*si,s2=2*co*si,c3=c2*co-s2*si,s3=s2*co+c2*si;const std::array<double,3> c{co,c2,c3},s{si,s2,s3};
        for(int j=0;j<3;++j){const T re=h[2*j+1],im=h[2*j+2];h[2*j+1]=re*T(c[j])-im*T(s[j]);h[2*j+2]=re*T(s[j])+im*T(c[j]);}}
    const T& h0=h[0];const T& r1=h[1];const T& i1=h[2];const T& r2=h[3];const T& i2=h[4];const T& r3=h[5];const T& i3=h[6];
    return {h0+T(2)*(r1+r2+r3),-T(4)*i1-T(8)*i2-T(12)*i3,
        T(3)*h0+T(2)*(r1-T(5)*r2-T(15)*r3),-T(8)*i1+T(40)*i3,
        T(3)*h0+T(2)*(-r1-T(5)*r2+T(15)*r3),-T(4)*i1+T(8)*i2-T(12)*i3,
        h0+T(2)*(-r1+r2-r3)};
}
template<class T> std::array<T,7> spectrum_coefficients(T R,
        const std::array<coefficient_detail::C<T>,3>& lenses,const std::array<T,3>& masses,
        coefficient_detail::C<T> source,T rho){return harmonic_polynomial(spectrum_harmonics(R,lenses,masses,source,rho));}
''';s=s[:a]+block+s[b:]
s=s.replace('    std::array<P,7> coefficients;','    std::array<P,7> coefficients,harmonics;',1);needle='''        coefficients=spectrum_coefficients(R,lenses,std::array<P,3>{P(J(1)-m1-m2),P(m1),P(m2)},C{P(X),P(Y)},P(rho));''';assert needle in s;s=s.replace(needle,'''        harmonics=spectrum_harmonics(R,lenses,std::array<P,3>{P(J(1)-m1-m2),P(m1),P(m2)},C{P(X),P(Y)},P(rho));coefficients=harmonic_polynomial(harmonics);''',1)
a=s.index('    std::array<J,7> at(double R,');b=s.index('\n};',a);method=s[a:b];extra=method.replace('at(double R,','at_harmonics(double R,',1).replace('const auto& p=coefficients[k];','const auto& p=harmonics[k];');s=s[:b]+'\n'+extra+s[b:]
s=s.replace('std::array<J,7> coefficients{};','std::array<J,7> coefficients{},harmonics{};',1);needle='''        coefficients=radial?radial->at(radius,motion):spectrum_coefficients(R,lenses,std::array<J,3>{J(1)-m1-m2,m1,m2},C{X,Y},rho);''';assert needle in s;s=s.replace(needle,'''        harmonics=radial?radial->at_harmonics(radius,motion):spectrum_harmonics(R,lenses,std::array<J,3>{J(1)-m1-m2,m1,m2},C{X,Y},rho);coefficients=harmonic_polynomial(harmonics);''',1)
a=s.index('        auto pc=data->coefficients;');b=s.index('        const auto make_pole',a);s=s[:a]+'''        polynomial=harmonic_polynomial(data->harmonics,co,si);
''' +s[b:];p.write_text(s)
