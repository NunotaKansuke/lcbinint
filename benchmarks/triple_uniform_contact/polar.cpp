// Standalone benchmark adapter. Compile this translation unit with -I<repo>/src.
#include "lcbinint/magnification/algebraic_boundary/triple/polar_contact.cpp"

extern "C" double polar(double x, double y, double rho, double m1, double m2,
                        double a, double bx, double by, double tol, int* work, double* error) {
    const auto result=lcbinint::algebraic_boundary::triple::polar_contact_value(
        {x,y,rho,m1,m2,a,bx,by},tol,tol);
    *work=result ? result->evaluations : 0;
    *error=result ? result->estimated_error : INFINITY;
    return result ? result->magnification : NAN;
}
