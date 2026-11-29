# Merging two interior hyperbolic cells

This is a candidate, not an adopted speed claim. No physical-end cell is merged.
The incumbent physical support and root-count proofs are unchanged.

For a merged interval u=c+d*x with d<=1, use a degree-19-exact positive Gauss10
rule. On the Bernstein ellipse rho=4, max |x|=17/8=2.125. Its image under
 t=m+h*sinh(u) is contained in the complex t disk with center
 m+h*sinh(c), radius h*exp(abs(c))*expm1(17*d/8).

The existing outward-padded polynomial screen requires variation <=0.4 of the
center magnitude for Q, 1+t², and both lens pole quadratics. Hence the cofactor
 sqrt(Q / ((1+t²)^3 * B1 * B2)) is analytic on that disk. Its maximum/minimum
relative factor is at most (1.4/0.6)^3. The cosh²(u) term increases the ratio
between the complex-ellipse maximum and real-interval minimum by at most
exp(2*(17/8+1)*d).

Chebyshev coefficients of an analytic function bounded by M on the ellipse
satisfy |a_k|<=2*M*rho^(-k). Truncating after degree19 gives a uniform tail
<=2*M*rho^(-20)/(1-rho^(-1)). Positive Gauss weights sum to2; both the exact
integral and quadrature error relative to the degree19 interpolant contribute
at most twice that sup norm. Dividing by the real integral's lower bound gives
relative error <= 4*(7/3)^3*exp(25*d/4)*4^(-20)/(1-1/4).
At d=1 this is 3.193e-8, below the incumbent 1e-6 angular value allowance.

Only scalar value error enters this argument. Gradient agreement remains
subject to the unchanged independent finite-difference gates. Quadrature
moments, full test matrices and paired timing must pass before adoption.
