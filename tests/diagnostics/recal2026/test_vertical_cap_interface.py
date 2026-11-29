"""Mixed-spacing trapezoid interface signs and conservation checks."""
from .local_vertical_panel_replay import integrate_panels

def trap(f,a,b,h):
    n=round((b-a)/h)
    return h*(.5*f(a)+sum(f(a+j*h) for j in range(1,n))+.5*f(b))

def main():
    hc=1/16;hf=hc/2;a=-.5;b=.5
    for p in range(6):
        f=lambda x:x**p
        d1=lambda x:p*x**(p-1) if p else 0.
        d3=lambda x:p*(p-1)*(p-2)*x**(p-3) if p>=3 else 0.
        mixed=trap(f,-1,a,hf)+trap(f,a,b,hc)+trap(f,b,1,hf)
        fine=trap(f,-1,1,hf)
        correction=(hc**2-hf**2)*(d1(a)-d1(b))/12-(hc**4-hf**4)*(d3(a)-d3(b))/720
        assert abs(mixed-fine+correction)<2e-15,(p,mixed-fine,correction)
    print('Interface correction, constant through quintic: PASS')

if __name__=='__main__':main()
