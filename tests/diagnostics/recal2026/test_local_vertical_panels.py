"""Analytic and retained-lattice checks for the local vertical prototype."""
import math
from .local_vertical_panel_replay import integrate_panels


def main():
    h=1/128
    for power in range(4):
        values=[(j*h)**power for j in range(129)]
        area,error,nodes,panels=integrate_panels(values,h,1.)
        assert abs(area-1/(power+1))<2e-15,(power,area)
        assert nodes<129
    values=[(j*h)**4 for j in range(129)]
    area,error,_,_=integrate_panels(values,h,1.)
    assert abs(area-.2)<=error
    dense=h*(.5*values[0]+sum(values[1:-1])+.5*values[-1])
    area,error,nodes,_=integrate_panels(values,h,0.)
    assert abs(area-dense)<2e-15 and error<1e-15,(area,dense,error)
    # Narrow structure at a stored node: zero budget returns the retained
    # lattice regardless of its smoothness. Large-budget sampling is not a
    # coverage certificate and is intentionally not claimed to find all peaks.
    values=[math.exp(-((j-63)/2)**2) for j in range(130)]
    dense=h*(.5*values[0]+sum(values[1:-1])+.5*values[-1])
    area,error,_,_=integrate_panels(values,h,0.)
    assert abs(area-dense)<2e-15
    print('constant through cubic; quartic defect; retained-lattice fallback; non-dyadic tail: passed')

if __name__=='__main__':main()
