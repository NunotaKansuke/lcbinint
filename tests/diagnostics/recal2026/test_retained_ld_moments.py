"""Check the retained even/odd interpolation and leading defect constants."""
import math

def model(values):
 total=error=0.
 for j in range(1,9):
  total+=values[j]+(-values[j-1]+9*values[j]+9*values[j+1]-values[j+2])/16
  error+=abs(values[j-1]-4*values[j]+6*values[j+1]-4*values[j+2]+values[j+3])*3/128
 return total,error

for degree in range(5):
 values=[float((-2+2*j)**degree) for j in range(12)]
 total,error=model(values);exact=sum(float(k**degree) for k in range(16))
 if degree<=3:
  assert total==exact and error==0,(degree,total,exact,error)
 else:
  assert abs(total-exact)==error,(total,exact,error)
print('retained cubic sum exact through degree 3; quartic leading defect exact: PASS')
