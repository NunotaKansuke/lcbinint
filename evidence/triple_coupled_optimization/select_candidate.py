from pathlib import Path
import re
base=Path('src/lcbinint/magnification/algebraic_boundary/triple')
values={
'INLINE_TOPOLOGY':1,'LOCAL_RADIAL_CELLS':1,'CACHED_GEOMETRY_WITNESS':1,
'GEOMETRY_WITNESS_FACTOR':4,'SPECTRAL_GEOMETRY_WITNESS':1,'SPECTRAL_WITNESS_FACTOR':4,
'HYBRID_GEOMETRY':1,'GEOMETRY_RESOLUTION_FLOOR':.001,'CRITICAL_ORDER':6,
'SHIFTED_HYPERBOLIC_NODES':1,
'CENTRAL_RADIAL_PROBE':None,'CONDITIONED_RADIAL_CELLS':None,
'CACHED_SLOPE_WITNESS':None,'GEOMETRY_PREFLIGHT':None,'ANGULAR_CELL_WIDTH':None,
'CRITICAL_ENDPOINT_MIN':None}
values={'LCBININT_TRIPLE_'+k:v for k,v in values.items()}
def condition(line):
 m=re.match(r'\s*#\s*(ifdef|ifndef|if|elif)\s+(.+)',line)
 if not m:return None
 op,e=m.groups()
 if op in ('ifdef','ifndef'):
  if e.strip() not in values:return None
  r=values[e.strip()] is not None;return not r if op=='ifndef' else r
 e=re.sub(r'defined\s*\(\s*(\w+)\s*\)',lambda m:str(int(values[m[1]] is not None)) if m[1] in values else m[0],e)
 if re.search(r'[A-Za-z_]',e):return None
 return bool(eval(e.replace('&&',' and ').replace('||',' or ').replace('!',' not ')))
def process(lines):
 result=[];i=0
 while i<len(lines):
  line=lines[i]
  if re.match(r'\s*#\s*(if|ifdef|ifndef)\b',line):
   depth=1;j=i+1;branches=[];start=j;directive=line
   while depth:
    q=lines[j]
    if re.match(r'\s*#\s*(if|ifdef|ifndef)\b',q):depth+=1
    elif re.match(r'\s*#\s*endif\b',q):depth-=1
    if depth==1 and re.match(r'\s*#\s*(else|elif)\b',q):branches.append((directive,lines[start:j]));directive=q;start=j+1
    elif depth==0:branches.append((directive,lines[start:j]))
    j+=1
   tests=[True if re.match(r'\s*#\s*else\b',a) else condition(a) for a,b in branches]
   if all(t is not None for t in tests):
    for t,(a,b) in zip(tests,branches):
     if t:result.extend(process(b));break
   else:
    for a,b in branches:result.append(a);result.extend(process(b))
    result.append(lines[j-1])
   i=j
  else:result.append(line);i+=1
 return result
for name in ['angular_topology.hpp','patterson_stream.hpp','root_pair_angular.hpp']:
 p=base/name;s=''.join(process(p.read_text().splitlines(True)))
 for k,v in values.items():
  if v is not None:s=re.sub(r'\b'+k+r'\b',str(v),s)
 p.write_text(s)
p=base/'gradient_quadrature.hpp';s=p.read_text().replace('        case 5:{static const GaussRule r(5);return r;}\n','');p.write_text(s)
p=base/'radial_panel.hpp';s=p.read_text().replace('#include <boost/container/flat_map.hpp>\n#pragma once','#pragma once\n#include <boost/container/flat_map.hpp>');p.write_text(s)
