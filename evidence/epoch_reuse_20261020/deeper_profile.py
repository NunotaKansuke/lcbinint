from pathlib import Path
import json,shlex,subprocess
R=Path.cwd();E=R/'evidence/epoch_reuse_20261020/current-profile';T=E/'instrumented/lcbinint/magnification'
labels=json.loads((E/'labels.json').read_text());labels+=['frontier_geometry','known_edge_pair','detect_geometry','fallback_epoch','screen_bands'];(E/'labels.json').write_text(json.dumps(labels,indent=2))
def entry(rel,needle,id):
 p=T/rel;s=p.read_text();a=s.index(needle);b=s.index('{',a);s=s[:b+1]+f' meter::Scope deep_scope_{id}({id});'+s[b+1:];p.write_text(s if '#include "meter.hpp"' in s else '#include "meter.hpp"\n'+s)
entry('algebraic_boundary/tangent/seeded_radial_frontier.hpp','inline SeededFrontierResult epoch_seeded_radial_frontier(',26)
entry('algebraic_boundary/tangent/geometry.hpp','inline std::vector<Pair> known_upper_edge_pairs(',27)
entry('algebraic_boundary/tangent/geometry.hpp','inline std::vector<Pair> detect(',28)
entry('algebraic_boundary/tangent/adaptive_epoch.hpp','inline AdaptiveResult epoch_adaptive(',29)
entry('algebraic_boundary/tangent/fused_geometry_screen.hpp','inline std::vector<bool> screen_bands(',30)
commands=json.loads((E/'commands.json').read_text());commands=[commands[1],commands[-1]]
commands[-1][commands[-1].index('-o')+1]=str(E/'package/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so')
for i,c in enumerate(commands):
 print('DEEP BUILD',i,flush=True)
 with (E/f'deep-build-{i}.log').open('w') as f:subprocess.run(c,cwd=R if i==0 else R/'build-point-selector',stdout=f,stderr=subprocess.STDOUT,check=True)
s=(E/'run.py').read_text().replace("for orbit in ['static','kepler']:","for orbit in ['kepler']:")
(E/'deep-run.py').write_text(s)
