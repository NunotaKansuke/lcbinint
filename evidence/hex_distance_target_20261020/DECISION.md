# Rejected: targeted hex distance refinement

The matched five-pair whole API comparison did not improve cycles consistently. LOM uniform value/gradient speed ratios old/new were0.9914/0.9968; LD0.9897/0.9973. Changing-q uniform0.9925, LD1.0033. Retain all samples in comparison2.json. Do not present wall-clock frequency drift as an improvement.

The candidate changed 15 uniform and11 LD epochs from integration to hex. Saved value differences were <=1.61e-7 scaled for uniform. These are exploratory same-engine results, not independent accuracy/gradient acceptance. No full numerical acceptance or full regression is claimed for this rejected candidate. Extra proof cost exceeded the saved integrations. Restore exactly the two trial files, preserving all prior dirty work and the previously validated guard optimization.

The same-geometry control in ../enclosure_arithmetic_20261020/route-control.json found104/410 LOM finite epochs accepted by static hex; this candidate recovered only15 and was not a general solution to that gap. Next research target: a tighter/cheaper continuous clearance proof, including initially refused intervals, with physical gradients independently checked. No tolerance relaxation or uncertified default adoption.
