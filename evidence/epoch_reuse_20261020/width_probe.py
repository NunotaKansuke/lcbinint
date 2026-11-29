from pathlib import Path
import subprocess,json
R=Path.cwd();E=R/'evidence/epoch_reuse_20261020';T=E/'width-probe';H=T/'lcbinint/magnification/binary_caustic_tree.hpp';H.parent.mkdir(parents=True,exist_ok=True);H.write_text((R/'src/lcbinint/magnification/binary_caustic_tree.hpp').read_text().replace('0.125*source_radius','PROBE_WIDTH_FACTOR*source_radius'))
for factor in [.03125,.0625,.125,.25,.5,1.]:
 name='width-'+str(factor);cmd=['c++','-O3','-DNDEBUG','-std=gnu++17','-fext-numeric-literals',f'-DPROBE_WIDTH_FACTOR={factor}','-I'+str(T),'-Iinclude','-Isrc','-Ithird_party/skowron_gould','-isystem','/home/nunota/.miniconda3/envs/myenv/include',str(E/'clearance_probe.cpp'),'-Wl,--start-group','build-point-selector/liblcbinint_lightcurve.a','build-point-selector/liblcbinint_magnification.a','build-point-selector/liblcbinint_fused_gradient.a','-Wl,--end-group','/home/nunota/.miniconda3/envs/myenv/lib/libgsl.so','/home/nunota/.miniconda3/envs/myenv/lib/libgslcblas.so','-lm','-lquadmath','-Wl,-rpath,/home/nunota/.miniconda3/envs/myenv/lib','-o',str(T/name)]
 with (T/(name+'-build.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
 with (T/(name+'.jsonl')).open('w') as f:subprocess.run([str(T/name),str(E/'geometry.bin'),'0.0012494568390355699'],stdout=f,check=True)
 print('WIDTH',factor,flush=True)
