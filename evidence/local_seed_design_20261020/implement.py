from pathlib import Path
r=Path.cwd();p=r/'src/lcbinint/magnification/binary_caustic_enclosure.hpp'
s=p.read_text().replace('bool reuse_centers = true, bool polish_centers = true)', 'bool reuse_centers = true, bool polish_centers = true,\n    std::vector<double>* image_radii = nullptr)')
s=s.replace('root_centers,true,false);','root_centers,true,false,image_radii);').replace('root_centers,false,false);','root_centers,false,false,image_radii);')
s=s.replace('std::array<CausticEnclosureDisk, 4> disks;', 'std::array<CausticEnclosureDisk, 4> disks;\n    std::vector<double> certified_radii;')
s=s.replace('const auto mapped = root - m1/', 'certified_radii.push_back(radius);\n        const auto mapped = root - m1/')
s=s.replace('if (!enclosed) return {};','if (!enclosed) return {};\n    if(image_radii != nullptr)*image_radii=std::move(certified_radii);')
p.write_text(s)
