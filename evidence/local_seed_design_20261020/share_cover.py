from pathlib import Path
p=Path('src/lcbinint/magnification/binary_caustic_tree.hpp');s=p.read_text().replace('std::vector<Complex> root_centers;','std::vector<Complex> root_centers;\n        std::vector<double> image_radii;')
s=s.replace('width_,&nodes_[index].root_centers);','width_,&nodes_[index].root_centers,true,true,&nodes_[index].image_radii);')
s=s.replace('    void clear() {', '''    bool enclosure_at(double separation,double q,double phase,double half,
        std::vector<CausticEnclosureDisk>& disks,std::vector<Complex>& roots,
        std::vector<double>& radii) const {
        if(separation_!=separation || q_!=q || width_!=0 || nodes_.empty())return false;
        constexpr double pi=3.14159265358979323846;
        int index=std::min(15,std::max(0,int(phase*16/pi)));
        const double tolerance=32*std::numeric_limits<double>::epsilon();
        while(index>=0) {
            const auto& node=nodes_[index];
            if(std::abs(node.center-phase)<tolerance &&
               std::abs(node.half_width-half)<tolerance) {
                if(node.generation!=generation_ || node.disks.empty() ||
                   node.image_radii.size()!=4)return false;
                disks=node.disks;roots=node.root_centers;radii=node.image_radii;
                return true;
            }
            if(node.half_width<=half || node.left<0)return false;
            index=phase<node.center?node.left:node.right;
        }
        return false;
    }

    void clear() {''')
p.write_text(s)
p=Path('src/lcbinint/magnification/binary_local_seeds.hpp');s=p.read_text().replace('binary_caustic_enclosure.hpp','binary_caustic_tree.hpp').replace('int maximum_nodes = 1024','int maximum_nodes = 192')
s=s.replace('const auto disks=cover_binary_caustic_phase(separation,mass_ratio,\n            node.phase,node.half,0,&roots,true,true,&radii);','''std::vector<CausticEnclosureDisk> disks;
        if(!binary_caustic_trees().exact.enclosure_at(
            separation,mass_ratio,node.phase,node.half,disks,roots,radii))
            disks=cover_binary_caustic_phase(separation,mass_ratio,
                node.phase,node.half,0,&roots,true,true,&radii);''')
p.write_text(s)
