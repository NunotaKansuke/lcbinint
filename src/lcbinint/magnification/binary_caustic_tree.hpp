#pragma once
#include "lcbinint/magnification/binary_caustic_enclosure.hpp"

namespace lcbinint::magnification::detail {

// Each node covers a continuous phase interval and a separation interval.
// Refine only intervals whose source-plane disks cannot clear the query disk.
// Budget exhaustion refuses the shortcut and retains the full solver.
class BinaryCausticTree {
    struct Node {
        double center=0.0, half_width=0.0;
        int depth=0, left=-1, right=-1;
        unsigned long long generation=0;
        SourcePosition witness{};
        double lower=0.;
        std::vector<CausticEnclosureDisk> disks;
        std::vector<Complex> root_centers;
        std::vector<double> image_radii;
    };
    double separation_=0.0,q_=0.0,width_=0.0;
    std::vector<Node> nodes_;
    unsigned long long generation_=0;
    int last_blocked_phase_=0;
    bool phase_tangent_=false;
    SourcePosition witness_source_{};
    double witness_clearance_=0.0;
    SourcePosition limb_witness_source_{};
    double limb_witness_radius_=0., limb_witness_clearance_=0.;

    double visit(int index,SourcePosition source,double required,int& budget,double limb_radius) {
        if(nodes_[index].generation!=generation_) {
            if(budget--<=0)return 0.0;
            const auto center=nodes_[index].center,half=nodes_[index].half_width;
            nodes_[index].disks=cover_binary_caustic_phase(
                separation_,q_,center,half,width_,&nodes_[index].root_centers,true,true,&nodes_[index].image_radii,phase_tangent_);
            nodes_[index].generation=generation_;
            nodes_[index].lower=0.;
        }
        if(limb_radius==0. && nodes_[index].lower>required) {
            const auto& n=nodes_[index];
            const double moved=std::abs(source.x-n.witness.x)+std::abs(source.y-n.witness.y);
            const double margin=512.*std::numeric_limits<double>::epsilon()*
                (1.+n.lower+std::abs(source.x)+std::abs(source.y)+moved);
            const double lower=n.lower-moved-margin;
            if(lower>required)return lower;
        }
        if(!nodes_[index].disks.empty()) {
            // The phase cover stores four disks followed by their conjugates.
            // Reflect the source once and use the nearer member of each pair
            // for both the distance bound and the blocking-anchor test.
            const double y=std::abs(source.y);
            double clearance=std::numeric_limits<double>::infinity();
            // At critical phase phi, dw = dz + conj(exp(i*phi)*dz)
            // lies along exp(-i*phi/2). The preimage of the source limb
            // can be singular only when its centre is w +/- rho times the
            // perpendicular unit vector. Cover both offset curves and their
            // conjugates, allowing for rotation over the entire phase interval.
            const double angle=.5*nodes_[index].center;
            const double offset_x=limb_radius==0. ? 0. : limb_radius*std::sin(angle);
            const double offset_y=limb_radius==0. ? 0. : limb_radius*std::cos(angle);
            const double rotation_error=.5*limb_radius*nodes_[index].half_width;
            for(std::size_t i=0;i<nodes_[index].disks.size()/2;++i) {
                const auto& disk=nodes_[index].disks[i];
                double distance;
                if(limb_radius==0.) {
                    distance=binary_caustic_norm({source.x-disk.first.x,y-std::abs(disk.first.y)});
                } else {
                    const double dx=source.x-disk.first.x;
                    // Both offsets use the same padded distance bound as
                    // the centre query, including the scaled extreme case.
                    distance=std::min(
                        binary_caustic_norm({dx-offset_x,y-std::abs(disk.first.y+offset_y)}),
                        binary_caustic_norm({dx+offset_x,y-std::abs(disk.first.y-offset_y)}));
                }
                if(distance<required)return 0.0;
                const double norm_error=4*std::numeric_limits<double>::epsilon()*distance;
                clearance=std::min(clearance,(distance-disk.second)-norm_error-rotation_error);
            }
            const double pad=256*std::numeric_limits<double>::epsilon()*
                (1.+std::abs(source.x)+y+limb_radius+std::abs(clearance));
            const double lower=clearance-pad;
            if(std::isfinite(lower) && lower>required)return lower;
        }
        // A small source can resolve offsets far below the scale needed
        // by the disk test. Only the limb proof gets the deeper tree.
        if(nodes_[index].depth>=(limb_radius>0. ? 30 : 12))return 0.0;
        if(nodes_[index].left<0) {
            if(nodes_.size()+2>8192)return 0.0;
            const auto center=nodes_[index].center,half=nodes_[index].half_width/2.0;
            const int depth=nodes_[index].depth+1,left=static_cast<int>(nodes_.size());
            const auto centers=nodes_[index].root_centers;
            Node first{center-half,half,depth},second{center+half,half,depth};
            first.root_centers=centers;second.root_centers=centers;
            nodes_.push_back(std::move(first));nodes_.push_back(std::move(second));
            nodes_[index].left=left;nodes_[index].right=left+1;
        }
        const int left=nodes_[index].left,right=nodes_[index].right;
        const double first=visit(left,source,required,budget,limb_radius);
        if(!(first>required))return 0.0;
        const double lower=std::min(first,visit(right,source,required,budget,limb_radius));
        if(limb_radius==0. && lower>required) {
            nodes_[index].witness=source;
            nodes_[index].lower=lower;
        }
        return lower;
    }
public:
    explicit BinaryCausticTree(bool phase_tangent=false): phase_tangent_(phase_tangent) {}

    // A successful clearance query covers the whole stored interval.
    // Check a second endpoint before continuing images along a moving binary.
    bool covers_separation(double separation) const {
        const double pad=512.*std::numeric_limits<double>::epsilon()*
            (1.+separation+separation_);
        return !nodes_.empty() && std::abs(separation-separation_)+pad<=width_;
    }

    bool enclosure_at(double separation,double q,double phase,double half,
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

    void clear() {
        nodes_.clear();
        witness_clearance_=limb_witness_clearance_=0.;
        last_blocked_phase_=0;
    }

    double clearance(double separation,double q,SourcePosition source,
                     double required,double width,double limb_radius=0.) {
        if(!(separation>0.0 && q>0.0 && required>=0.0 && width>=0.0 && width<separation && limb_radius>=0.) ||
           !std::isfinite(separation+q+required+width+source.x+source.y+limb_radius))return 0.0;
        constexpr double padding=512.0*std::numeric_limits<double>::epsilon();
        const double drift=std::abs(separation-separation_)+
            padding*(1.0+separation+separation_);
        if(q_!=q || nodes_.empty() || !(separation==separation_ || drift<=width_)) {
            if(q_!=q || nodes_.empty()) {
                nodes_.clear();
                constexpr double pi=3.14159265358979323846;
                for(int k=0;k<16;++k)nodes_.push_back({2.0*pi*(k+0.5)/32.0,pi/32.0,0});
            }
            separation_=separation;q_=q;width_=width;witness_clearance_=limb_witness_clearance_=0.0;
            if(++generation_==0) {
                generation_=1;
                for(auto& node:nodes_)node.generation=0;
            }
        }
        // The two offset curves move by at most |delta rho|. Reuse a
        // proven separation only after subtracting both centre and radius drift.
        const bool limb=limb_radius>0.;
        const auto witness=limb ? limb_witness_source_ : witness_source_;
        const double previous=limb ? limb_witness_clearance_ : witness_clearance_;
        const double moved=std::hypot(source.x-witness.x,source.y-witness.y)+
            (limb ? std::abs(limb_radius-limb_witness_radius_) : 0.);
        const double available=previous-moved-
            padding*(1.+previous+moved+std::abs(source.x)+std::abs(source.y)+limb_radius);
        if(available>required)return available;
        int budget=limb ? 1024 : 128;
        // Revisit the previously blocking phase first on nearby epochs.
        // Its enclosure and the query disk are checked afresh on every call.
        const int first=last_blocked_phase_;
        double lower=visit(first,source,required,budget,limb_radius);
        if(!(lower>required))return 0.0;
        for(int k=0;k<16;++k) {
            if(k==first)continue;
            lower=std::min(lower,visit(k,source,required,budget,limb_radius));
            if(!(lower>required)){last_blocked_phase_=k;return 0.0;}
        }
        if(limb) {
            limb_witness_source_=source;
            limb_witness_radius_=limb_radius;
            limb_witness_clearance_=lower;
        } else {
            witness_source_=source;
            witness_clearance_=lower;
        }
        return lower;
    }
};

struct BinaryCausticTrees {
    BinaryCausticTree moving,exact;
    explicit BinaryCausticTrees(bool phase_tangent=false): moving(phase_tangent),exact(phase_tangent) {}
};
inline BinaryCausticTrees& binary_caustic_trees() {
    static thread_local BinaryCausticTrees cache;
    return cache;
}
inline BinaryCausticTrees& angular_binary_caustic_trees() {
    static thread_local BinaryCausticTrees cache(true);
    return cache;
}
// A separate tree preserves the narrow disk and exact limb enclosures when
// a wider separation interval cannot certify the gradient contact margin.
inline BinaryCausticTree& angular_orbital_caustic_tree() {
    static thread_local BinaryCausticTree tree(true);
    return tree;
}
// Keep the wider astrometric continuation intervals separate from the
// narrow enclosures used by the photometric gradient contact check.
inline BinaryCausticTree& astrometric_orbital_caustic_tree() {
    static thread_local BinaryCausticTree tree(true);
    return tree;
}
inline void clear_binary_caustic_tree_cache() {
    astrometric_orbital_caustic_tree().clear();
    angular_orbital_caustic_tree().clear();
    auto& cache=binary_caustic_trees();cache.moving.clear();cache.exact.clear();
    auto& angular=angular_binary_caustic_trees();angular.moving.clear();angular.exact.clear();
}

inline double binary_caustic_disk_clearance(
    BinaryCausticTrees& cache,double separation,double mass_ratio,SourcePosition source,double required,double source_radius)
{
    if(!(required>=0.0 && source_radius>=0.0) ||
       !std::isfinite(required+source_radius+source.x+source.y))return 0.0;
    double lower=std::max(binary_caustic_strip_clearance(separation,mass_ratio,source),
                         binary_caustic_radial_clearance(separation,mass_ratio,source));
    if(lower>required)return lower;
    const double width=std::min(0.125*source_radius,0.0005*std::abs(separation));
    lower=std::max(lower,cache.moving.clearance(separation,mass_ratio,source,required,width));
    if(lower>required)return lower;
    return std::max(lower,cache.exact.clearance(separation,mass_ratio,source,required,0.0));
}

inline double binary_caustic_disk_clearance(
    double separation,double mass_ratio,SourcePosition source,double required,double source_radius)
{
    return binary_caustic_disk_clearance(binary_caustic_trees(),separation,mass_ratio,source,required,source_radius);
}
inline double angular_binary_caustic_disk_clearance(
    double separation,double mass_ratio,SourcePosition source,double required,double source_radius)
{
    return binary_caustic_disk_clearance(angular_binary_caustic_trees(),separation,mass_ratio,source,required,source_radius);
}

} // namespace lcbinint::magnification::detail
