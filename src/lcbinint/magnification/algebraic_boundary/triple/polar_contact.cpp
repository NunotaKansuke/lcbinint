// Uniform-source integral over polar image-plane cells.
#include "angular_uniform.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
using lcbinint::algebraic_boundary::triple::Complex;
using lcbinint::algebraic_boundary::triple::Geometry;
using lcbinint::algebraic_boundary::triple::complex_magnitude;

constexpr double eps = 128 * std::numeric_limits<double>::epsilon();

struct Lens {
    Geometry g;
    std::array<Complex, 3> lens;
    std::array<double, 3> mass, scale;
    double source_scale, norm, translation; int primary;
};
struct AngularStep { double half_width; Complex rotation, edge_rotation; };
// Only the direction changes on an angular split. Siblings share the same
// dyadic rotation and radial splits reuse their parent direction.
const auto& angular_steps() {
    static const auto steps=[]{
        std::array<AngularStep,64> table;
        double k=M_PI/8;
        for(auto& step:table){step={k,std::polar(1.,k*.5),std::polar(1.,k)};k*=.5;}
        return table;
    }();
    return steps;
}
struct Cell { double r0, r1; Complex direction; unsigned depth; };
struct Bounds {
    double lo,hi;
    int direction=0;
    bool needs_split=true;
    Complex normal{};
    double normal_change=INFINITY;
    int empty_half=0, full_half=0;
};
struct Entry { Cell cell; Bounds bound; };

// The active cells share one allocation. A popped slot is available to
// either child, including when its uncertainty puts it in another bucket.
class CellQueue {
    struct Slot {
        Entry entry;
        int previous;
    };
    std::vector<Slot> slots_;
    std::array<int,128> heads_;
    int free_slot_ = -1;

public:
    CellQueue() { heads_.fill(-1); }
    bool empty(int bucket) const { return heads_[bucket] < 0; }
    std::size_t peak_size() const { return slots_.size(); }

    void clear() {
        heads_.fill(-1);
        slots_.clear();
        free_slot_ = -1;
    }

    void push(int bucket, const Entry& entry) {
        int index = free_slot_;
        if (index < 0) {
            index = static_cast<int>(slots_.size());
            slots_.push_back({entry, heads_[bucket]});
        } else {
            free_slot_ = slots_[index].previous;
            slots_[index] = {entry, heads_[bucket]};
        }
        heads_[bucket] = index;
    }

    Entry pop(int bucket) {
        const int index = heads_[bucket];
        auto& slot = slots_[index];
        heads_[bucket] = slot.previous;
        slot.previous = free_slot_;
        free_slot_ = index;
        return slot.entry;
    }

    template<class Visitor>
    bool visit_in_order(Visitor visit) const {
        // Preserve the insertion order used to accumulate the arc estimates.
        std::vector<int> indices;
        for (int top : heads_) {
            indices.clear();
            for (int i=top; i>=0; i=slots_[i].previous) indices.push_back(i);
            for (auto it=indices.rbegin(); it!=indices.rend(); ++it)
                if (!visit(slots_[*it].entry)) return false;
        }
        return true;
    }
};

double cross(Complex x, Complex y) { return x.real()*y.imag() - x.imag()*y.real(); }
double dot(Complex x, Complex y) { return x.real()*y.real() + x.imag()*y.imag(); }

// Fraction of [-1,1]^2 below a*x+b*y=v, for nonnegative a,b.
double fraction(double v, double a, double b) {
    if (a < b) std::swap(a,b);
    if (v <= -a-b) return 0;
    if (v >= a+b) return 1;
    if (std::abs(v) <= a-b) return .5 + .5*v/a;
    const double q = a-std::abs(v)+b;
    const double tail = .125*(q/a)*(q/b);
    return v < 0 ? tail : 1-tail;
}

// Twice the oriented area swept by a straight polygon edge clipped to a disk.
// Inside segments contribute triangles, exterior segments circular sectors.
// Evaluate a small sector angle by the alternating atan series. For
// |y/x| <= 1/4 the truncation error is below 1.1e-14 radians.
double sector_angle(double y,double x) {
    if(x>0 && std::abs(y)<=.25*x){
        const double t=y/x,q=t*t;
        const double q2=q*q, q4=q2*q2;
        return t*((1-q/3 + q2*(1./5-q/7)) +
            q4*((1./9-q/11 + q2*(1./13-q/15)) + q4*(1./17-q/19)));
    }
    return std::atan2(y,x);
}
struct Edge {
    double da, db, norm, ab, side, proj;
    Edge(Complex a, Complex b)
        : da(std::norm(a)), db(std::norm(b)), norm(std::norm(b-a)),
          ab(dot(a,b)), side(cross(a,b)), proj(-dot(a,b-a)) {}
    void accumulate(double inner, double outer, double& low, double& high) const {
        if (da <= inner && db <= inner) {
            low += side;
            high += side;
        } else if (outer*norm <= side*side ||
                   (proj <= 0 && da >= outer) || (proj >= norm && db >= outer)) {
            const double angle = sector_angle(side,ab);
            low += inner*angle;
            high += outer*angle;
        } else {
            low += part(inner);
            high += part(outer);
        }
    }
    double part(double rr) const {
        if (da <= rr && db <= rr) return side;
        const double disc = rr*norm-side*side;
        if (!(disc > 0 && norm > 0)) return rr*sector_angle(side,ab);
        const double h = std::sqrt(disc);
        const double lo = std::max(0.,(proj-h)/norm), hi = std::min(1.,(proj+h)/norm);
        if (!(lo < hi)) return rr*sector_angle(side,ab);
        double sum = side*(hi-lo);
        if (lo > 0) sum += rr*sector_angle(side*lo,da-lo*proj);
        if (hi < 1) sum += rr*sector_angle(side*(1-hi),ab+hi*(db-ab));
        return sum;
    }
};

struct Node { Complex z,f,normal; std::array<Complex,3> inverse; };
struct EdgeCrossing {
    Complex direction{};
    double lower=0,upper=0,fraction=0;
    Node node;
};
// One integration owns this fixed table. A collision replaces a hint; all
// geometric keys are checked before a physical endpoint is used again.
struct EdgeCache {
    static constexpr unsigned index_bits=6;
    std::array<EdgeCrossing,1u<<index_bits> entries;
    EdgeCrossing& lookup(Complex direction,double lower,double upper) {
        const auto bits=[](double x){
            std::uint64_t value;
            std::memcpy(&value,&x,sizeof(value));
            return value;
        };
        const auto key=bits(direction.real())+(bits(direction.imag())>>2)+bits(lower)+(bits(upper)>>4);
        return entries[(key*UINT64_C(11400714819323198485))>>(64-index_bits)];
    }
};
// Integrate the shape derivative on the physical limb in one polar cell.
// Given the lens residual f, the outward normal is proportional to
// f + shear*conj(f). The normal velocity supplies every parameter tangent.
// A local Green integral with primitive (r^2-r0^2)/2 dtheta yields its area.
double terminal_arc(Cell c,const Lens& lens,std::array<double,8>& sum,std::array<double,8>& errors,int& arc_axis,const Bounds& box,EdgeCache& cache){
    const auto& g=lens.g;const auto& masses=lens.mass;
    const Complex u=c.direction,y(g.X,g.Y);
    const double k=angular_steps()[c.depth].half_width;
    const auto field=[&](Complex z0,Complex* shear_out=nullptr, std::array<Complex,3>* inverses=nullptr){
        Complex y0=z0-y,shear0{};
        for(int j=0;j<3;++j){
            Complex delta=z0-lens.lens[j], inv=delta*(1./std::norm(delta)),term=masses[j]*inv;
            if(inverses)(*inverses)[j]=inv;
            y0-=term; shear0+=term*inv;
        }
        if(shear_out)*shear_out=shear0;
        return y0;
    };
    const Complex rot=angular_steps()[c.depth].edge_rotation;
    Complex ul=u*std::conj(rot),ur=u*rot;
    std::array<Complex,4> corners{c.r0*ul,c.r1*ul,c.r1*ur,c.r0*ur};
    std::array<Complex,4> shear, residual;
    std::array<double,4> level;
    for(int i=0;i<4;++i){
        residual[i]=field(corners[i],&shear[i]);
        level[i]=std::norm(residual[i])-g.rho*g.rho;
    }

    const auto node_at=[&](Complex z){
        Node n;n.z=z;Complex shear;
        n.f=field(z,&shear,&n.inverse);
        n.normal=n.f+shear*std::conj(n.f);
        return n;
    };
    std::array<Node,7> nodes;
    int count=0;
    double outer_fraction=0, swept=0, area_delta=0;
    for(int i=0;i<4;++i){
        int j=(i+1)%4;
        const bool circle=i%2;
        EdgeCrossing* slot=nullptr;
        const Complex direction=circle?u:(i==0?ul:ur);
        // Circular edges are identified by sector direction, radius and
        // negative half-width. Radial edges use direction and radial limits.
        const double lower=circle?(i==1?c.r1:c.r0):c.r0;
        const double upper=circle?-k:c.r1;
        const bool forward=i<2;
        if((level[i]>0 && level[j]<0) || (level[i]<0 && level[j]>0)){
            slot=&cache.lookup(direction,lower,upper);
            // Only use a neighbour's endpoint if the normal enclosure proves
            // this edge has at most one crossing. Strict opposite corner
            // signs above also exclude a root exactly at the shared corner.
            const double projection=circle?std::abs(cross(box.normal,u)):std::abs(dot(box.normal,direction));
            const double drift=box.normal_change+(circle?k+eps:eps)*complex_magnitude(box.normal);
            if(slot->direction==direction && slot->lower==lower && slot->upper==upper &&
               projection>drift*(1+eps)){
                if(count==2)return NAN;
                nodes[6*count++]=slot->node;
                if(i==1)outer_fraction=level[i]<0?slot->fraction:1-slot->fraction;
                continue;
            }
        }
        const auto point=[&](double t){
            if(!circle)return corners[i]+t*(corners[j]-corners[i]);
            const double angle=(i==1?1:-1)*(2*t-1)*k;
            return (i==1?c.r1:c.r0)*u*std::polar(1.,angle);
        };
        const auto eval=[&](double t,double& slope){
            Complex z=point(t),K;
            Complex dir=circle?Complex(0,(i==1?2:-2)*k)*z:corners[j]-corners[i];
            Complex f=field(z,&K);
            slope=2*dot(f,dir+K*std::conj(dir));
            return std::norm(f)-g.rho*g.rho;
        };
        const auto corner_slope=[&](int index){
            const Complex dir=circle?Complex(0,(i==1?2:-2)*k)*corners[index]:corners[j]-corners[i];
            return 2*dot(residual[index],dir+shear[index]*std::conj(dir));
        };
        const double d0=corner_slope(i),d1=corner_slope(j),v0=level[i],v1=level[j];
        double lo=0,hi=1;
        double split=1,vm=v1;
        // A hidden pair needs an interior minimum for positive endpoints,
        // or an interior maximum for negative ones.
        if((v0>0)==(v1>0) && (d0<0)==(v0>0) && (d1>0)==(v0>0)){
            for(int iter=0;iter<22;++iter){
                const double t=.5*(lo+hi);double ds;
                const double vmid=eval(t,ds);
                if((vmid>0)!=(v0>0)){lo=hi=t;break;}
                // Bound the change of the lens map over the remaining edge.
                // If both the stationary point and this sample are on the
                // same side of the limb, a hidden pair is excluded.
                const Complex z=point(t);
                const double zscale=1+complex_magnitude(z);
                const double half_length=(hi-lo)*.5*(circle?2*k*(i==1?c.r1:c.r0):c.r1-c.r0)+eps*zscale;
                double change=half_length;
                double condition=zscale+lens.source_scale+g.rho;
                for(int j=0;j<3;++j){
                    const double scale=zscale+lens.scale[j];
                    const double distance=complex_magnitude(z-lens.lens[j])-eps*scale;
                    if(!(distance>half_length)){change=INFINITY;break;}
                    change+=half_length*masses[j]/(distance*(distance-half_length));
                    condition+=(masses[j]/distance)*(1+scale/distance);
                }
                const double gap=std::abs(vmid)/(std::sqrt(std::max(0.,vmid+g.rho*g.rho))+g.rho);
                if(gap>change*(1+eps)+eps*condition){
                    lo=hi=t;break;
                }
                if((d0>0)==(ds>0))lo=t;else hi=t;
            }
            split=.5*(lo+hi);
            double ds;vm=eval(split,ds);
        }
        double previous_crossing=0;
        bool inside=v0<0;
        for(int side=0;side<(split<1?2:1);++side){
            lo=side?split:0;hi=side?1:split;
            const double vl=side?vm:v0,vh=side?v1:vm;
            if((vl>0)==(vh>0))continue;
            double t=(lo*vh-hi*vl)/(vh-vl);
            if(split==1){
                // Use the two available physical edge slopes to predict the
                // crossing of the cubic Hermite interpolant. The physical
                // field, residual and bracket still decide acceptance.
                const double a=d0+d1-2*(vh-vl),b=3*(vh-vl)-2*d0-d1;
                const double candidate=t-(((a*t+b)*t+d0)*t+vl)/((3*a*t+2*b)*t+d0);
                if(candidate>lo && candidate<hi)t=candidate;
            }
            if(count==2)return NAN;
            Node node;
            const double edge_length=circle?2*k*(i==1?c.r1:c.r0):c.r1-c.r0;
            for(int iter=0;;++iter){
                node=node_at(point(t));
                const double level=std::norm(node.f)-g.rho*g.rho;
                if(std::abs(level)<1e-12*g.rho*g.rho)break;
                // Even when deflection subtraction limits the residual, a
                // resolved sign bracket bounds the physical endpoint position.
                if((hi-lo)*edge_length<=4*std::numeric_limits<double>::epsilon()*(1+c.r1))break;
                if(iter==64)return NAN;
                const Complex dir=circle?Complex(0,(i==1?2:-2)*k)*node.z:corners[j]-corners[i];
                const double next=t-level/(2*dot(node.normal,dir));
                if(std::abs(next-t)*edge_length<=std::numeric_limits<double>::epsilon()*(1+c.r1))break;
                if((level>0)==(vl>0))lo=t;else hi=t;
                t=iter<24 && next>lo && next<hi?next:.5*(lo+hi);
            }
            if(slot){
                slot->direction=direction;slot->lower=lower;slot->upper=upper;
                slot->fraction=forward?t:1-t;slot->node=node;
            }
            nodes[6*count++]=node;
            if(i==1 && inside)outer_fraction+=t-previous_crossing;
            inside=!inside;previous_crossing=t;
        }
        if(i==1 && inside)outer_fraction+=1-previous_crossing;
    }
    // Multiple arcs here require a finer chart to resolve connectivity.
    if(count%2)return NAN;
    if(count==2){
        // Write the arc as z(t) = z_start + t*chord + h(t)*perp.
        // The cell normal enclosure proves a consistent projection sign on
        // the limb. If the chart turns, subdivision builds a shorter chord.
        const Complex chord=nodes[6].z-nodes[0].z,perp(-chord.imag(),chord.real());
        const double length=complex_magnitude(chord);
        const double center_slope=dot(box.normal,perp);
        if(!(std::abs(center_slope)>length*box.normal_change*(1+eps)))return NAN;
        const auto project=[&](Complex seed,Node& node) {
            double position=0,lo=-INFINITY,hi=INFINITY;
            for(int iter=0;iter<40;++iter) {
                node=node_at(seed+position*perp);
                const double slope=dot(node.normal,perp);
                if(!(slope*center_slope>0))return false;
                const double level=std::norm(node.f)-g.rho*g.rho;
                const double step=level/(2*slope);
                if(step>0)hi=position;else lo=position;
                if((hi-lo)*length<=4*std::numeric_limits<double>::epsilon()*(1+c.r1) ||
                   std::abs(step)*length<=2*std::numeric_limits<double>::epsilon()*(1+c.r1) ||
                   std::abs(level)<1e-12*g.rho*g.rho){
                    const double pad=eps*(1+c.r1);
                    const double radius=complex_magnitude(node.z);
                    return radius+pad>=c.r0 && radius<=c.r1+pad &&
                        cross(ul,node.z)>=-pad && cross(node.z,ur)>=-pad;
                }
                if(!(std::abs(step)<1.5))return false;
                const double next=position-step;
                position=next>lo && next<hi ? next:.5*(lo+hi);
            }
            return false;
        };
        const Complex center=.5*(nodes[0].z+nodes[6].z);
        // Match the implicit endpoint slopes before Newton polishing. The
        // midpoint provides the remaining quartic correction at interior nodes.
        const double start=dot(nodes[0].normal,perp),end=dot(nodes[6].normal,perp);
        if(!(start*center_slope>0 && end*center_slope>0))return NAN;
        const double left=-dot(nodes[0].normal,chord)/start,right=-dot(nodes[6].normal,chord)/end;
        const Complex mid_seed=center+.125*(left-right)*perp;
        if(!project(mid_seed,nodes[3]))return NAN;
        const Complex mid=nodes[3].z;
        // Lobatto's four nodes are embedded in the seven-point extension.
        // Both estimates integrate the same physical value/derivative samples.
        constexpr double position[]={0.,(1.-0.81649658092772603273)*.5,
            (1.-0.44721359549995793928)*.5,.5,(1.+0.44721359549995793928)*.5,
            (1.+0.81649658092772603273)*.5,1.};
        for(int i:{1,2,4,5}){
            const double t=position[i];
            const double product=t*(1-t);
            const Complex seed=nodes[0].z+t*chord+product*((1-t)*left-t*right)*perp+
                (16*product*product)*(mid-mid_seed);
            if(!project(seed,nodes[i]))return NAN;
        }
        // Bisect the arc where its contribution was under-resolved. Compare
        // the crossing fractions of the radial and angular cell midlines.
        const double rmid=.5*(c.r0+c.r1);
        const double radial0=std::norm(nodes[0].z)-rmid*rmid,radial1=std::norm(nodes[6].z)-rmid*rmid;
        const double angle0=cross(u,nodes[0].z),angle1=cross(u,nodes[6].z);
        const double radial_span=std::abs(radial1-radial0),angle_span=std::abs(angle1-angle0);
        if(radial_span>0 && angle_span>0)
            arc_axis=std::abs(radial0+radial1)*angle_span<std::abs(angle0+angle1)*radial_span?1:-1;
        constexpr double fine_weights[]={77./2940,432./2940,625./2940,672./2940,
            625./2940,432./2940,77./2940};
        constexpr double coarse_weights[]={1./12,0.,5./12,0.,5./12,0.,1./12};
        const int primary=lens.primary,first=primary==1?0:1,second=primary==2?0:2;
        for(int i=0;i<7;++i){
            const auto& node=nodes[i];const Complex z0=node.z;
            const double slope=dot(node.normal,perp);
            if(!(slope*center_slope>0))return NAN;
            // With positive boundary orientation, dz/dt is i*normal
            // times |chord|²/|slope|. The Green area and all eight shape
            // derivatives therefore share one Jacobian factor.
            const double jacobian=std::norm(chord)/std::abs(slope);
            const double radius2=std::norm(z0);
            const double area=.5*((radius2-c.r0*c.r0)/radius2)*dot(z0,node.normal)*jacobian;
            swept+=fine_weights[i]*area;
            const double difference=coarse_weights[i]-fine_weights[i];
            area_delta+=difference*area;
            const double density=jacobian*lens.norm;
            const double weight=fine_weights[i]*density,weight_delta=difference*density;
            const Complex f0=node.f,p0=node.inverse[primary],p1=node.inverse[first],p2=node.inverse[second];
            const Complex t1=masses[first]*p1*p1,t2=masses[second]*p2*p2;
            const std::array<double,8> terms{f0.real(),f0.imag(),g.rho,
                dot(f0,p1-p0),dot(f0,p2-p0),dot(f0,t1),dot(f0,t2),cross(f0,t2)};
            for(int j=0;j<8;++j){
                const double contribution=weight*terms[j];
                sum[j]+=contribution;
                errors[j]+=weight_delta*terms[j];
            }
        }
    }
    for(auto& v:errors)v=std::abs(v);
    errors[2]+=2*std::abs(area_delta)*lens.norm/g.rho;
    return (swept+outer_fraction*k*(c.r1-c.r0)*(c.r1+c.r0))*lens.norm;
}
template<bool Gradient>
Bounds bound(Cell c, const Lens& lens) {
    const auto& g = lens.g;
    const double r = .5*(c.r0+c.r1), h = .5*(c.r1-c.r0);
    const double k = angular_steps()[c.depth].half_width;
    const double area = (c.r1-c.r0)*(2*k)*r*lens.norm;
    const Complex u = c.direction, z = r*u, y(g.X,g.Y);
    // |r' exp(i dt)-r|^2=(r'-r)^2+2*r*r'*(1-cos(dt)).
    const double radius = std::sqrt(h*h+r*c.r1*k*k)*(1+eps)+eps*(1+c.r1+lens.translation);
    const auto& masses = lens.mass;
    const auto at_pole = [&](int pole, double far_distance) -> Bounds {
        double other = complex_magnitude(z-y)+radius+g.rho;
        for (int j=0; j<3; ++j) {
            if (j == pole) continue;
            const double gap = j ? complex_magnitude(z-lens.lens[j])-radius : c.r0;
            if (!(gap > 0)) return {0,area};
            other += masses[j]/gap;
        }
        return masses[pole] > far_distance*other*(1+eps) ? Bounds{0,0} : Bounds{0,area};
    };
    if (c.r0 == 0) return at_pole(0,c.r1);

    // Separate the primary's exact (r-m0/r)*exp(i theta) term. Close to
    // its Einstein ring the tangential derivative can be much smaller
    // than the sum of the two individual derivatives.
    const double deflection = masses[0]/r, scaled = deflection/r;
    const double displacement = r-deflection;
    Complex f = displacement*u-y, shear{};
    double condition = 1+r+lens.source_scale+deflection*(1+(1+r)/c.r0);
    double remainder = 0, shear_scale = 1;
    std::array<double,3> reciprocal, reciprocal_gap;
    double rotating_remainder=.5*lens.source_scale*k*k+scaled*h*h/c.r0;
    for (int j=1; j<3; ++j) {
        const Complex delta = z-lens.lens[j];
        const double d = complex_magnitude(delta);
        if (!(d > radius)) return at_pole(j,d+radius);
        const double invd=1/d;
        const Complex inv=delta*(invd*invd), term=masses[j]*inv;
        f -= term;
        shear += term*inv;
        const double invgap = 1/(d-radius), def = masses[j]*invd;
        if constexpr(Gradient){reciprocal[j]=invd;reciprocal_gap[j]=invgap;}
        condition += def*(1+(1+r+lens.scale[j])*invgap);
        shear_scale += masses[j]*invgap*invgap;
        remainder += def*(radius*invd)*(radius*invgap);
        if constexpr(!Gradient){
            // In the frame rotated with the ray the inverse pole denominator
            // is r' * conj(u) - exp(i*delta) * conj(pole). Bound its Taylor
            // remainder using |dD| <= h + |pole|*k and |D'| >= d-radius.
            const double shift=h+lens.scale[j]*k;
            rotating_remainder+=def*invd*(shift*shift*invgap+.5*lens.scale[j]*k*k);
        }
    }
    // The affine image of the polar cell is a parallelogram. The exact
    // source offset lies within 'e' of the corresponding affine point.
    double e = (remainder + complex_magnitude(shear)*(h*k+.5*r*k*k)
        + scaled*h*h/c.r0 + (1+scaled)*h*k + .5*std::abs(displacement)*k*k
        + eps*(condition+radius*shear_scale))*(1+eps);
    const Complex tide=shear*std::conj(u);
    const auto ar=h*((1+scaled)*u+tide);
    const auto angular=k*(displacement*u-r*tide);
    Complex at(-angular.imag(),angular.real());
    if constexpr(!Gradient){
        const double rotated=(rotating_remainder+eps*(condition+radius*shear_scale))*(1+eps);
        // Rotation preserves the disk. Its angular derivative subtracts i*f
        // and the primary radial term no longer contributes mixed curvature.
        if(rotated<e){
            e=rotated;
            at-=Complex(-k*f.imag(),k*f.real());
        }
    }
    const double range = std::sqrt(std::norm(ar)+std::norm(at)+2*std::abs(dot(ar,at)))+e;
    const double fmag = complex_magnitude(f);
    if (fmag-range > g.rho*(1+eps)) return {0,0,0,false};
    if (fmag+range < g.rho*(1-eps)) return {area,area,0,false};

    // The source-centre normal separates a missing corner even when the
    // two edge normals do not. Convexity puts the farthest affine point
    // at a vertex, so all four inside bounds certify the entire cell.
    const double fa=dot(f,ar), fb=dot(f,at);
    const double a=std::abs(fa), b=std::abs(fb);
    const double norm_error=eps*(fmag+range+g.rho)*(fmag+range+g.rho);
    if (fmag*(fmag-g.rho-e) > a+b+norm_error) return {0,0,0,false};
    const double ab=dot(ar,at);
    const double vertex=std::norm(f)+std::norm(ar)+std::norm(at)
                        +2*std::max(fa+std::abs(fb+ab),-fa+std::abs(fb-ab));
    if (g.rho>e && vertex+norm_error<(g.rho-e)*(g.rho-e)) return {area,area,0,false};

    const double ratio = r*k/h;
    bool split_radial = ratio < 1;
    if (std::norm(ar)*ratio*ratio > 16*std::norm(at))
        split_radial = ratio < .25 || (ratio <= 64 && std::norm(ar) > std::norm(at)+e*e);
    const double det = cross(ar,at);
    const double upper = g.rho+e+eps*(fmag+range+g.rho);
    const auto separates = [&](Complex axis) {
        const double normal = std::abs(cross(f,axis))-std::abs(det)-eps*(fmag*range+range*range);
        return normal > 0 && normal*normal > upper*upper*std::norm(axis)*(1+eps);
    };
    if (separates(ar) || separates(at)) return {0,0,0,false};

    // In the half-cell facing away from the source centre the split
    // coordinate has nonnegative projection onto f. Only the other
    // coordinate can reduce the distance along this separating axis.
    const double half_projection=split_radial?fb:fa;
    const int empty_half=fmag*(fmag-g.rho-e)>std::abs(half_projection)+norm_error?
        ((split_radial?fa:fb)>0?1:-1):0;
    // The other half is entirely inside if both endpoints on its
    // outer face and both endpoints on the bisector are inside.
    int full_half=0;
    if (fmag+e<g.rho) {
        const double axial=split_radial?fa:fb;
        const int inward=axial>0?-1:1;
        const double transverse2=std::norm(split_radial?at:ar);
        const double axial2=std::norm(split_radial?ar:at);
        const double farthest=std::norm(f)+transverse2+
            std::max(2*std::abs(half_projection),axial2-2*std::abs(axial)+
                     2*std::abs(half_projection+inward*ab));
        if(farthest+norm_error<(g.rho-e)*(g.rho-e))full_half=inward;
    }
    Complex center_normal{};
    double normal_change=INFINITY;
    if constexpr(Gradient){
        const Complex full_shear=shear+scaled*u*u;
        const Complex normal=f+full_shear*std::conj(f);
        double shear_change=0;
        const double primary_distance=complex_magnitude(z);
        if(primary_distance>radius){
            reciprocal[0]=1/primary_distance;reciprocal_gap[0]=1/(primary_distance-radius);
            for(int j=0;j<3;++j){
                // |1/delta'² - 1/delta²| <= |dz|/(d*gap) * (1/d + 1/gap).
                shear_change+=(masses[j]*radius*reciprocal[j]*reciprocal_gap[j])*
                    (reciprocal[j]+reciprocal_gap[j]);
            }
            shear_change*=1+eps;
        }else shear_change=INFINITY;
        const Complex nr=ar+full_shear*std::conj(ar),nt=at+full_shear*std::conj(at);
        const double affine_change=std::sqrt(std::norm(nr)+std::norm(nt)+2*std::abs(dot(nr,nt)));
        normal_change=(affine_change+(1+complex_magnitude(full_shear))*e+g.rho*shear_change+
            eps*(1+complex_magnitude(full_shear))*(fmag+range))*(1+eps);
        center_normal=normal;
        if(normal_change>.75*complex_magnitude(normal) || range>.5*g.rho || e>.05*g.rho) {
            // Each polar edge rotates by at most k from its centre direction.
            // A fixed normal projection sign at every zero allows one crossing.
            const double drift=normal_change+(k+eps)*complex_magnitude(normal);
            const bool radial=std::abs(dot(normal,u))>drift*(1+eps);
            const bool angular=std::abs(cross(normal,u))>drift*(1+eps);
            const auto misses=[&](Complex center,Complex along) {
                // The entire affine segment plus its remainder stays inside
                // or outside the disk. Test its nearest and farthest points.
                const double l2=std::norm(along);
                const double padding=e+eps*(fmag+range+g.rho);
                const double nearest=l2>0?std::clamp(-dot(center,along)/l2,-1.,1.):0.;
                const Complex axis=center+nearest*along;
                if(dot(center,axis)-std::abs(dot(along,axis))>(g.rho+padding)*complex_magnitude(axis))return true;
                return g.rho>padding && std::norm(center)+l2+2*std::abs(dot(center,along))<
                    (g.rho-padding)*(g.rho-padding);
            };
            const bool simple_edges=(radial && angular) ||
                (radial && misses(f+ar,at) && misses(f-ar,at)) ||
                (angular && misses(f+at,ar) && misses(f-at,ar));
            if(!simple_edges)return {0,area,split_radial?1:-1,true,{},INFINITY,empty_half,full_half};
        }
    }

    const auto weighted = [&](double lo, double hi, double pad) -> Bounds {
        // Multiply an area fraction in dr*dtheta by the bounds on r.
        const double lower=std::max(0.,lo-pad), upper=std::min(1.,hi+pad);
        // A given unweighted fraction has least radial weight when packed
        // against r0 and greatest weight when packed against r1.
        return {area*lower*(1-(h/r)*(1-lower)),
                area*upper*(1+(h/r)*(1-upper)), split_radial ? 1 : -1,false,
                center_normal,normal_change,empty_half,full_half};
    };

    // Bound the circular limb between a chord and its tangent when the
    // extra sagitta is comparable to the nonlinear map remainder.
    const double transverse = std::abs(cross(f,ar))+std::abs(cross(f,at));
    const double lower = fmag*(g.rho-e);
    if (g.rho > e && fmag*fmag > a+b+eps*range*range &&
        transverse*transverse < lower*lower && transverse*transverse < 16*e*fmag*fmag*g.rho) {
        const double padding = norm_error;
        // Subtract roundoff before taking the square root near tangency.
        const double chord2 = (lower-transverse)*(lower+transverse)-padding*padding
                              -eps*(lower*lower+transverse*transverse);
        if (chord2 > 0) {
            const double lo = fraction(std::sqrt(chord2)-fmag*fmag-padding,a,b);
            const double hi = fraction(fmag*(g.rho+e)-fmag*fmag+padding,a,b);
            return weighted(lo,hi,eps);
        }
    }

    const double size = std::norm(f)+range*range+g.rho*g.rho;
    if (std::abs(det) > 1e-9*size && e < .25*g.rho) {
        // At most eight small sectors per radius, each with < 1.2e-14
        // angular error including rounding, divided by 8*|det| below.
        const double pad = (1e-11*size + 1.2e-14*upper*upper)/std::abs(det);
        const Complex p=f-ar-at, q=f+ar-at, s=f+ar+at, t=f-ar+at;
        const double l2=(g.rho-e)*(g.rho-e), h2=(g.rho+e)*(g.rho+e);
        double lo=0, hi=0;
        for (const Edge edge : {Edge(p,q),Edge(q,s),Edge(s,t),Edge(t,p)}) {
            edge.accumulate(l2,h2,lo,hi);
        }
        lo = std::clamp(lo/(8*det),0.,1.);
        hi = std::clamp(hi/(8*det),0.,1.);
        if (hi >= lo) return weighted(lo,hi,pad);
    }
    const double v = g.rho*g.rho-std::norm(f);
    const double err = 2*fmag*e+eps*(size+2*(a+b));
    return weighted(fraction(v-err-range*range,2*a,2*b),fraction(v+err,2*a,2*b),eps);
}
} // namespace

namespace lcbinint::algebraic_boundary::triple {
template<bool Gradient>
static std::optional<AngularUniformValue> polar_contact_integral(Geometry g, double atol, double rtol, std::array<double,8>* gradient) {
    int work=0, inherited=0;
    const double rho=g.rho;
    for (double v : {g.X,g.Y,rho,g.m1,g.m2,g.a,g.bx,g.by,atol,rtol}) if (!std::isfinite(v)) return std::nullopt;
    if (!(g.m1>0 && g.m2>0 && g.m1+g.m2<1 && rho>0 && atol>=0 && rtol>=0 && (atol>0 || rtol>0)))
        return std::nullopt;
    auto poles=g.lenses();
    auto masses=g.masses();
    // Center the polar coordinates on the strongest pole so its exact radial
    // deflection is independent of the input order of the lenses.
    const auto primary=std::max_element(masses.begin(),masses.end())-masses.begin();
    const Complex center=poles[primary];
    const double shift=std::abs(center);
    if(primary!=0) {
        g.X-=center.real();g.Y-=center.imag();
        for(auto& pole:poles)pole-=center;
        std::swap(poles[0],poles[primary]);
        std::swap(masses[0],masses[primary]);
    }
    const std::array<double,3> lengths{0.,std::abs(poles[1]),std::abs(poles[2])};
    const double source_norm=std::hypot(g.X,g.Y);
    const double outer=2+std::max({lengths[1],lengths[2],source_norm+rho});
    if(!std::isfinite(outer/rho))return std::nullopt;
    Lens lens{g,poles,masses,lengths,source_norm+shift,1/(M_PI*rho*rho),shift,int(primary)};
    CellQueue queue;
    int peak = -1;
    long double lo=0, hi=0;std::array<long double,8> sum{};
    // Keep an explicit allowance for area accumulation after subtracting
    // coarse cells. Refuse geometries where the initial disk is too large.
    const double initial_area=(outer/rho)*(outer/rho);
    const auto uncertainty = [&] {
        return .5L*(hi-lo) + initial_area*(eps+8*work*std::numeric_limits<long double>::epsilon());
    };
    const auto enqueue=[&](Cell cell,Bounds b,bool force_split){
        if(b.lo==b.hi)return;
        static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double)==8);
        const double width=b.hi-b.lo;
        std::uint64_t repr;
        std::memcpy(&repr,&width,sizeof(repr));
        const int bucket=force_split?127:std::clamp(int(repr>>52)-1023+64,0,127);
        queue.push(bucket,{cell,b});
        peak=std::max(peak,bucket);
    };
    const auto add=[&](Cell cell,bool arc){
        const auto b=arc?bound<Gradient>(cell,lens):bound<false>(cell,lens);
        ++work;
        if(!(b.lo>=0 && b.hi>=b.lo && std::isfinite(b.hi)))return false;
        lo+=b.lo;hi+=b.hi;
        enqueue(cell,b,arc && b.needs_split);
        return true;
    };
    auto divide=[&](Cell cell,Bounds bb,Cell& left,Cell& right){
        left=right=cell;
        const bool radial=bb.direction ? bb.direction>0 :
            left.r1-left.r0 > .5*(left.r1+left.r0)*(2*angular_steps()[left.depth].half_width);
        if (radial) left.r1=right.r0=.5*(left.r0+left.r1);
        else {
            if(left.depth+1>=angular_steps().size())return false;
            const Complex rotation=angular_steps()[left.depth].rotation;
            left.direction*=std::conj(rotation);
            right.direction*=rotation;
            ++left.depth; ++right.depth;
        }
        return true;
    };
    // Outside 'outer' the distance to each pole exceeds two, while
    // |z-source| exceeds rho+2. No part of an image lies there.
    for (int j=0; j<8; ++j)
        if (!add({0,outer,std::polar(1.,(j+.5)*M_PI/4),0},Gradient)) return std::nullopt;
    const auto refine_top=[&](bool arc){
        auto top=queue.pop(peak);
        lo-=top.bound.lo;hi-=top.bound.hi;
        Cell left,right;
        if(!divide(top.cell,top.bound,left,right))return false;
        const auto visit=[&](Cell child,int side){
            if(top.bound.empty_half!=side && top.bound.full_half!=side)return add(child,arc);
            // A certified child still counts towards the cell budget and
            // accumulation allowance, but needs no new lens evaluation.
            ++work;
            ++inherited;
            if(top.bound.full_half==side){
                const double area=(child.r1-child.r0)*angular_steps()[child.depth].half_width*
                    (child.r0+child.r1)*lens.norm;
                lo+=area;
                hi+=area;
            }
            return true;
        };
        if(!visit(left,-1) || !visit(right,1))return false;
        while(peak>=0 && queue.empty(peak))--peak;
        return true;
    };
    while(peak>=0 && work<200000 && (Gradient?peak==127:uncertainty()>atol+rtol*lo))
        if(!refine_top(Gradient))return std::nullopt;
    if constexpr(!Gradient){
        const double error=double(uncertainty()),value=double(.5L*(hi+lo));
        if(!(value>0 && std::isfinite(value) && error>=0 && error<=atol+rtol*lo))
            return std::nullopt;
        return AngularUniformValue{value,error,work-inherited,(work-8)/2};
    }
    if(peak==127)return std::nullopt;
    struct ArcSample {
        Entry entry;
        double area;
        int arc_axis=0;
        std::array<double,8> tangent{},delta{};
    };
    std::vector<ArcSample> frontier;
    frontier.reserve(queue.peak_size());
    std::array<long double,8> variations{};
    long double improved=lo;
    EdgeCache cache;
    int arc_work=0;
    // Compare the embedded Lobatto estimates on the same arc. Refine only cells that
    // dominate a component whose accumulated quadrature error is too large.
    const auto append=[&](auto& self,Entry entry,int depth)->bool {
        const auto& box=entry.bound;
        if(!(box.lo>=0 && box.hi>=box.lo && std::isfinite(box.hi)))return false;
        if(box.hi==box.lo)return true;
        if(depth>=24 || ++arc_work>=200000)return false;
        ArcSample sample{entry};
        const double area=terminal_arc(entry.cell,lens,sample.tangent,sample.delta,sample.arc_axis,box,cache);
        if(!std::isfinite(area)){
            Cell left,right;
            if(!divide(entry.cell,box,left,right))return false;
            auto lb=bound<true>(left,lens),rb=bound<true>(right,lens);
            work+=2;lo+=lb.lo+rb.lo-box.lo;hi+=lb.hi+rb.hi-box.hi;
            improved+=lb.lo+rb.lo-box.lo;
            return self(self,{left,lb},depth+1) && self(self,{right,rb},depth+1);
        }
        sample.area=std::clamp(area,box.lo,box.hi);
        improved+=sample.area-box.lo;
        sample.delta[2]+=2*std::abs(area-sample.area)/rho;
        for(int j=0;j<8;++j){
            if(!std::isfinite(sample.tangent[j]))return false;
            sum[j]+=sample.tangent[j];
            variations[j]+=sample.delta[j];
        }
        frontier.push_back(std::move(sample));
        return true;
    };
    if(!queue.visit_in_order([&](const Entry& entry){return append(append,entry,0);}))return std::nullopt;
    std::vector<ArcSample> previous;
    for(int pass=0;;++pass){
        bool ready=true;
        std::array<long double,8> threshold;
        for(int j=0;j<8;++j){
            const long double tangent=sum[j]-(j==2?2*improved/rho:0);
            if(!std::isfinite(tangent))return std::nullopt;
            (*gradient)[j]=double(tangent);
            threshold[j]=INFINITY;
            if(variations[j]>atol+rtol*std::abs(tangent)){
                // Refine the largest local defects first. Spend the remaining
                // passes more broadly if a component converges slowly.
                long double largest=0;
                for(const auto& arc:frontier)largest=std::max(largest,static_cast<long double>(arc.delta[j]));
                const long double mean=variations[j]/std::max<size_t>(1,frontier.size());
                threshold[j]=pass<6 ? std::min(4*mean,.5L*largest):.5L*mean;
                ready=false;
            }
        }
        if(ready)break;
        if(pass>=12)return std::nullopt;
        previous.clear();
        previous.swap(frontier);
        frontier.reserve(previous.size());
        for(auto& estimate:previous){
            bool refine=false;
            for(int j=0;j<8;++j)refine|=estimate.delta[j]>threshold[j];
            if(!refine){frontier.push_back(std::move(estimate));continue;}
            Cell left,right;
            auto split=estimate.entry.bound;
            if(estimate.arc_axis)split.direction=estimate.arc_axis;
            if(!divide(estimate.entry.cell,split,left,right))return std::nullopt;
            auto lb=bound<true>(left,lens),rb=bound<true>(right,lens);
            work+=2;lo+=lb.lo+rb.lo-estimate.entry.bound.lo;hi+=lb.hi+rb.hi-estimate.entry.bound.hi;
            improved+=lb.lo+rb.lo-estimate.area;
            for(int j=0;j<8;++j){
                sum[j]-=estimate.tangent[j];
                variations[j]-=estimate.delta[j];
            }
            if(!append(append,{left,lb},0) || !append(append,{right,rb},0))return std::nullopt;
        }
    }
    // The local Green areas and the normal derivatives use the same arcs.
    // Retain the original certified flux interval for the joint value.
    const double joint=double(improved);
    // Arc accuracy and the flux enclosure need different resolutions.
    // Continue the same tree using area bounds alone once an arc is accurate.
    const auto flux_error=[&]{return double(uncertainty()+std::abs(.5L*(hi+lo)-joint));};
    const double allowance=atol+rtol*joint;
    if(!(joint>0 && std::isfinite(joint)))return std::nullopt;
    if(flux_error()>allowance){
        queue.clear();
        peak=-1;
        for(const auto& arc:frontier)enqueue(arc.entry.cell,arc.entry.bound,false);
        while(peak>=0 && work<200000 && flux_error()>allowance){
            if(joint<lo-allowance || joint>hi+allowance || !refine_top(false))return std::nullopt;
        }
    }
    const double joint_error=flux_error();
    // In the point-source limit dmu/drho is the difference of two terms of
    // order mu/rho. Nested arc estimates can agree while both have lost the
    // small derivative. In that regime also charge the certified area error.
    const double normalization=2*joint/rho;
    if(std::abs((*gradient)[2])<std::sqrt(std::max(atol,rtol))*normalization &&
       2*joint_error/rho>atol+rtol*std::abs((*gradient)[2]))return std::nullopt;
    if(!(joint>0 && joint_error<=atol+rtol*joint))return std::nullopt;
    return AngularUniformValue{joint,joint_error,work-inherited+arc_work,(work-8)/2};
}
std::optional<AngularUniformValue> polar_contact_value(
        Geometry g,double atol,double rtol,std::array<double,8>* gradient){
    return gradient?polar_contact_integral<true>(g,atol,rtol,gradient):
                    polar_contact_integral<false>(g,atol,rtol,nullptr);
}
} // namespace lcbinint::algebraic_boundary::triple
