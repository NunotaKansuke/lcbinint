#include "/rogue1_8/nunota/lcbinint/experiments/algebraic_boundary/src/lcbinint/model/orbital_motion.cpp"
extern "C" void current_orbit(double t,double s,double a,double g1,double g2,double g3,double z,double ar,double ref,double* out) {
 auto r=lcbinint::model::kepler_orbital_motion_3d(t,s,a,g1,g2,g3,z,ar,ref);
 out[0]=r.separation;out[1]=r.angle;out[2]=r.line_of_sight_separation;
}
