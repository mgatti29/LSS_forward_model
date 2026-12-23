// Ray projection of a periodic 3D grid onto HEALPix pixels for one lightcone shell.
// Observer at the lightcone origin (PKDGRAV pkd.c:346-363: replica offsets n-0.5, box coords in [-0.5,0.5)).
// Grid index u = (R - 0.5/N_IC)*N (box units) with periodic wrap (see README for derivation).
// out[p] = sum_s w_s * [ (1-t_s) F0(u) + t_s F1(u) ] / sum_s w_s, trilinear interpolation.
#include <math.h>
#include <stddef.h>

static inline float tri(const float *F, int N, double ux, double uy, double uz) {
    double fx = floor(ux), fy = floor(uy), fz = floor(uz);
    double dx = ux - fx, dy = uy - fy, dz = uz - fz;
    long ix = ((long)fx % N + N) % N, iy = ((long)fy % N + N) % N, iz = ((long)fz % N + N) % N;
    long jx = (ix + 1) % N, jy = (iy + 1) % N, jz = (iz + 1) % N;
    size_t NN = (size_t)N * N;
#define A(z, y, x) F[(size_t)(z) * NN + (size_t)(y) * N + (x)]
    double c00 = A(iz, iy, ix) * (1 - dx) + A(iz, iy, jx) * dx;
    double c01 = A(iz, jy, ix) * (1 - dx) + A(iz, jy, jx) * dx;
    double c10 = A(jz, iy, ix) * (1 - dx) + A(jz, iy, jx) * dx;
    double c11 = A(jz, jy, ix) * (1 - dx) + A(jz, jy, jx) * dx;
#undef A
    double c0 = c00 * (1 - dy) + c01 * dy;
    double c1 = c10 * (1 - dy) + c11 * dy;
    return (float)(c0 * (1 - dz) + c1 * dz);
}

void project_shell(const float *F0, const float *F1, int N, double shift, long npix, const double *vec,
                   int ns, const double *r, const double *w, const double *t, double *out) {
    // r in box units; vec npix x 3 unit vectors (x,y,z); F[z][y][x]
    double wsum = 0;
    for (int s = 0; s < ns; ++s) wsum += w[s];
#pragma omp parallel for schedule(static)
    for (long p = 0; p < npix; ++p) {
        double vx = vec[3 * p], vy = vec[3 * p + 1], vz = vec[3 * p + 2];
        double acc = 0;
        for (int s = 0; s < ns; ++s) {
            double ux = (r[s] * vx - shift) * N, uy = (r[s] * vy - shift) * N, uz = (r[s] * vz - shift) * N;
            double v0 = tri(F0, N, ux, uy, uz);
            double v1 = (F1 == F0 || t[s] == 0.0) ? v0 : tri(F1, N, ux, uy, uz);
            acc += w[s] * ((1 - t[s]) * v0 + t[s] * v1);
        }
        out[p] = acc / wsum;
    }
}
