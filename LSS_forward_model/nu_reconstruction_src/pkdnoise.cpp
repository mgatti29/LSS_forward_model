// Standalone extract of PKDGRAV3 white-noise generation (whitenoise.cxx, 2025 copy at
// /global/homes/m/mgatti/PKDGRAV3plus/pkdgrav3, md5 ed651124d3fb5e0db5166cf2e17860f7).
// Logic of pairc / pencilNoise / FillNoise is reproduced line by line, with the blitz
// arrays replaced by a plain C array out[k][j][i] (i = x index 0..nGrid/2, fastest),
// i.e. numpy shape (nGrid, nGrid, nGrid//2+1) indexed [z, y, x].
// RngStream.c is copied unchanged (md5 c372e91a5474e8035665fa983e0c8067).
#include <complex>
#include <cmath>
#include <cstdlib>
extern "C" {
#include "RngStream.h"
}
typedef std::complex<float> complex_t;
static const complex_t I(0, 1);

static complex_t pairc(RngStream g, int bFixed, float fPhase) {
    float x1, x2, w;
    do {
        x1 = 2.0 * RngStream_RandU01(g) - 1.0;
        x2 = 2.0 * RngStream_RandU01(g) - 1.0;
        w = x1 * x1 + x2 * x2;
    } while (w >= 1.0 || w == 0.0);
    if (!bFixed) {
        w = sqrt(-log(w) / w);
        return w * (x1 + I * x2);
    } else {
        float theta = atan2f(x2, x1) + fPhase;
        return cosf(theta) + I * sinf(theta);
    }
}

// pencil has iNyquist+1 elements
static void pencilNoise(RngStream g, int bFixed, float fPhase, complex_t *pencil, int nGrid, int j, int k) {
    int iNyquist = nGrid / 2;
    int jj = j <= iNyquist ? j * 2 : (nGrid - j) * 2 % nGrid + 1;
    int kk = k <= iNyquist ? k * 2 : (nGrid - k) * 2 % nGrid + 1;
    complex_t v_ny, v_wn;
    RngStream_ResetStartStream(g);
    if (k <= iNyquist && (k % iNyquist != 0 || j <= iNyquist)) {
        RngStream_AdvanceState(g, 0, (1LL << 40) * jj + (1LL << 20) * kk);
        v_ny = pairc(g, bFixed, fPhase);
        v_wn = pairc(g, bFixed, fPhase);
        if ((j == 0 || j == iNyquist) && (k == 0 || k == iNyquist)) {
            v_ny = std::real(v_ny);
            v_wn = std::real(v_wn);
            if (k == 0 && j == 0) v_wn = 0.0;
        }
    } else {
        int jjc = j <= iNyquist ? j * 2 + 1 : (nGrid - j) % nGrid * 2;
        int kkc = k <= iNyquist ? k * 2 + 1 : (nGrid - k) % nGrid * 2;
        if (k % iNyquist == 0) { kkc = kk; }
        if (j % iNyquist == 0) { jjc = jj; }
        RngStream_AdvanceState(g, 0, (1LL << 40) * jjc + (1LL << 20) * kkc);
        v_ny = conj(pairc(g, bFixed, fPhase));
        v_wn = conj(pairc(g, bFixed, fPhase));
        RngStream_ResetStartStream(g);
        RngStream_AdvanceState(g, 0, (1LL << 40) * jj + (1LL << 20) * kk);
        pairc(g, bFixed, fPhase); pairc(g, bFixed, fPhase);
    }
    pencil[iNyquist] = v_ny;
    pencil[0] = v_wn;
    for (int i = 1; i <= iNyquist - 1; ++i) pencil[i] = pairc(g, bFixed, fPhase);
}

extern "C" void fill_noise(int nGrid, unsigned long seed, int bFixed, float fPhase, int incprec,
                           complex_t *out, int kmin, int kmax) {
    // fills z-planes k in [kmin, kmax)
    const int nx = nGrid / 2 + 1;
#pragma omp parallel
    {
        unsigned long fullKey[6] = {seed, seed, seed, seed, seed, seed};
        RngStream g = RngStream_CreateStream("IC");
        if (incprec) RngStream_IncreasedPrecis(g, 1);
        RngStream_SetSeed(g, fullKey);
#pragma omp for schedule(dynamic, 16) collapse(2)
        for (int k = kmin; k < kmax; ++k)
            for (int j = 0; j < nGrid; ++j)
                pencilNoise(g, bFixed, fPhase, out + ((size_t)(k - kmin) * nGrid + j) * nx, nGrid, j, k);
        RngStream_DeleteStream(&g);
    }
}
