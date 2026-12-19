#!/usr/bin/env bash
# Build the GPU environment of measure_gpu.py on a new cluster (tested: NERSC Perlmutter, CUDA 12.9, A100).
# Pinned sources: ducc0 'cuda-sht' (msyriac/ducc 1e2e41e9), pixell 'jax' (msyriac/pixell 08d4a4d),
# somapy (meganzyf/spherical_st_des 4774821), PixPoint 8.1.0 (D-Gebauer/PixPoint tag v8.1.0, i3PCF only).
# usage: ENV=/path/to/env SRC=/path/to/sources CUDA_ARCH=80 bash build_gpu_env.sh
#   needs conda (or mamba), git, a CUDA 12 toolkit with nvcc, gcc; load the site modules first, e.g.
#   NERSC: module load conda cudatoolkit/12.9      CESGA FT3: module load cesga/system miniconda3 cuda/12.x (check)
# Then set SPHERICAL_ST_REPO=$SRC/spherical_st_des in the site env_gpu.sh and run the checks of GPU_ENVIRONMENT.md.
set -eo pipefail
ENV=${ENV:?set ENV (conda prefix of the new environment)}
SRC=${SRC:?set SRC (directory for the pinned source checkouts)}
CUDA_ARCH=${CUDA_ARCH:-80}                     # compute capability without the dot: 80 A100, 90 H100
export PYTHONNOUSERSITE=1 CC=${CC:-gcc} CXX=${CXX:-g++}
mkdir -p "$SRC"
clone() {  # url dir rev
    [ -d "$SRC/$2/.git" ] || git clone -q "$1" "$SRC/$2"
    git -C "$SRC/$2" fetch -q --all --tags
    git -C "$SRC/$2" checkout -q "$3"
    echo "$2 $(git -C "$SRC/$2" rev-parse HEAD)"
}
clone https://github.com/msyriac/ducc.git ducc_cuda 1e2e41e9
clone https://github.com/msyriac/pixell.git pixell_jax 08d4a4d
clone https://github.com/meganzyf/spherical_st_des.git spherical_st_des 4774821
clone https://github.com/D-Gebauer/PixPoint.git pixpoint v8.1.0
if [ ! -x "$ENV/bin/python" ]; then
    conda create -y -p "$ENV" -c conda-forge python=3.11 'numpy>=2,<2.4' scipy healpy h5py pyyaml astropy psutil \
        meson-python meson ninja cython numba
fi
PY=$ENV/bin/python
export PATH=$ENV/bin:$PATH PKG_CONFIG_PATH=$ENV/lib/pkgconfig:${PKG_CONFIG_PATH:-}
"$PY" -m pip install -q "jax[cuda12]" cupy-cuda12x nanobind scikit-build-core tqdm
"$PY" -m pip install --no-deps --no-build-isolation "$SRC/pixell_jax"
export DUCC0_USE_NANOBIND=1 DUCC0_USE_CUDA=1 DUCC0_CUDA_ARCH=$CUDA_ARCH CUDACXX=$(command -v nvcc)
export DUCC0_XLA_INCLUDE=$("$PY" -c "import jax.ffi; print(jax.ffi.include_dir())")
"$PY" -m pip install --no-deps --no-build-isolation "$SRC/ducc_cuda"
# PixPoint 8.1.0 declares python >= 3.12 but compiles and runs on 3.11; the i3PCF is validated end to end (GPU_ENVIRONMENT.md)
"$PY" -m pip install --no-deps --ignore-requires-python "$SRC/pixpoint"
"$PY" - <<'EOF'
import ducc0, pixell, jax, cupy, pixpoint
print('ducc0', ducc0.__version__, 'pixell', pixell.__version__, 'jax', jax.__version__, 'cupy', cupy.__version__,
      'pixpoint', pixpoint.__version__)
assert hasattr(ducc0.sht, 'sht_ffi_targets'), 'ducc0 built without the CUDA XLA handlers'
assert pixpoint.__version__ == '8.1.0'
print('BUILD_OK')
EOF
