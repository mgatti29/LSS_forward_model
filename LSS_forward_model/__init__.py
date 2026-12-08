"""LSS forward model.

Submodules are imported on first use (PEP 562), so a light module such as `summary_statistics` (numpy, scipy,
healpy only) can be used without the forward-model stack (CCL, CAMB, GLASS, BaryonForge, ...).
`import LSS_forward_model as L; L.maps` and `from LSS_forward_model import maps` work as before.
"""
import importlib

_SUBMODULES = ('cosmology', 'halos', 'lensing', 'maps', 'tsz', 'theory', 'PKDGRAV_and_postprocessing_utilities',
               'bfd_utils', 'coshirex', 'halo_ia', 'halo_inputs', 'source_clustering', 'summary_statistics', 'i3pcf',
               'summary_statistics_gpu')
__all__ = list(_SUBMODULES)


def __getattr__(name):
    if name in _SUBMODULES:
        module = importlib.import_module(f'{__name__}.{name}')
        globals()[name] = module
        return module
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    return sorted(set(globals()) | set(_SUBMODULES))
