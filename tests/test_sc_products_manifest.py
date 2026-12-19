"""The staging manifest of the SC products (config/large_inputs.json sc_products) lists exactly the files the production
SC prescription reads (config/sc_priors.json sc_removal, config/decade_fd_mask.json masks), with the same sha256, and
the Hypatia environment points DES_DECADE_SC_PRODUCTS at the staging directory of the manifest."""
import json
import re
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]/'Projects'/'des_decade_run'


def load(name):
    return json.loads((RUN/'config'/name).read_text())


def test_sc_products_manifest_matches_configs():
    manifest = load('large_inputs.json')['sc_products']
    sc, fd = load('sc_priors.json'), load('decade_fd_mask.json')
    used = {v['file']: v['sha256'] for v in sc['sc_removal'].values()}
    used.update({f: fd['sha256'][s] for s, f in fd['masks'].items()})
    assert {k: v['sha256'] for k, v in manifest['files'].items()} == used
    assert manifest['env'] == sc['products_dir']['env'] == fd['products_dir']['env']
    assert manifest['source_dir'] == sc['products_dir']['default'] == fd['products_dir']['default']
    env = (RUN/'hypatia'/'env.sh').read_text()
    m = re.search(r'DES_DECADE_SC_PRODUCTS=\$\{DES_DECADE_SC_PRODUCTS:-([^}]+)\}', env)
    assert m and m.group(1) == manifest['hypatia_dir']


def test_sc_products_on_disk():
    """Sizes (and, where the NERSC source directory is readable, sha256) of the source files."""
    import hashlib
    import pytest
    manifest = load('large_inputs.json')['sc_products']
    src = Path(manifest['source_dir'])
    if not src.is_dir():
        pytest.skip(f'{src} not readable here')
    for name, spec in manifest['files'].items():
        f = src/name
        assert f.stat().st_size == spec['size'], name
        h = hashlib.sha256()
        with open(f, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b''):
                h.update(chunk)
        assert h.hexdigest() == spec['sha256'], name
