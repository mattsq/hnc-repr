import json

import numpy as np
import pytest
import torch

from hnc_repr import datasets
from hnc_repr.datasets import (Table, available, decode_indices, encode, encode_indices,
                               get_splits, load_manifest, load_table)
from hnc_repr.tabular import split_indices


def test_index_encoding_round_trip():
    for a in (np.arange(10), np.array([0, 70000, 5])):
        np.testing.assert_array_equal(decode_indices(encode_indices(a)), a)


def test_benchmark_meets_brief():
    names = available()
    assert len(names) >= 6
    manifests = [load_manifest(n) for n in names]
    assert sum(bool(m['categorical_columns']) for m in manifests) >= 2
    assert sum(m['task'] == 'regression' for m in manifests) >= 2
    for m in manifests:
        assert len(m['sha256']) == 64 and m['licence']
        if m['source']['kind'] == 'github':
            assert len(m['source']['commit']) == 40
            assert m['source']['commit'] in m['source']['url']
        assert len(m['splits']) >= 5


def test_manifest_splits_match_split_indices():
    m = load_manifest('wine')
    for seed in (0, 3):
        for a, b in zip(get_splits('wine', seed, manifest=m), split_indices(m['rows'], seed)):
            np.testing.assert_array_equal(a, b)


def test_split_tampering_detected():
    m = load_manifest('wine')
    perm = decode_indices(m['splits']['0']['permutation'])
    perm[[0, 1]] = perm[[1, 0]]
    m['splits']['0']['permutation'] = encode_indices(perm)
    with pytest.raises(ValueError, match='checksum'):
        get_splits('wine', 0, manifest=m)


def test_sklearn_dataset_loads_with_checksum():
    t = load_table('wine')
    assert t.task == 'classification' and len(t) == 178 and t.numeric.shape == (178, 13)
    m = load_manifest('wine')
    m['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='sha256'):
        load_table('wine', manifest=m)


def test_github_source_checksum_verified(tmp_path):
    m = load_manifest('penguins')
    src = m['source']
    path = tmp_path / src['repo'].replace('/', '__') / src['commit'] / src['path']
    path.parent.mkdir(parents=True)
    path.write_bytes(b'species,island\nAdelie,Torgersen\n')
    with pytest.raises(ValueError, match='sha256 mismatch'):
        load_table('penguins', manifest=m, cache_dir=tmp_path)


def _cached(name):
    m = load_manifest(name)
    if m['source']['kind'] != 'github':
        return True
    src = m['source']
    path = datasets.CACHE_DIR / src['repo'].replace('/', '__') / src['commit'] / src['path']
    return path.exists()


@pytest.mark.parametrize('name', ['penguins', 'abalone'])
def test_mixed_type_tables(name):
    if not _cached(name):
        try:
            load_table(name)
        except OSError:
            pytest.skip('source not cached and network unavailable')
    t = load_table(name)
    assert t.categorical.shape[1] >= 1 and t.numeric.shape[1] >= 1
    parts = get_splits(name, 0)
    enc = encode(t, parts[0])
    assert torch.isfinite(enc.x).all()
    assert enc.x.shape[0] == len(t)
    assert enc.x.shape[1] == enc.n_numeric_features + sum(c - 1 for c in enc.cardinalities)


def test_encode_fits_categories_on_training_rows_only():
    numeric = np.array([[1.], [2.], [3.], [np.nan], [5.]])
    categorical = np.array([['a'], ['b'], [None], ['a'], ['z']], dtype=object)
    t = Table('toy', 'classification', numeric, categorical, np.array([0, 1, 0, 1, 0]), ['n'], ['c'])
    enc = encode(t, np.array([0, 1, 2]))
    assert enc.categories == [['__missing__', 'a', 'b']]
    assert enc.cardinalities == [4]
    # 'z' never appears in training rows, so it maps to code 0 and an all-zero one-hot.
    assert enc.codes[:, 0].tolist() == [2, 3, 1, 2, 0]
    onehot = enc.x[:, enc.n_numeric_features:]
    assert onehot.sum(1).tolist() == [1, 1, 1, 1, 0]
    # Numeric standardisation also uses training rows only (mean 2, std sqrt(2/3)).
    torch.testing.assert_close(enc.x[:3, 0], torch.tensor([-1.2247, 0., 1.2247]), atol=1e-4, rtol=0)
    rare = encode(t, np.array([0, 1, 2, 3]), min_count=2)
    assert rare.categories == [['a']]


def test_regression_target_and_log_transform():
    t = load_table('diabetes')
    assert t.task == 'regression' and t.y.dtype == float
    m = load_manifest('california-housing')
    assert m['target_transform'] == 'log' and m['task'] == 'regression'


def test_pilot_reproducible_from_manifest():
    from hnc_repr.experiments.run_benchmark import run_one
    cfg = dict(members=1, steps=2, pretrain_steps=20, width=16, embedding=4)
    a = run_one('wine', 0, 'residual', cfg)
    b = run_one('wine', 0, 'residual', cfg)
    assert a['scores'] == b['scores']
    assert a['member_metrics'] == b['member_metrics']
    assert set(a['scores']) >= {'raw', 'anchor', 'hnc_ensemble', 'independent_ensemble'}
    json.dumps(a)


def test_ridge_probe_regression():
    from hnc_repr.experiments.run_benchmark import ridge_probe
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 5))
    y = x @ np.arange(5.) + 0.1 * rng.normal(size=200)
    r2 = ridge_probe([x[:150]], [x[150:]], y[:150], y[150:], alpha=1e-3)
    assert r2 > 0.99
