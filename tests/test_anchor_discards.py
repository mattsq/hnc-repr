import numpy as np

from hnc_repr import nonlinear_probes as nl
from hnc_repr.experiments import anchor_discards as ad


def test_nested_splits_classification_are_nested_and_disjoint():
    y = np.repeat(np.arange(4), 50)
    splits = ad.nested_splits(y, True, seed=0, repeats=3)
    assert len(splits) == 3
    for labelled, te in splits:
        assert len(labelled['l16']) == 16 and len(labelled['l64']) == 64
        assert set(labelled['l16']) <= set(labelled['l64']) <= set(labelled['full'])
        assert not set(labelled['full']) & set(te)
        assert set(y[labelled['l16']]) == set(range(4))


def test_nested_splits_regression():
    y = np.random.default_rng(0).normal(size=300)
    for labelled, te in ad.nested_splits(y, False, seed=1, repeats=2):
        assert len(labelled['full']) == 150 and len(te) == 150
        assert set(labelled['l16']) <= set(labelled['l64']) <= set(labelled['full'])


def _features(n=120, seed=0):
    rng = np.random.default_rng(seed)
    f = {'raw': rng.normal(size=(n, 5)).astype(np.float32),
         'rand': rng.normal(size=(n, 8)).astype(np.float32)}
    for a in ('x',):
        f[f'{a}__last'] = rng.normal(size=(n, 6)).astype(np.float32)
        f[f'{a}__first'] = rng.normal(size=(n, 7)).astype(np.float32)
        f[f'{a}__all'] = rng.normal(size=(n, 13)).astype(np.float32)
    return f


def test_feature_sets_names_and_kinds():
    sets = ad.feature_sets(_features(), ('x',))
    assert set(sets) == {'raw', 'rand', 'x', 'x:first', 'x:all', 'x+raw', 'x+first', 'x+rand'}
    assert sets['x+raw'][1] == 'pair' and sets['x'][1] == 'single'
    assert 'x:all' not in ad.feature_sets(_features(), ('x',), 'mlp')


def test_pair_probe_finds_discarded_signal():
    """A target carried by the raw block only: A+raw beats A under the anchor-centred readouts."""
    f = _features(200, 1)
    y = (f['raw'][:, 0] > 0).astype(int)
    sets = ad.feature_sets(f, ('x',))
    (labelled, te), = ad.nested_splits(y, True, 0, 1)
    for fam in ('linear', 'kernel'):
        a, _ = ad.probe_once(fam, *sets['x'], labelled['full'], te, y, True, 0, nl)
        ar, w = ad.probe_once(fam, *sets['x+raw'], labelled['full'], te, y, True, 0, nl)
        assert ar > a + 0.2 and w > 0
