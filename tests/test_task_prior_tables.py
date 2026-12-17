import json

import numpy as np

from hnc_repr.datasets import Table
from hnc_repr.experiments import task_prior_tables as tpt


def _table():
    rng = np.random.default_rng(0)
    num = rng.normal(size=(50, 4))
    cat = np.array([['a'], ['b']] * 25, dtype=object)
    return Table('t', 'regression', num, cat, rng.normal(size=50), ['c0', 'c1', 'c2', 'c3'], ['k'])


def test_split_table_removes_aux_columns():
    t = _table()
    inputs, held = tpt.split_table(t, ('c1', 'c3'))
    assert inputs.numeric_columns == ['c0', 'c2']
    np.testing.assert_array_equal(held, t.numeric[:, [1, 3]])
    np.testing.assert_array_equal(inputs.numeric, t.numeric[:, [0, 2]])
    assert t.numeric.shape[1] == 4  # original untouched


def test_aux_labels_and_generated_bank():
    rng = np.random.default_rng(1)
    held = np.abs(rng.normal(size=(100, 3)))
    held[3, 0] = np.nan
    rows = np.arange(60)
    a = tpt.aux_labels(held, ['x', 'capital_gain', 'z'], rows)
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a[rows].mean(0), 0, atol=1e-9)
    g = tpt.generated_bank(a, rows)
    assert g.shape == (100, 3 + 3 + 3 + 3)


def test_label_subsets_cover_both_classes():
    y = np.array([0] * 190 + [1] * 10)
    subs = tpt.label_subsets(y, True, 0)
    assert set(subs) == {'l16', 'l32', 'l64', 'l128', 'full'}
    for bn, ss in subs.items():
        if bn == 'full':
            continue
        assert len(ss) == tpt.RESPLITS
        assert all(len(np.unique(y[s])) == 2 for s in ss)


def test_run_unit_end_to_end(tmp_path, monkeypatch):
    """Fake features file -> run_unit -> analyze, with the aux column a nonlinear driver of y."""
    rng = np.random.default_rng(2)
    n = 1500
    raw = rng.normal(size=(n, 5))
    aux = np.stack([np.tanh(raw[:, 0] * raw[:, 1]), raw[:, 2] ** 2], 1)
    y = aux[:, 0] + 0.1 * rng.normal(size=n)
    order = rng.permutation(n)
    sizes = np.array([600, 300, 150, 225, 225])
    np.savez(tmp_path / 'toy_s0.npz', raw=raw, last=np.tanh(raw @ rng.normal(size=(5, 8))),
             taps=np.tanh(raw @ rng.normal(size=(5, 32))), aux=aux, y=y, parts=sizes, order=order)
    (tmp_path / 'toy_s0.json').write_text(json.dumps({'task': 'regression'}))
    monkeypatch.setattr(tpt, 'BUDGETS', (16, 64, None))
    monkeypatch.setattr(tpt, 'RESPLITS', 2)
    monkeypatch.setattr(tpt, 'TABLES', ('toy',))
    out = tmp_path / 'out'
    tpt.run_unit(('toy', 0, str(tmp_path), str(out)))
    res = json.loads((out / 'raw' / 'toy_s0.json').read_text())
    sc = res['scores']
    assert {'raw', 'pca', 'prior:gbm:cols', 'stack:anc:gen', 'noise', 'oracle'} <= set(sc)
    full = {m: sc[m]['full']['loo'][0]['r2'] for m in sc}
    assert full['oracle'] > 0.9
    assert full['aux:gbm:cols'] > full['raw'] + 0.2  # boosted aux predictions recover tanh(x0 x1)
    tpt.analyze(out)
    assert (out / 'tables.md').exists()
