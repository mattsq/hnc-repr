import numpy as np
import torch
from hnc_repr.tabular import corrupt, preprocess, split_indices, pretrain, functional_model


def test_partitions_disjoint():
    parts = split_indices(100, 0)
    assert sorted(np.concatenate(parts).tolist()) == list(range(100))
    assert [len(p) for p in parts] == [40,20,10,15,15]


def test_preprocessing_uses_pretraining_rows():
    x = np.array([[1.,np.nan,2.],[3.,np.nan,np.nan],[1000.,4.,10.]])
    z = preprocess(x,np.array([0,1]))
    assert z.shape == (3,3)  # two observed columns and a missing indicator
    torch.testing.assert_close(z[:2,0],torch.tensor([-1.,1.]))
    assert z[2,0] == 998
    assert torch.isfinite(z).all()


def test_corruption_and_functional_model():
    pool = torch.arange(24,dtype=torch.float32).reshape(8,3)
    x = pool[:4]
    xc, mask = corrupt(x,pool,.5,torch.Generator().manual_seed(2))
    torch.testing.assert_close(xc[~mask],x[~mask])
    for j in range(3):
        assert set(xc[:,j].tolist()).issubset(set(pool[:,j].tolist()))
    model = pretrain(pool,8,4,2,0,.3)
    theta,run = functional_model(model)
    for a,b in zip(model(x),run(theta,x)):
        torch.testing.assert_close(a,b)
