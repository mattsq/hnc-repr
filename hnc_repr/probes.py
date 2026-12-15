"""Train-only block normalisation and regularised linear evaluation."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def probe(train_blocks, test_blocks, y_train, y_test, *, c=1., dimension=None, seed=0):
    xs, ts = [], []
    for a,b in zip(train_blocks, test_blocks, strict=True):
        scaler = StandardScaler().fit(a)
        xs.append(scaler.transform(a) / np.sqrt(a.shape[1]))
        ts.append(scaler.transform(b) / np.sqrt(a.shape[1]))
    x, t = np.concatenate(xs, axis=1), np.concatenate(ts, axis=1)
    if dimension is not None and dimension < x.shape[1]:
        pca = PCA(n_components=min(dimension, x.shape[0]-1), random_state=seed).fit(x)
        x,t = pca.transform(x),pca.transform(t)
    model = LogisticRegression(C=c, max_iter=2000, random_state=seed).fit(x,y_train)
    return float(accuracy_score(y_test, model.predict(t)))
