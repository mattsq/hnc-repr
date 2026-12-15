"""Mixed-type tabular benchmark: pinned sources, checksums and frozen split manifests.

Each dataset has a JSON manifest in ``data/manifests/<name>.json`` that pins its
source (a GitHub raw URL at a fixed commit, or a dataset bundled with
scikit-learn), the sha256 of the source bytes, the schema (numeric and
categorical columns, target, excluded columns), an optional row subsample and
the split permutation for each seed. Loading a dataset verifies every checksum,
so results can be reproduced from the manifest alone.

Categorical columns are encoded with categories fitted on the pretraining (SSL)
partition only: one-hot columns for the MLP encoder, plus integer codes
(0 = unseen or rare) for later embedding-based encoders.

Build or refresh manifests (needs network access to raw.githubusercontent.com):
    python -m hnc_repr.datasets build
Verify all manifests against their sources:
    python -m hnc_repr.datasets verify
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .tabular import preprocess, split_indices

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = ROOT / 'data' / 'manifests'
CACHE_DIR = Path(os.environ.get('HNC_DATA_CACHE', Path.home() / '.cache' / 'hnc-repr'))
SPLIT_FRACTIONS = (.4, .6, .7, .85)
PARTITIONS = ('pretrain', 'steer', 'source_holdout', 'probe_train', 'probe_test')
MISSING = '__missing__'


# --- Source specifications used to build manifests ---------------------------------

def _gh(repo, commit, path):
    return {'kind': 'github', 'repo': repo, 'commit': commit, 'path': path,
            'url': f'https://raw.githubusercontent.com/{repo}/{commit}/{path}'}


UCI_NOTE = ('Original data from the UCI Machine Learning Repository, licensed CC BY 4.0. '
            'The GitHub mirror (jbrownlee/Datasets) has no licence file of its own.')

SPECS = {
    'wine': dict(
        task='classification', target='target',
        source={'kind': 'sklearn', 'loader': 'load_wine'},
        licence='Bundled with scikit-learn (BSD-3-Clause); original UCI Wine data, CC BY 4.0.'),
    'digits': dict(
        task='classification', target='target',
        source={'kind': 'sklearn', 'loader': 'load_digits'},
        licence='Bundled with scikit-learn (BSD-3-Clause); original UCI Optical Recognition of '
                'Handwritten Digits data, CC BY 4.0.'),
    'diabetes': dict(
        task='regression', target='target',
        source={'kind': 'sklearn', 'loader': 'load_diabetes'},
        licence='Bundled with scikit-learn (BSD-3-Clause); Efron et al. (2004) diabetes data.'),
    'adult': dict(
        task='classification', target='income',
        source=_gh('jbrownlee/Datasets', 'd20fcb6402ae34e653d4513b00f39257bb37ed7f', 'adult-all.csv'),
        header=['age', 'workclass', 'fnlwgt', 'education', 'education_num', 'marital_status',
                'occupation', 'relationship', 'race', 'sex', 'capital_gain', 'capital_loss',
                'hours_per_week', 'native_country', 'income'],
        categorical=['workclass', 'education', 'marital_status', 'occupation', 'relationship',
                     'race', 'sex', 'native_country'],
        excluded=['fnlwgt'], na_values=['?'], max_rows=6000,
        licence='UCI Adult (Census Income). ' + UCI_NOTE),
    'abalone': dict(
        task='regression', target='rings',
        source=_gh('jbrownlee/Datasets', 'd20fcb6402ae34e653d4513b00f39257bb37ed7f', 'abalone.csv'),
        header=['sex', 'length', 'diameter', 'height', 'whole_weight', 'shucked_weight',
                'viscera_weight', 'shell_weight', 'rings'],
        categorical=['sex'], na_values=['?'],
        licence='UCI Abalone. ' + UCI_NOTE),
    'california-housing': dict(
        task='regression', target='median_house_value', target_transform='log',
        source=_gh('ageron/handson-ml2', '7b7e23e7267356f8355580877eff98c43cda1bd0',
                   'datasets/housing/housing.csv'),
        categorical=['ocean_proximity'], max_rows=6000,
        licence='California housing (Pace and Barry, 1997, StatLib), with the ocean_proximity '
                'column added by A. Geron; mirror repository licensed Apache-2.0.'),
    'penguins': dict(
        task='classification', target='species',
        source=_gh('allisonhorst/palmerpenguins', '8957207b78d6ccd1b4654a9dd9c9041b657478ab',
                   'inst/extdata/penguins.csv'),
        categorical=['island', 'sex'], na_values=['NA'],
        licence='palmerpenguins (Horst, Hill and Gorman, 2020), CC0 1.0.'),
    'diamonds': dict(
        task='regression', target='price', target_transform='log',
        source=_gh('mwaskom/seaborn-data', '71e2436a092d714350de0fc409ca8a8714e7e78f', 'diamonds.csv'),
        categorical=['cut', 'color', 'clarity'], max_rows=6000,
        licence='ggplot2 diamonds data (ggplot2 is MIT-licensed); seaborn-data mirror has no '
                'licence file.'),
}


# --- Small helpers ------------------------------------------------------------------

def sha256(data):
    return hashlib.sha256(data).hexdigest()


def encode_indices(a):
    """Compact base64 of little-endian unsigned ints (uint16 when they fit)."""
    a = np.asarray(a)
    dtype = '<u2' if a.size == 0 or a.max() < 2**16 else '<u4'
    return dtype[1:] + ':' + base64.b64encode(a.astype(dtype).tobytes()).decode('ascii')


def decode_indices(s):
    dtype, body = s.split(':', 1)
    return np.frombuffer(base64.b64decode(body), dtype='<' + dtype).astype(np.int64)


def _sklearn_arrays(loader):
    import sklearn.datasets
    bunch = getattr(sklearn.datasets, loader)()
    x = np.ascontiguousarray(bunch.data, dtype='<f8')
    y = np.ascontiguousarray(bunch.target, dtype='<f8')
    names = [str(n) for n in getattr(bunch, 'feature_names', range(x.shape[1]))]
    return x, y, names


def _sklearn_checksum(x, y):
    return sha256(x.tobytes() + y.tobytes())


def fetch(source, expected_sha256=None, cache_dir=None):
    """Return source bytes for a GitHub source, from cache or network, checksum-verified."""
    cache = Path(cache_dir or CACHE_DIR)
    path = cache / source['repo'].replace('/', '__') / source['commit'] / source['path']
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(source['url'], timeout=60) as r:
            data = r.read()
    if expected_sha256 is not None and sha256(data) != expected_sha256:
        raise ValueError(f"sha256 mismatch for {source['url']}: got {sha256(data)}, "
                         f"expected {expected_sha256}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def _read_csv(data, header=None, na_values=()):
    rows = list(csv.reader(io.StringIO(data.decode('utf-8-sig'))))
    rows = [r for r in rows if r]
    if header is None:
        header, rows = rows[0], rows[1:]
    if any(len(r) != len(header) for r in rows):
        raise ValueError('Ragged CSV rows')
    na = {v.strip().lower() for v in na_values} | {''}
    columns = {h: [None if v.strip().lower() in na else v.strip() for v in col]
               for h, col in zip(header, zip(*rows))}
    return list(header), columns


# --- Tables -------------------------------------------------------------------------

@dataclass
class Table:
    name: str
    task: str
    numeric: np.ndarray          # (n, p) float, NaN for missing
    categorical: np.ndarray      # (n, q) object, None for missing
    y: np.ndarray                # int labels or float targets
    numeric_columns: list
    categorical_columns: list
    classes: list = None

    def __len__(self):
        return len(self.y)


@dataclass
class Encoded:
    x: torch.Tensor              # standardised numeric + missing indicators + one-hot
    codes: np.ndarray            # (n, q) int, 0 = unseen/rare category
    cardinalities: list          # number of codes per categorical column, including 0
    categories: list             # fitted category values per column
    n_numeric_features: int


def _raw_table(name, manifest, data=None):
    """Full source table (before subsampling) from bytes or sklearn."""
    src = manifest['source']
    if src['kind'] == 'sklearn':
        x, y, names = _sklearn_arrays(src['loader'])
        if _sklearn_checksum(x, y) != manifest['sha256']:
            raise ValueError(f'sha256 mismatch for sklearn {src["loader"]}')
        return x.astype(float), np.empty((len(x), 0), dtype=object), y, names
    header, cols = _read_csv(data, manifest.get('header'), manifest.get('na_values', ()))
    target = manifest['target']
    keep = [h for h in header if h != target and h not in manifest['excluded_columns']]
    cat = manifest['categorical_columns']
    num = [h for h in keep if h not in cat]
    for c in num:
        bad = {v for v in cols[c] if v is not None and not _is_float(v)}
        if bad:
            raise ValueError(f'Non-numeric values in numeric column {c}: {sorted(bad)[:5]}')
    numeric = np.array([[np.nan if v is None else float(v) for v in cols[c]] for c in num],
                       dtype=float).T.reshape(len(cols[target]), len(num))
    categorical = np.array([cols[c] for c in cat], dtype=object).T.reshape(len(cols[target]), len(cat))
    return numeric, categorical, np.array(cols[target], dtype=object), num


def _is_float(v):
    try:
        float(v)
        return True
    except ValueError:
        return False


def manifest_path(name):
    return MANIFEST_DIR / f'{name}.json'


def load_manifest(name):
    path = manifest_path(name)
    if not path.exists():
        raise KeyError(f'No manifest for dataset {name!r}; available: {available()}')
    return json.loads(path.read_text())


def available():
    return sorted(p.stem for p in MANIFEST_DIR.glob('*.json'))


def load_table(name, *, manifest=None, cache_dir=None):
    """Load a dataset through its manifest, verifying source, subsample and target checksums."""
    m = manifest or load_manifest(name)
    data = None
    if m['source']['kind'] == 'github':
        data = fetch(m['source'], m['sha256'], cache_dir)
    numeric, categorical, y, num_names = _raw_table(name, m, data)
    if len(y) != m['source_rows']:
        raise ValueError(f'{name}: expected {m["source_rows"]} source rows, got {len(y)}')
    keep_y = np.array([v is not None for v in y]) if y.dtype == object else np.ones(len(y), bool)
    rows = np.flatnonzero(keep_y)
    if m.get('subsample'):
        sub = decode_indices(m['subsample']['row_ids'])
        if sha256(sub.astype('<u4').tobytes()) != m['subsample']['sha256']:
            raise ValueError(f'{name}: subsample checksum mismatch')
        rows = sub
    numeric, categorical, y = numeric[rows], categorical[rows], y[rows]
    if len(y) != m['rows']:
        raise ValueError(f'{name}: expected {m["rows"]} rows, got {len(y)}')
    classes = None
    if m['task'] == 'classification':
        classes = m['classes']
        lookup = {str(c): i for i, c in enumerate(classes)}
        y = np.array([lookup[_label(v)] for v in y], dtype=int)
    else:
        y = np.array([float(v) for v in y], dtype=float)
        if m.get('target_transform') == 'log':
            y = np.log(y)
    if sha256(np.ascontiguousarray(y, dtype='<f8').tobytes()) != m['target_sha256']:
        raise ValueError(f'{name}: target checksum mismatch')
    if num_names != m['numeric_columns']:
        raise ValueError(f'{name}: numeric columns differ from manifest')
    return Table(name, m['task'], numeric, categorical, y, num_names,
                 list(m['categorical_columns']), classes)


def _label(v):
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def get_splits(name, seed, *, manifest=None):
    """The five partitions (pretrain, steer, source holdout, probe train, probe test)."""
    m = manifest or load_manifest(name)
    entry = m['splits'].get(str(seed))
    if entry is None:
        raise KeyError(f'{name}: no frozen split for seed {seed}; frozen seeds: {list(m["splits"])}')
    perm = decode_indices(entry['permutation'])
    if sha256(perm.astype('<u4').tobytes()) != entry['sha256'] or len(perm) != m['rows']:
        raise ValueError(f'{name}: split checksum mismatch for seed {seed}')
    n = len(perm)
    a, b, c, d = (int(n * f) for f in m['split_fractions'])
    return perm[:a], perm[a:b], perm[b:c], perm[c:d], perm[d:]


def encode(table, train_idx, *, min_count=1):
    """Encode a table using statistics from ``train_idx`` (the SSL partition) only.

    Numeric columns go through ``tabular.preprocess`` (median imputation,
    standardisation, missing indicators). Each categorical column gets one-hot
    columns for categories seen at least ``min_count`` times in the training
    rows; missing values are their own category, and unseen or rare categories
    map to all zeros (integer code 0).
    """
    n = len(table)
    parts = []
    n_numeric = 0
    if table.numeric.shape[1]:
        num = preprocess(table.numeric, train_idx)
        parts.append(num)
        n_numeric = num.shape[1]
    codes = np.zeros((n, table.categorical.shape[1]), dtype=np.int64)
    cats, cards = [], []
    for j in range(table.categorical.shape[1]):
        col = np.array([MISSING if v is None else v for v in table.categorical[:, j]], dtype=object)
        values, counts = np.unique(col[train_idx].astype(str), return_counts=True)
        fitted = sorted(v for v, k in zip(values, counts) if k >= min_count)
        lookup = {v: i + 1 for i, v in enumerate(fitted)}
        codes[:, j] = [lookup.get(str(v), 0) for v in col]
        onehot = np.zeros((n, len(fitted)), dtype=np.float32)
        hit = codes[:, j] > 0
        onehot[np.flatnonzero(hit), codes[hit, j] - 1] = 1.
        parts.append(torch.from_numpy(onehot))
        cats.append(fitted)
        cards.append(len(fitted) + 1)
    if not parts:
        raise ValueError('Table has no feature columns')
    return Encoded(torch.cat(parts, dim=1), codes, cards, cats, n_numeric)


# --- Building manifests -------------------------------------------------------------

def build_manifest(name, *, seeds=range(5), cache_dir=None):
    spec = SPECS[name]
    src = spec['source']
    m = {'name': name, 'task': spec['task'], 'source': dict(src), 'licence': spec['licence'],
         'target': spec['target'], 'target_transform': spec.get('target_transform'),
         'excluded_columns': list(spec.get('excluded', [])),
         'categorical_columns': list(spec.get('categorical', [])),
         'na_values': list(spec.get('na_values', []))}
    if spec.get('header'):
        m['header'] = list(spec['header'])
    data = None
    if src['kind'] == 'sklearn':
        import sklearn
        x, y, _ = _sklearn_arrays(src['loader'])
        m['sha256'] = _sklearn_checksum(x, y)
        m['source']['sklearn_version_at_build'] = sklearn.__version__
    else:
        data = fetch(src, None, cache_dir)
        m['sha256'] = sha256(data)
        m['source']['bytes'] = len(data)
    numeric, categorical, y, num_names = _raw_table(name, m, data)
    m['numeric_columns'] = num_names
    m['source_rows'] = len(y)
    labelled = np.flatnonzero([v is not None for v in y]) if y.dtype == object else np.arange(len(y))
    rows = labelled
    if spec.get('max_rows') and len(labelled) > spec['max_rows']:
        rng = np.random.default_rng(20261215)
        rows = np.sort(rng.choice(labelled, spec['max_rows'], replace=False))
        m['subsample'] = {'size': len(rows), 'rng': 'numpy default_rng(20261215).choice without '
                          'replacement, sorted', 'row_ids': encode_indices(rows),
                          'sha256': sha256(rows.astype('<u4').tobytes())}
    elif len(labelled) < len(y):
        m['subsample'] = {'size': len(rows), 'rng': 'rows with missing target dropped',
                          'row_ids': encode_indices(rows),
                          'sha256': sha256(rows.astype('<u4').tobytes())}
    m['rows'] = len(rows)
    yy = y[rows]
    if spec['task'] == 'classification':
        labels = {_label(v) for v in yy}
        m['classes'] = sorted(labels, key=int) if all(v.isdigit() for v in labels) else sorted(labels)
    m['split_fractions'] = list(SPLIT_FRACTIONS)
    m['split_partitions'] = list(PARTITIONS)
    m['splits'] = {}
    for seed in seeds:
        parts = split_indices(len(rows), seed)
        perm = np.concatenate(parts)
        m['splits'][str(seed)] = {'generator': 'hnc_repr.tabular.split_indices(n, seed)',
                                  'permutation': encode_indices(perm),
                                  'sha256': sha256(perm.astype('<u4').tobytes())}
    # Checksum of the encoded (and transformed) target, then a round-trip load.
    yv = _encoded_target(m, yy)
    m['target_sha256'] = sha256(np.ascontiguousarray(yv, dtype='<f8').tobytes())
    load_table(name, manifest=m, cache_dir=cache_dir)  # round-trip check
    return m


def _encoded_target(m, y):
    if m['task'] == 'classification':
        lookup = {c: i for i, c in enumerate(m['classes'])}
        return np.array([lookup[_label(v)] for v in y], dtype=int)
    y = np.array([float(v) for v in y], dtype=float)
    return np.log(y) if m.get('target_transform') == 'log' else y


def summary(name):
    m = load_manifest(name)
    t = load_table(name, manifest=m)
    return {'dataset': name, 'task': m['task'], 'rows': m['rows'], 'source_rows': m['source_rows'],
            'numeric': len(m['numeric_columns']), 'categorical': len(m['categorical_columns']),
            'classes': len(m.get('classes') or []) or None,
            'missing_cells': int(np.isnan(t.numeric).sum() + (t.categorical == None).sum()),  # noqa: E711
            'source': m['source'].get('url', 'sklearn.datasets.' + m['source'].get('loader', '')),
            'licence': m['licence']}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['build', 'verify', 'list'])
    p.add_argument('names', nargs='*')
    p.add_argument('--seeds', type=int, default=5)
    args = p.parse_args()
    names = args.names or (sorted(SPECS) if args.command == 'build' else available())
    for name in names:
        if args.command == 'build':
            m = build_manifest(name, seeds=range(args.seeds))
            MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
            manifest_path(name).write_text(json.dumps(m, indent=1) + '\n')
            print(f'built {name}: {m["rows"]} rows')
        elif args.command == 'verify':
            m = load_manifest(name)
            load_table(name, manifest=m)
            for s in m['splits']:
                get_splits(name, int(s), manifest=m)
            print(f'ok {name}')
        else:
            print(json.dumps(summary(name)))


if __name__ == '__main__':
    main()
