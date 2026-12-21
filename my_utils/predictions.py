"""Article-one data, split, verified models and fixed potential-outcome tables."""
import hashlib
import json
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .split import split_data

SEED = 42
DATASETS = {"lenta": "2_lenta", "megafon": "3_megafon"}
LEARNERS = ("s_learner", "t_learner")
MODEL_SHA256 = {
    ("lenta", "s_learner"): "bfa2b8c6328375f50c25b3c5918613a71c113b35fa3ed9264f592bc420557779",
    ("lenta", "t_learner"): "7f652c5a3d879add76f7d4f743956a78b0ad571ff568286d44921273bce0417c",
    ("megafon", "s_learner"): "24f798fcb966715d047c7dc2bebbbb5ad42e31530b106467a090f680ff8f9b15",
    ("megafon", "t_learner"): "b277b5b540fff4f39caa61dbaa3c4e44d1f522814742d8a1f528c72f16523b3f",
}
# (group size, positive outcomes), in control/treatment order from source notebooks.
SPLIT_COUNTS = {
    "lenta": {"train": [(102682,10533),(309535,34088)],
              "validation": [(34227,3511),(103179,11363)], "test": [(34228,3511),(103178,11362)]},
    "megafon": {"train": [(179779,32252),(180221,41256)],
                "validation": [(59926,10751),(60074,13752)], "test": [(59927,10751),(60073,13752)]},
}
COLUMNS = ["sample_id", "dataset", "learner", "split", "target", "treatment", "p0", "p1"]


def load_data(dataset, data_home=None):
    from sklift.datasets import fetch_lenta, fetch_megafon
    fetch = {"lenta": fetch_lenta, "megafon": fetch_megafon}[dataset]
    data = fetch(data_home=data_home)
    df = data.data
    if not (df.index.is_unique and df.index.equals(data.target.index)
            and df.index.equals(data.treatment.index)):
        raise ValueError("Source indices differ")
    df["target"] = data.target
    treated = "test" if dataset == "lenta" else "treatment"
    df["treatment"] = data.treatment.map({"control": 0, treated: 1})
    if df.treatment.isna().any() or not df.target.isin([0, 1]).all():
        raise ValueError("Unrecognized assignment or outcome")
    if dataset == "lenta":
        for col in data.feature_names:
            df[col] = df[col].astype("float64" if df[col].dtype in ["int64", "float64"] else "str")
    return df


def article_splits(df):
    parts = split_data(df, SEED, use_val=True, proportions=[.6, .2, .2])
    return dict(zip(("train", "validation", "test"), (parts[0:3], parts[3:6], parts[6:9])))


def load_models(dataset, model_root="experiments_results", model_hashes=MODEL_SHA256):
    from sklift.models import SoloModel, TwoModels
    models = {}
    for learner, kind in zip(LEARNERS, (SoloModel, TwoModels)):
        path = Path(model_root) / DATASETS[dataset] / learner / "model.pkl"
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != model_hashes[dataset, learner]:
            raise ValueError(f"Unrecognized model bytes: {path}")
        model = pickle.loads(payload)
        if not isinstance(model, kind):
            raise TypeError(f"Wrong meta-learner in {path}")
        estimators = ([model.estimator] if kind is SoloModel else
                      [model.estimator_ctrl, model.estimator_trmnt])
        for estimator in estimators:
            np.testing.assert_array_equal(estimator.classes_, [0, 1])
        models[learner] = model
    return models


def predict_table(dataset, learner, model, splits):
    frames = []
    for split, (x, y, t) in splits.items():
        if not (x.index.equals(y.index) and x.index.equals(t.index) and x.index.is_unique):
            raise ValueError("Features, assignment and outcome indices differ")
        effect = model.predict(x)
        p0, p1 = model.ctrl_preds_.copy(), model.trmnt_preds_.copy()
        np.testing.assert_array_equal(effect, p1 - p0)
        positions = np.linspace(len(x)-1, 0, min(len(x), 9), dtype=int)
        model.predict(x.iloc[positions])
        np.testing.assert_allclose(model.ctrl_preds_, p0[positions], rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(model.trmnt_preds_, p1[positions], rtol=1e-13, atol=1e-15)
        frames.append(pd.DataFrame(dict(sample_id=x.index, dataset=dataset, learner=learner,
                                        split=split, target=y.to_numpy(), treatment=t.to_numpy(),
                                        p0=p0, p1=p1)))
    return pd.concat(frames, ignore_index=True)


def validate_table(table, dataset, learner):
    if not set(COLUMNS).issubset(table) or table[COLUMNS].isna().any().any():
        raise ValueError("Incomplete prediction schema")
    if not (table.dataset.eq(dataset).all() and table.learner.eq(learner).all()
            and table.sample_id.is_unique and table.target.isin([0,1]).all()
            and table.treatment.isin([0,1]).all()):
        raise ValueError("Invalid prediction identifiers, labels or assignment")
    if not all(table[col].between(0, 1).all() for col in ("p0", "p1")):
        raise ValueError("Invalid probabilities")
    if set(table.split) != set(SPLIT_COUNTS[dataset]):
        raise ValueError("Incorrect split labels")
    for split, expected in SPLIT_COUNTS[dataset].items():
        sample = table.loc[table.split == split]
        counts = sample.groupby("treatment").target.agg(["size", "sum"]).to_numpy()
        np.testing.assert_array_equal(counts, expected, err_msg=f"Article-one counts: {split}")
    np.testing.assert_array_equal(np.sort(table.sample_id), np.arange(len(table)))


def check_matched_samples(tables):
    cols = ["sample_id", "split", "target", "treatment"]
    first, second = (tables[key][cols].set_index("sample_id").sort_index() for key in LEARNERS)
    pd.testing.assert_frame_equal(first, second)


def cache_path(directory, dataset, learner):
    return Path(directory) / f"{dataset}_{learner}.parquet"


def attach_clusters(frame, path):
    """Attach externally known client IDs by original row ID, preserving row order."""
    mapping = pd.read_csv(path, usecols=["sample_id","client_id"]).set_index("sample_id")
    if not mapping.index.is_unique:
        raise ValueError("Duplicate sample_id in cluster map")
    clients = frame.sample_id.map(mapping.client_id)
    if clients.isna().any():
        raise ValueError("Missing client_id for a test observation")
    return frame.assign(client_id=clients)


def _row_digest(table):
    row_hashes = pd.util.hash_pandas_object(table[COLUMNS], index=False).to_numpy("uint64")
    return hashlib.sha256(row_hashes.astype("<u8", copy=False).tobytes()).hexdigest()


def save_predictions(directory, table, model_sha256):
    import pyarrow as pa
    import pyarrow.parquet as pq
    dataset, learner = table.loc[table.index[0], ["dataset", "learner"]]
    validate_table(table, dataset, learner)
    path = cache_path(directory, dataset, learner)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        arrow_table = pa.Table.from_pandas(table, preserve_index=False)
        metadata = dict(arrow_table.schema.metadata or {})
        metadata[b"uplift"] = json.dumps({
            "row_digest": _row_digest(table), "split_seed": SEED,
            "model_sha256": model_sha256}).encode("utf-8")
        pq.write_table(arrow_table.replace_schema_metadata(metadata), pending, write_page_checksum=True)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def read_predictions(directory, dataset, learner, model_sha256):
    import pyarrow.parquet as pq
    path = cache_path(directory, dataset, learner)
    arrow_table = pq.read_table(path, page_checksum_verification=True)
    meta = json.loads((arrow_table.schema.metadata or {}).get(b"uplift", b"{}"))
    table = arrow_table.to_pandas()
    if (meta.get("model_sha256") != model_sha256 or meta.get("split_seed") != SEED
            or _row_digest(table) != meta.get("row_digest")):
        raise ValueError(f"Prediction cache provenance or checksum mismatch: {path}")
    validate_table(table, dataset, learner)
    return table


def potential_outcomes(dataset, cache, data_home=None, use_cache=True,
                       model_root="experiments_results", model_hashes=MODEL_SHA256):
    """Return one aligned probability table per learner from cache or from models."""
    cached = use_cache and all(cache_path(cache, dataset, learner).is_file() for learner in LEARNERS)
    if cached:
        tables = {learner: read_predictions(cache, dataset, learner, model_hashes[dataset, learner])
                  for learner in LEARNERS}
    else:
        models = load_models(dataset, model_root, model_hashes)
        splits = article_splits(load_data(dataset, data_home))
        tables = {learner: predict_table(dataset, learner, model, splits)
                  for learner, model in models.items()}
    check_matched_samples(tables)
    if not cached:
        for learner, table in tables.items():
            save_predictions(cache, table, model_hashes[dataset, learner])
    return tables
