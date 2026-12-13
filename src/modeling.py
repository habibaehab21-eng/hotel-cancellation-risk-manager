"""Pipeline and metric helpers shared by src/train.py and the notebook (importing this runs nothing)."""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import CATEGORICAL_INPUTS, ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, NUMERIC_INPUTS, add_features

RS = 42
VAL_START, TEST_START = "2017-01-01", "2017-05-01"


# ---------------------------------------------------------------- pipelines
def make_pipeline(model, num=None, cat=None):
    num = num if num is not None else list(NUMERIC_INPUTS) + ENGINEERED_NUMERIC
    cat = cat if cat is not None else CATEGORICAL_INPUTS + ENGINEERED_CATEGORICAL
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False), cat),
    ], verbose_feature_names_out=True)
    return Pipeline([("fe", FunctionTransformer(add_features)), ("pre", pre), ("model", model)])


def base_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=3000),
        "RandomForest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RS),
        "LightGBM": LGBMClassifier(random_state=RS, verbose=-1, n_jobs=-1),
    }


def complexity(pipe):
    m = pipe.named_steps["model"]
    if isinstance(m, LogisticRegression):
        return f"{m.coef_.size} coefficients"
    if isinstance(m, RandomForestClassifier):
        return f"{sum(t.tree_.node_count for t in m.estimators_):,} nodes / {len(m.estimators_)} trees"
    if isinstance(m, LGBMClassifier):
        d = m.booster_.dump_model()["tree_info"]
        return f"{sum(t['num_leaves'] for t in d):,} leaves / {len(d)} trees"
    return "-"


def scores(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat), "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p), "ece": ece(y, p)}


def ece(y, p, bins=10):
    """Expected calibration error: average |predicted - observed| over probability bins."""
    y, p = np.asarray(y), np.asarray(p)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def psi(expected, actual, bins=10):
    """Population stability index; > 0.2 is usually treated as significant drift."""
    q = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    q[0], q[-1] = -np.inf, np.inf
    e = np.histogram(expected, q)[0] / len(expected) + 1e-6
    a = np.histogram(actual, q)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))
