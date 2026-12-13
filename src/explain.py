"""SHAP helpers shared by training and the app. Explanations are reported per ORIGINAL feature:
one-hot columns (e.g. deposit_type_Non Refund) are summed back into `deposit_type`."""
import numpy as np
import pandas as pd
import shap

from src.features import CATEGORICAL_INPUTS, ENGINEERED_CATEGORICAL

_CATS = sorted(CATEGORICAL_INPUTS + ENGINEERED_CATEGORICAL, key=len, reverse=True)


def original_name(transformed):
    name = transformed.split("__", 1)[-1]
    if transformed.startswith("cat__"):
        for c in _CATS:  # longest first so `has_company` is not matched as `has_kids` etc.
            if name.startswith(c + "_"):
                return c
    return name


def make_explainer(pipeline, background_raw):
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        return shap.TreeExplainer(model)
    bg = pipeline[:-1].transform(background_raw)
    return shap.LinearExplainer(model, bg)


def shap_by_feature(pipeline, explainer, X_raw):
    """Returns (DataFrame of SHAP values in log-odds per original feature, base value)."""
    Xt = pipeline[:-1].transform(X_raw)
    sv = explainer.shap_values(Xt)
    base = explainer.expected_value
    if isinstance(sv, list):          # older shap: one array per class
        sv = sv[1]
    if np.ndim(sv) == 3:              # (rows, features, classes)
        sv = sv[..., 1]
    if np.ndim(base) > 0:
        base = np.ravel(base)[-1]
    names = pipeline.named_steps["pre"].get_feature_names_out()
    df = pd.DataFrame(sv, columns=[original_name(n) for n in names])
    return df.T.groupby(level=0).sum().T, float(base)
