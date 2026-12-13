"""Run from the project root after training:  python -m pytest tests"""
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.features import RAW_INPUTS, validate


def test_validator_rejects_bad_input():
    schema = joblib.load("models/cancellation_model.joblib")["schema"]
    good = pd.read_csv("reports/test_scored.csv").head(3)[RAW_INPUTS]
    assert validate(good, schema) == []
    bad = good.copy()
    bad.loc[0, "lead_time"] = -5
    bad.loc[1, "hotel"] = "Moon Hotel"
    msgs = " ".join(validate(bad, schema))
    assert "lead_time" in msgs and "Moon Hotel" in msgs
    assert "Missing required" in validate(good.drop(columns="adr"), schema)[0]


def test_pages_render_without_exceptions():
    for page in ["predict", "dashboard", "model_card", "batch"]:
        at = AppTest.from_file("../streamlit_app.py", default_timeout=120)
        at.switch_page(f"app_pages/{page}.py").run()
        assert not at.exception, (page, at.exception)


def test_predict_form_scores_a_booking():
    at = AppTest.from_file("../streamlit_app.py", default_timeout=120).run()
    at.button[0].click().run()  # submit the form with its defaults
    assert not at.exception
    assert any(m.label == "Cancel risk" for m in at.metric)
