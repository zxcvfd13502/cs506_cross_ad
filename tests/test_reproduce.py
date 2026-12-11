"""Reproducibility checks that need no participant data: the README numbers follow from the
committed aggregate results, and the released model parameters load and predict."""
import numpy as np
import pandas as pd
import pytest

from crossad.final import predict as P
from crossad.final.tables import build

# README Table 1 / Table 2 (macro-F1, ROC AUC)
README_T1 = [(0.475, 0.493), (0.784, 0.849), (0.756, 0.860), (0.777, 0.862), (0.803, 0.883),
             (0.799, 0.893), (0.816, 0.913), (0.908, 0.970), (0.913, 0.937)]
README_T2 = [(0.908, 0.970), (0.784, 0.849), (0.728, 0.768), (0.777, 0.862), (0.869, 0.948),
             (0.840, 0.905), (0.873, 0.951), (0.800, 0.882), (0.799, 0.893), (0.816, 0.913),
             (0.814, 0.910)]


@pytest.fixture(scope="module")
def built():
    return build("results")


def test_tables_match_readme(built):
    t1, t2, *_ = built
    assert np.allclose(t1[["macro_f1", "roc_auc"]].round(3), README_T1)
    assert np.allclose(t2[["macro_f1", "roc_auc"]].round(3), README_T2)


def test_headline_numbers_match_readme(built):
    h = built[2]
    assert h["n_grid_configurations"] == 24
    c = h["selected_vs_mri"]
    assert round(c["diff"], 3) == 0.124 and np.allclose(np.round(c["ci95"], 3), [0.005, 0.255])
    assert round(h["selected_vs_brainlat_only"]["diff"], 3) == 0.068
    assert round(h["seven_marker_vs_its_mri"]["diff"], 3) == 0.075
    assert (h["errors_fixed_per_repeat"], h["errors_introduced_per_repeat"]) == (4.0, 0.9)
    assert (h["biomarkers_with_expected_direction"], h["biomarkers_matching_direction"],
            h["biomarkers_ci_excluding_zero"]) == (49, 45, 35)
    assert round(h["attribution_share_eeg"], 2) == 0.53
    assert round(h["pooled_d"]["vol_hippocampus"], 2) == -1.17


@pytest.fixture(scope="module")
def model():
    return P.load()


def test_released_model_reproduces_export(model):
    out = P.predict(P.synthetic_input(model), model)
    assert np.allclose(out["p_AD_selected"], model["check"]["p_AD_selected"], atol=1e-5)
    assert np.allclose(out["p_AD_seven_marker"], model["check"]["p_AD_seven_marker"], atol=1e-5)


def test_released_model_shapes(model):
    s = model["selected"]
    assert len(s["eeg_features"]) == 26 and len(s["mri_features"]) == 16
    assert np.shape(s["eeg_encoder"]["state_dict"]["net.3.weight"]) == (8, 16)
    assert len(s["fusion_head"]["coef"]) == 16          # 16 weights + 1 intercept
    assert model["training"]["paired_n"] == 25


def test_missing_values_and_unknown_site(model):
    df = P.synthetic_input(model, n=3)
    df.iloc[0, 3] = np.nan                               # imputed with the pool median
    p = P.predict(df, model)
    assert p[["p_AD_selected", "p_AD_seven_marker"]].notna().all().all()
    with pytest.raises(ValueError):
        P.predict(df.assign(site="XX"), model)
