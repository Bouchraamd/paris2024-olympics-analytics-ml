"""Unit and integration tests for Milestone 3B NOC x Sport ML pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from src.data_loader import (
    load_athletes,
    load_events,
    load_nocs,
    load_preliminary_schedules,
    load_raw_table,
)
from src.ml.config import (
    ABLATION_EXTRA_FEATURE,
    ABLATION_FEATURES,
    PRIMARY_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.ml.evaluate import build_linear_preprocessor, run_grouped_cv
from src.ml.features import (
    assert_group_isolation,
    assert_no_leakage_columns,
    build_noc_sport_dataset,
    make_country_grouped_holdout,
    prepare_features,
    validate_participating_delegations,
)
from src.ml.predict import load_model_bundle, predict_with_explanation
from src.ml.train import train_and_evaluate


def test_target_construction_and_delegation_validation() -> None:
    df = build_noc_sport_dataset(validate=True)
    summary = validate_participating_delegations(df)

    assert summary.n_rows == 2059
    assert summary.n_nocs == 206
    assert summary.n_disciplines == 45
    assert summary.n_positive == 490
    assert summary.n_negative == 1569
    assert summary.total_medals_covered == 1044
    assert summary.alternate_only_delegations == 0
    assert summary.unmatched_medal_delegations == 0

    # INA Badminton Women's Singles Bronze from medals.csv must make (INA, Badminton) positive
    ina_bad = df[(df["country_code"] == "INA") & (df["discipline"] == "Badminton")]
    assert len(ina_bad) == 1
    assert int(ina_bad[TARGET_COLUMN].iloc[0]) == 1
    assert int(ina_bad["n_medals"].iloc[0]) == 1


def test_feature_exclusions_and_leakage_guards() -> None:
    df = build_noc_sport_dataset(validate=False)
    X_primary, y_primary = prepare_features(df, PRIMARY_FEATURES, allow_ablation=False)
    assert list(X_primary.columns) == PRIMARY_FEATURES
    assert not X_primary.isna().any().any()
    assert len(y_primary) == 2059

    # Excluded identifier, ablation, and outcome columns must be rejected
    for forbidden in ("country_code", "n_medals", "won_medal", "height_cm", "current", ABLATION_EXTRA_FEATURE):
        with pytest.raises(ValueError):
            assert_no_leakage_columns([*PRIMARY_FEATURES, forbidden], allow_ablation=False)

    # Ablation feature is permitted only when explicitly requested
    X_abl, _ = prepare_features(df, ABLATION_FEATURES, allow_ablation=True)
    assert ABLATION_EXTRA_FEATURE in X_abl.columns


def test_country_and_discipline_split_isolation() -> None:
    df = build_noc_sport_dataset(validate=False)
    train_df, holdout_df = make_country_grouped_holdout(df, n_splits=5, random_state=RANDOM_STATE)
    assert_group_isolation(train_df, holdout_df, group_col="country_code")
    assert len(train_df) + len(holdout_df) == 2059

    sgkf_country = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for tr_idx, va_idx in sgkf_country.split(train_df, train_df[TARGET_COLUMN], groups=train_df["country_code"]):
        assert_group_isolation(train_df.iloc[tr_idx], train_df.iloc[va_idx], group_col="country_code")

    sgkf_disc = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for tr_idx, va_idx in sgkf_disc.split(df, df[TARGET_COLUMN], groups=df["discipline"]):
        assert_group_isolation(df.iloc[tr_idx], df.iloc[va_idx], group_col="discipline")


def test_offline_training_and_inference_workflow(tmp_path: Path) -> None:
    bundle_path = tmp_path / "noc_sport_model.joblib"
    report_path = tmp_path / "ml_evaluation_report.json"
    dataset_path = tmp_path / "noc_sport_dataset.parquet"

    report = train_and_evaluate(
        offline=True,
        save_artifacts=True,
        bundle_path=bundle_path,
        report_path=report_path,
        dataset_path=dataset_path,
    )
    assert report["wandb_mode"] == "disabled"
    assert bundle_path.exists()
    assert report_path.exists()
    assert dataset_path.exists()

    # Models must outperform Dummy baseline on holdout PR-AUC & Brier score
    ho = report["holdout_evaluation"]["models"]
    dummy_pr = ho["dummy_prior"]["metrics_at_cv_threshold"]["pr_auc"]
    dummy_brier = ho["dummy_prior"]["metrics_at_cv_threshold"]["brier_score"]
    for m_name in ("logistic_regression", "hist_gradient_boosting"):
        assert ho[m_name]["metrics_at_cv_threshold"]["pr_auc"] > dummy_pr
        assert ho[m_name]["metrics_at_cv_threshold"]["brier_score"] < dummy_brier

    # Inference works for both LogisticRegression and HistGradientBoosting (TreeSHAP)
    sample_inputs = {
        "discipline": "Athletics",
        "continent": "North America",
        "is_host": 0,
        "n_athletes": 60,
        "noc_total_athletes": 450,
        "noc_n_sports": 40,
        "pct_female": 0.5,
        "mean_age": 25.5,
        "std_age": 4.0,
    }
    res_lr = predict_with_explanation(
        sample_inputs, bundle_path=bundle_path, model_choice="logistic_regression", auto_train_if_missing=False
    )
    res_hgb = predict_with_explanation(
        sample_inputs, bundle_path=bundle_path, model_choice="hist_gradient_boosting", auto_train_if_missing=False
    )
    assert 0.0 <= res_lr.probability <= 1.0
    assert 0.0 <= res_hgb.probability <= 1.0
    assert set(res_lr.explanation.keys()) == set(PRIMARY_FEATURES)
    assert set(res_hgb.explanation.keys()) == set(PRIMARY_FEATURES)

    # Leakage columns must be rejected at inference time too
    with pytest.raises(ValueError):
        predict_with_explanation(
            {**sample_inputs, "country_code": "USA"},
            bundle_path=bundle_path,
            auto_train_if_missing=False,
        )


def test_ablation_and_stress_cv_surfaces_expected_keys() -> None:
    df = build_noc_sport_dataset(validate=False)
    stress = run_grouped_cv(
        df,
        feature_cols=PRIMARY_FEATURES,
        group_col="discipline",
        n_splits=5,
        allow_ablation=False,
        model_names=("dummy_prior", "logistic_regression"),
    )
    assert len(stress["fold_audit"]) == 5
    assert stress["models"]["logistic_regression"]["fold_summary"]["pr_auc"]["mean"] > 0.25


def test_cleaning_immutability_brackets_and_preliminary_aliases() -> None:
    raw_ath = load_raw_table("athletes")
    clean_ath = load_athletes(include_alternates=True)
    events_df = load_events()
    prelim_raw = load_raw_table("schedules_preliminary")
    prelim_clean = load_preliminary_schedules(deduplicate=True)

    # Raw immutability preserved
    assert len(raw_ath) == 11113
    assert int((raw_ath["height"] == 0.0).sum()) == 6032
    assert raw_ath["disciplines"].astype(str).str.contains(r"\[Athletics\]").any()

    # Bracketed sports parsed cleanly into canonical 45 sports
    assert clean_ath["primary_sport"].nunique() == 45
    assert set(clean_ath["primary_sport"].unique()) == set(events_df["sport"].unique())

    # Preliminary schedule whitespace & sport aliases aligned with events.sport
    assert len(prelim_raw) == 2298
    assert set(prelim_clean["sport_clean"].unique()).issubset(set(events_df["sport"].unique()))


def test_identifier_integrity_officials_and_historical_teams() -> None:
    nocs_all = set(load_nocs(represented_only=False)["code"].astype(str))
    nocs_rep = set(load_nocs(represented_only=True)["code"].astype(str))
    officials = load_raw_table("technical_officials")
    teams = load_raw_table("teams")

    assert int(officials["organisation_code"].isin(nocs_all).sum()) == 547
    assert int((~officials["organisation_code"].isin(nocs_all)).sum()) == 474
    assert teams["country_code"].isin(nocs_all).all()
    hist_teams = teams[~teams["country_code"].isin(nocs_rep)]
    assert len(hist_teams) == 12
    assert not hist_teams["current"].any()


def test_preprocessing_fit_isolation_from_holdout_outliers() -> None:
    df = build_noc_sport_dataset(validate=False)
    train_df, holdout_df = make_country_grouped_holdout(df, n_splits=5, random_state=RANDOM_STATE)
    X_train, _ = prepare_features(train_df, PRIMARY_FEATURES, allow_ablation=False)
    X_holdout, _ = prepare_features(holdout_df, PRIMARY_FEATURES, allow_ablation=False)

    # Inject extreme values into holdout copy; preprocessor fit on train_df must be identical
    X_holdout_extreme = X_holdout.copy()
    X_holdout_extreme["mean_age"] = 9999.0

    prep1 = build_linear_preprocessor(PRIMARY_FEATURES).fit(X_train)
    prep2 = build_linear_preprocessor(PRIMARY_FEATURES).fit(X_train)
    scale1 = prep1.named_transformers_["other_num"].named_steps["scale"].mean_
    scale2 = prep2.named_transformers_["other_num"].named_steps["scale"].mean_
    assert np.allclose(scale1, scale2)
    # Transforming extreme holdout does not alter fitted training scaler statistics
    _ = prep1.transform(X_holdout_extreme)
    assert np.allclose(prep1.named_transformers_["other_num"].named_steps["scale"].mean_, scale1)


def test_inference_schema_missing_unseen_and_invalid_inputs() -> None:
    bundle, _ = load_model_bundle(auto_train_if_missing=True)
    serving_model = bundle["selected_model"]
    assert list(serving_model.feature_names_in_) == PRIMARY_FEATURES

    # Missing values & unseen categories are handled cleanly inside the fitted pipeline
    res_partial = predict_with_explanation(
        {
            "discipline": None,
            "continent": "UnknownRegion",
            "is_host": 0,
            "n_athletes": None,
            "noc_total_athletes": 50,
            "noc_n_sports": 10,
            "pct_female": np.nan,
            "mean_age": 26.0,
            "std_age": 2.0,
        }
    )
    assert 0.0 <= res_partial.probability <= 1.0
    assert set(res_partial.explanation.keys()) == set(PRIMARY_FEATURES)

    valid_base = {
        "discipline": "Swimming",
        "continent": "Europe",
        "is_host": 0,
        "n_athletes": 10,
        "noc_total_athletes": 50,
        "noc_n_sports": 10,
        "pct_female": 0.5,
        "mean_age": 24.0,
        "std_age": 3.0,
    }
    bad_cases = [
        {**valid_base, "n_athletes": 0},
        {**valid_base, "n_athletes": 60, "noc_total_athletes": 50},
        {**valid_base, "pct_female": 1.2},
        {**valid_base, "std_age": -1.0},
        {**valid_base, "mean_age": "not-a-number"},
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            predict_with_explanation(bad, auto_train_if_missing=False)


def test_ml_age_matches_olympics_reference_date() -> None:
    athletes = load_athletes(include_alternates=False)
    df = build_noc_sport_dataset(validate=False)

    # Single-athlete delegation should match load_athletes()['age'] at 2024-07-26
    single_row = df[df["n_athletes"] == 1].iloc[0]
    noc, disc = single_row["country_code"], single_row["discipline"]
    matched = athletes[
        (athletes["country_code"] == noc)
        & (athletes["disciplines_list"].apply(lambda lst: disc in [x.strip("[] ") for x in lst]))
    ]
    assert len(matched) == 1
    assert np.isclose(single_row["mean_age"], float(matched["age"].iloc[0]), atol=1e-6)
    assert float(single_row["std_age"]) == 0.0


def test_train_links_dataset_and_selected_model_to_wandb_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wandb.sdk.lib.noop_run import NoopRun

    linked_targets: list[str] = []
    orig_link = NoopRun.link_artifact

    def _spy_link(self, artifact, target_path: str, aliases=None):
        linked_targets.append(target_path)
        return orig_link(self, artifact, target_path, aliases=aliases)

    monkeypatch.setattr(NoopRun, "link_artifact", _spy_link)

    train_and_evaluate(
        offline=True,
        save_artifacts=True,
        bundle_path=tmp_path / "noc_sport_model.joblib",
        report_path=tmp_path / "ml_evaluation_report.json",
        dataset_path=tmp_path / "noc_sport_dataset.parquet",
    )

    assert "wandb-registry-dataset/paris2024-noc-sport-dataset" in linked_targets
    assert "wandb-registry-model/paris2024-noc-sport-model" in linked_targets
    assert len(linked_targets) == 2


def test_regression_target_integrity_and_group_isolation() -> None:
    from src.ml.regression import REGRESSION_MODELS, evaluate_regression_holdout, run_grouped_regression_cv

    df = build_noc_sport_dataset(validate=True)
    assert int(df["n_medals"].sum()) == 1044
    assert (df["won_medal"] == (df["n_medals"] >= 1).astype(int)).all()

    train_df, holdout_df = make_country_grouped_holdout(df, n_splits=5, holdout_fold=0)
    assert set(train_df["country_code"]).isdisjoint(set(holdout_df["country_code"]))

    cv_res = run_grouped_regression_cv(train_df, n_splits=5)
    assert set(cv_res["models"].keys()) == set(REGRESSION_MODELS)
    ho_res = evaluate_regression_holdout(train_df, holdout_df)
    assert ho_res["n_train_groups"] + ho_res["n_holdout_groups"] == 206


def test_regression_training_metrics_selection_and_non_negative_predictions(
    tmp_path: Path,
) -> None:
    from src.ml.regression import (
        predict_expected_medals,
        select_best_regressor,
        train_and_evaluate_regression,
    )

    bundle_path = tmp_path / "noc_sport_regressor.joblib"
    report_path = tmp_path / "ml_regression_report.json"
    report = train_and_evaluate_regression(
        offline=True,
        save_artifacts=True,
        bundle_path=bundle_path,
        report_path=report_path,
    )

    assert report["wandb_mode"] == "disabled"
    assert bundle_path.exists()
    assert report_path.exists()
    assert report["selected_model_name"] == select_best_regressor(report["primary_cv"])

    cv_models = report["primary_cv"]["models"]
    selected = report["selected_model_name"]
    assert (
        cv_models[selected]["fold_summary"]["poisson_deviance"]["mean"]
        < cv_models["dummy_mean"]["fold_summary"]["poisson_deviance"]["mean"]
    )
    assert (
        cv_models[selected]["fold_summary"]["mae"]["mean"]
        < cv_models["dummy_mean"]["fold_summary"]["mae"]["mean"]
    )

    pred_ok = predict_expected_medals(
        {
            "discipline": "Swimming",
            "continent": "Europe",
            "is_host": 1,
            "n_athletes": 25,
            "noc_total_athletes": 300,
            "noc_n_sports": 35,
            "pct_female": 0.5,
            "mean_age": 24.0,
            "std_age": 3.0,
        },
        bundle_path=bundle_path,
        auto_train_if_missing=False,
    )
    assert pred_ok.expected_medals >= 0.0
    assert set(pred_ok.explanation.keys()) == set(PRIMARY_FEATURES)

    pred_hurdle = predict_expected_medals(
        {
            "discipline": "Swimming",
            "continent": "Europe",
            "is_host": 1,
            "n_athletes": 25,
            "noc_total_athletes": 300,
            "noc_n_sports": 35,
            "pct_female": 0.5,
            "mean_age": 24.0,
            "std_age": 3.0,
        },
        model_name="hurdle_poisson",
        bundle_path=bundle_path,
        auto_train_if_missing=False,
    )
    assert pred_hurdle.expected_medals >= 0.0
    assert set(pred_hurdle.explanation.keys()) == set(PRIMARY_FEATURES)

    # Saved HurdlePoissonRegressor must pickle under src.ml.regression (never __main__)
    from src.ml.regression import load_regression_bundle

    saved_reg_bundle, _ = load_regression_bundle(auto_train_if_missing=False)
    assert type(saved_reg_bundle["serving_models"]["hurdle_poisson"]).__module__ == "src.ml.regression"

    pred_partial = predict_expected_medals(
        {
            "discipline": None,
            "continent": "UnknownRegion",
            "is_host": 0,
            "n_athletes": None,
            "noc_total_athletes": 20,
            "noc_n_sports": 5,
            "pct_female": np.nan,
            "mean_age": 25.0,
            "std_age": 0.0,
        },
        bundle_path=bundle_path,
        auto_train_if_missing=False,
    )
    assert pred_partial.expected_medals >= 0.0


def test_ml_tab_regression_integration_and_ui_tables() -> None:
    import gradio as gr
    from src.ml.regression import REGRESSION_MODELS, predict_expected_medals
    from src.tabs import ml_tab

    ctx = ml_tab._load_ui_context()
    assert ctx["selected_model_name"] == "logistic_regression"
    assert ctx["reg_selected_model"] == "hist_gradient_boosting_poisson"

    reg_tbl = ml_tab._build_regression_table(ctx["reg_report"])
    assert len(reg_tbl) == len(REGRESSION_MODELS)
    assert set(reg_tbl["Model"]) == set(REGRESSION_MODELS)

    payload = {
        "discipline": "Swimming",
        "continent": "Europe",
        "is_host": 1,
        "n_athletes": 25,
        "noc_total_athletes": 300,
        "noc_n_sports": 35,
        "pct_female": 0.5,
        "mean_age": 24.0,
        "std_age": 3.0,
    }
    cls_res = predict_with_explanation(payload)
    reg_res = predict_expected_medals(payload)
    assert cls_res.model_name == "logistic_regression"
    summary_html = ml_tab.format_prediction_summary_html(cls_res, reg_res)
    assert "Chance of winning at least one medal:" in summary_html
    assert "Estimated medals: <strong>about " in summary_html
    assert f"{reg_res.expected_medals:.2f}</strong> medals on average" in summary_html
    assert "not a guaranteed tally" in summary_html
    assert "whether the delegation wins at least one medal" in summary_html

    # Display rounding rule: half-up to nearest integer while retaining precise fractional output
    assert ml_tab.round_expected_medals_half_up(0.49) == 0
    assert ml_tab.round_expected_medals_half_up(0.5) == 1
    assert ml_tab.round_expected_medals_half_up(1.5) == 2
    assert ml_tab.round_expected_medals_half_up(2.4) == 2
    assert ml_tab.round_expected_medals_half_up(2.5) == 3
    assert ml_tab.round_expected_medals_half_up(2.6) == 3

    from src.ml.regression import RegressionPredictionResult

    synthetic_reg = RegressionPredictionResult(
        expected_medals=2.4,
        model_name="hist_gradient_boosting_poisson",
        model_source="saved_bundle",
    )
    synthetic_html = ml_tab.format_prediction_summary_html(cls_res, synthetic_reg)
    assert "Estimated medals: <strong>about 2</strong>" in synthetic_html
    assert "Model estimate: <strong>2.40</strong> medals on average." in synthetic_html
    assert "precise 2.40 model output" in synthetic_html
    assert "class='prediction-medal-badge' aria-hidden='true'" in synthetic_html
    assert 'aria-hidden="true"' in synthetic_html

    # Neutral medal animation is identical regardless of high vs. low probability
    low_payload = {
        **payload,
        "is_host": 0,
        "n_athletes": 1,
        "noc_total_athletes": 2,
        "noc_n_sports": 1,
    }
    low_cls = predict_with_explanation(low_payload)
    low_reg = predict_expected_medals(low_payload)
    low_html = ml_tab.format_prediction_summary_html(low_cls, low_reg, render_seq=2)
    assert "class='prediction-medal-badge' aria-hidden='true'" in low_html
    assert 'data-prediction-seq="2"' in low_html

    from app import STITCH_CSS

    assert "@keyframes medalSettle" in STITCH_CSS
    assert ".prediction-medal-badge" in STITCH_CSS
    assert "prefers-reduced-motion: reduce" in STITCH_CSS

    with gr.Blocks() as blk:
        ml_tab.build(sport_choices=["Swimming", "Athletics"], noc_choices=["FRA", "USA"])
    labels = [getattr(c, "label", None) for c in blk.blocks.values()]
    assert "Chance of winning at least one medal" in labels
    assert "Estimated medal count" in labels
    assert "Classifier for Probability Estimate (Technical Comparison)" in labels
    assert "Events in This Sport (Pre-Games)" in labels
    assert "Factor Chart Target" in labels


def test_calibrated_hgb_thresholds_sport_n_events_and_sweep_config() -> None:
    from src.ml.sweep import HGB_SWEEP_CONFIG, LOGREG_SWEEP_CONFIG, SWEEP_CONFIG

    bundle, _ = load_model_bundle(auto_train_if_missing=False)
    assert "serving_hgb_calibrated" in bundle
    assert "thresholds" in bundle
    assert set(bundle["thresholds"].keys()) >= {"logistic_regression", "hist_gradient_boosting"}
    assert "sport_n_events" in PRIMARY_FEATURES
    assert bundle["sport_event_counts"]["Athletics"] == 48

    # HGB comparison mode uses calibrated HGB & its own OOF threshold
    hgb_res = predict_with_explanation(
        {
            "discipline": "Athletics",
            "continent": "Europe",
            "is_host": 0,
            "n_athletes": 30,
            "noc_total_athletes": 200,
            "noc_n_sports": 20,
            "pct_female": 0.5,
            "mean_age": 25.0,
            "std_age": 3.5,
        },
        model_choice="hist_gradient_boosting",
        auto_train_if_missing=False,
    )
    assert hgb_res.threshold == pytest.approx(bundle["thresholds"]["hist_gradient_boosting"], abs=1e-3)

    # 1-athlete NOC hypothetical scenario must remain valid when n_athletes <= noc_total_athletes
    biz_res = predict_with_explanation(
        {
            "discipline": "Swimming",
            "continent": "North America",
            "is_host": 0,
            "n_athletes": 1,
            "noc_total_athletes": 1,
            "noc_n_sports": 1,
            "pct_female": 0.5,
            "mean_age": 26.0,
            "std_age": 0.0,
        },
        auto_train_if_missing=False,
    )
    assert 0.0 <= biz_res.probability <= 1.0

    # Sweep configs must never cross logreg_c with tree params
    assert "logreg_c" not in HGB_SWEEP_CONFIG["parameters"]
    assert "max_depth" not in LOGREG_SWEEP_CONFIG["parameters"]
    assert SWEEP_CONFIG == HGB_SWEEP_CONFIG


def test_ci_offline_guards_and_conformal_math() -> None:
    """Self-contained CI check requiring zero raw Kaggle CSVs."""
    from src.ml.config import FORBIDDEN_LEAKAGE_COLUMNS, PRIMARY_FEATURES
    from src.ml.features import assert_no_leakage_columns
    from src.ml.regression import (
        apply_conformal_interval,
        compute_mondrian_conformal_quantiles,
    )

    assert len(PRIMARY_FEATURES) == 10
    for leaked_col in ("country_code", "n_medals", "won_medal", "rank", "result_WLT"):
        assert leaked_col in FORBIDDEN_LEAKAGE_COLUMNS
        with pytest.raises(ValueError):
            assert_no_leakage_columns([*PRIMARY_FEATURES, leaked_col])

    y_true = np.array([0.0] * 30 + [1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([0.05] * 30 + [1.2, 1.8, 2.5, 3.1, 4.0])
    q_cfg = compute_mondrian_conformal_quantiles(y_true, y_pred, alpha=0.20)
    lo, hi = apply_conformal_interval(2.0, q_cfg)
    assert 0.0 <= lo <= 2.0 <= hi


def test_subgroup_slices_conformal_intervals_and_sensitivity_ui() -> None:
    from src.ml.regression import load_regression_bundle, predict_expected_medals
    from src.tabs import ml_tab

    bundle, _ = load_model_bundle(auto_train_if_missing=False)
    assert "cv_fold_models" in bundle
    assert "oof_subgroup_metrics" in bundle["report"]

    reg_bundle, _ = load_regression_bundle(auto_train_if_missing=False)
    assert "conformal_quantiles" in reg_bundle
    assert "oof_residual_audit" in reg_bundle["report"]

    payload = {
        "discipline": "Swimming",
        "continent": "Europe",
        "is_host": 1,
        "n_athletes": 29,
        "noc_total_athletes": 592,
        "noc_n_sports": 45,
        "pct_female": 0.448,
        "mean_age": 24.9,
        "std_age": 3.99,
    }
    cls_res = predict_with_explanation(payload, auto_train_if_missing=False)
    reg_res = predict_expected_medals(payload, auto_train_if_missing=False)
    assert cls_res.prob_low is not None and cls_res.prob_high is not None
    assert cls_res.prob_low <= cls_res.probability <= cls_res.prob_high
    assert 0.0 <= reg_res.interval_low <= reg_res.expected_medals <= reg_res.interval_high

    sens_fig = ml_tab._build_sensitivity_chart(payload, model_choice="logistic_regression")
    assert len(sens_fig.data) == 2

    sub_df = ml_tab._build_subgroup_table(bundle["report"], "logistic_regression")
    over_df, noc_eff_df = ml_tab._build_residual_tables(reg_bundle["report"])
    assert not sub_df.empty
    assert len(over_df) == 10
    assert len(noc_eff_df) == 10
