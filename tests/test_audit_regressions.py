from __future__ import annotations

import logging

import numpy as np
import pytest

from moefs import evaluation as evaluation_module
from moefs import evolution as evolution_module
from moefs.config import ExperimentConfig
from moefs.evaluation import compare_against_reference, holm_adjusted_pvalues
from moefs.evolution import NSGA2FeatureHyperOptimizer


def _test_logger() -> logging.Logger:
    logger = logging.getLogger("test.audit_regressions")
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    return logger


def _xgb_params() -> dict[str, float | int | str]:
    return {
        "classifier": "xgboost",
        "n_estimators": 10,
        "max_depth": 3,
        "learning_rate": 0.1,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
    }


def test_build_classifier_xgboost_uses_binary_objective_for_binary_targets(monkeypatch) -> None:
    captured: list[dict] = []

    class FakeXGBClassifier:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr(evolution_module, "HAS_XGBOOST", True)
    monkeypatch.setattr(evolution_module, "XGBClassifier", FakeXGBClassifier)

    NSGA2FeatureHyperOptimizer.build_classifier(_xgb_params(), seed=7, n_jobs=1, n_classes=2)
    NSGA2FeatureHyperOptimizer.build_classifier(_xgb_params(), seed=7, n_jobs=1)

    assert captured[0]["objective"] == "binary:logistic"
    assert captured[0]["eval_metric"] == "logloss"
    assert "num_class" not in captured[0]
    # Legacy callers that do not pass class counts keep binary behaviour.
    assert captured[1]["objective"] == "binary:logistic"


def test_build_classifier_xgboost_uses_multiclass_objective(monkeypatch) -> None:
    captured: list[dict] = []

    class FakeXGBClassifier:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr(evolution_module, "HAS_XGBOOST", True)
    monkeypatch.setattr(evolution_module, "XGBClassifier", FakeXGBClassifier)

    NSGA2FeatureHyperOptimizer.build_classifier(_xgb_params(), seed=7, n_jobs=1, n_classes=4)
    NSGA2FeatureHyperOptimizer.build_classifier(_xgb_params(), seed=7, n_jobs=1, num_classes=3)

    assert captured[0]["objective"] == "multi:softprob"
    assert captured[0]["eval_metric"] == "mlogloss"
    assert captured[0]["num_class"] == 4
    assert captured[1]["num_class"] == 3


def test_individual_cache_key_distinguishes_close_hyperparameters() -> None:
    optimizer = NSGA2FeatureHyperOptimizer(
        config=ExperimentConfig(population_size=4, generations=1, n_jobs=1),
        logger=_test_logger(),
    )
    optimizer._n_features = 2

    individual_a = [1, 0, 0.0, 0.12344]
    individual_b = [1, 0, 0.0, 0.12345]

    assert optimizer._individual_cache_key(individual_a) != optimizer._individual_cache_key(individual_b)


def test_evaluate_penalizes_failed_cv_instead_of_reporting_zero_accuracy(monkeypatch) -> None:
    optimizer = NSGA2FeatureHyperOptimizer(
        config=ExperimentConfig(population_size=4, generations=1, n_jobs=1),
        logger=_test_logger(),
    )
    optimizer._X = np.arange(24, dtype=float).reshape(8, 3)
    optimizer._y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    optimizer._n_features = 3

    calls: list[dict] = []

    def fake_cross_val_score(estimator, X, y, **kwargs):
        calls.append(kwargs)
        return np.array([np.nan, np.nan, np.nan])

    monkeypatch.setattr(evolution_module, "cross_val_score", fake_cross_val_score)

    individual = [1, 0, 0] + [0.0] * optimizer.hyper_gene_count
    accuracy, n_features = optimizer._evaluate(individual)

    assert calls and np.isnan(calls[0]["error_score"])
    assert accuracy == -1.0
    assert n_features == 1.0
    assert np.isfinite(accuracy)

    # The penalized score is cached and returned for the same individual.
    assert optimizer._evaluate(individual) == (accuracy, n_features)
    assert len(calls) == 1


def test_holm_adjusted_pvalues_ignores_non_finite_entries() -> None:
    adjusted = holm_adjusted_pvalues(np.array([0.01, np.nan, 0.04]))

    assert adjusted[0] == pytest.approx(0.02)
    assert np.isnan(adjusted[1])
    assert adjusted[2] == pytest.approx(0.04)


def test_compare_against_reference_does_not_mix_undefined_wilcoxon_with_ttest(monkeypatch) -> None:
    real_wilcoxon = evaluation_module.wilcoxon

    def flaky_wilcoxon(x, y, *args, **kwargs):
        if np.allclose(np.asarray(y), 0.90):
            raise ValueError("wilcoxon undefined for this comparison")
        return real_wilcoxon(x, y, *args, **kwargs)

    monkeypatch.setattr(evaluation_module, "wilcoxon", flaky_wilcoxon)

    reference = np.array([0.91, 0.90, 0.92, 0.93, 0.91, 0.90, 0.92, 0.93], dtype=float)
    undefined_candidate = np.full(8, 0.90)
    working_candidate = np.array([0.85, 0.84, 0.86, 0.87, 0.86, 0.84, 0.85, 0.86])

    result = compare_against_reference(
        dataset_name="Synthetic",
        reference_name="NSGA",
        reference_scores=reference,
        method_scores={"Undefined": undefined_candidate, "Working": working_candidate},
        alpha=0.05,
        min_pairs=8,
    ).set_index("comparison_method")

    undefined_row = result.loc["Undefined"]
    assert np.isnan(undefined_row["wilcoxon_p_value"])
    assert np.isnan(undefined_row["raw_p_value"])
    assert np.isnan(undefined_row["holm_adjusted_p_value"])
    assert not bool(undefined_row["significant_at_alpha"])
    # The t-test statistic is still reported for information.
    assert np.isfinite(undefined_row["t_p_value"])

    working_row = result.loc["Working"]
    assert np.isfinite(working_row["wilcoxon_p_value"])
    # Undefined rows are excluded from the Holm family, so the only testable
    # p-value is not inflated by a phantom comparison.
    assert working_row["holm_adjusted_p_value"] == pytest.approx(working_row["raw_p_value"])
    assert working_row["raw_p_value"] == pytest.approx(working_row["wilcoxon_p_value"])
