import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core import (
    check_data,
    compare_models,
    confusion_report,
    cross_validate_model,
    evaluate,
    grid_search,
    load_data,
    make_model,
    split_data,
    threshold_report,
    to_classes,
    train_model,
)
from db import save_experiment


def test_to_classes_threshold_05():
    y_prob = np.array([[0.7, 0.3], [0.4, 0.6]])
    result = to_classes(y_prob, threshold=0.5)
    result2 = to_classes(y_prob, threshold=0.3)
    assert np.array_equal(result, [0, 1])
    assert np.array_equal(result2, [1, 1])


def test_threshold_report_at_05():
    y_true = [1, 1]
    y_prob = np.array([[0.7, 0.3], [0.4, 0.6]])
    report = threshold_report(y_true, y_prob, threshold=0.5)

    import math

    assert report["matrix"] == [[0, 0], [1, 1]]
    assert report["accuracy"] == 0.5
    assert report["recall"] == 0.5
    assert report["precision"] == 1.0
    assert math.isnan(report["specificity"])
    assert report["threshold"] == 0.5


def test_to_classes_all_below_threshold():
    y_prob = np.array([[0.9, 0.1], [0.8, 0.2]])
    assert np.array_equal(to_classes(y_prob, threshold=0.5), [0, 0])


def test_check_data_finds_missing():
    df = pd.DataFrame({"a": [1, None, 3], "y": [0, 1, 0]})
    warnings = check_data(df, "y")
    assert any("пропусков" in w for w in warnings)


def test_make_model_scaler_is_first():
    pipe = make_model(LogisticRegression())
    assert pipe.steps[0][0] == "standardscaler"


def test_grid_search_returns_best_params():
    x = pd.DataFrame({"a": range(10), "b": [1, 0] * 5})
    y = pd.Series([0] * 5 + [1] * 5)
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    result = grid_search(pipe, x, y, {"logisticregression__C": [0.1]})
    assert result["best_params"] == {"logisticregression__C": 0.1}
    assert set(result) == {"grid", "best_params", "best_score"}


def test_confusion_report_simple():
    report = confusion_report([0, 0, 1, 1], [0, 1, 1, 1])
    assert report["matrix"] == [[1, 1], [0, 2]]
    assert report["recall"] == 1.0
    assert report["precision"] == pytest.approx(2 / 3)
    assert report["accuracy"] == 0.75
    assert report["specificity"] == 0.5


def test_split_data_sizes():
    df = pd.DataFrame({"a": range(10), "y": [0, 1] * 5})
    x_train, x_test, _y_train, _y_test = split_data(df, "y")
    assert len(x_test) == 2
    assert len(x_train) == 8


def test_save_experiment_rejects_non_dict():
    with pytest.raises(TypeError):
        save_experiment("logreg", 123)


def test_load_data_reads_csv_and_drops_empty_rows(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2\n3,\n5,6\n", encoding="utf-8")
    df = load_data(str(path))
    assert len(df) == 2


def test_load_data_missing_file_returns_none():
    assert load_data("no_such_file.csv") is None


def test_train_model_returns_fitted_model():
    model = train_model(LogisticRegression(), [[0], [1], [2], [3]], [0, 0, 1, 1])
    assert hasattr(model, "classes_")


def test_evaluate_majority_baseline():
    x = [[0], [1], [2], [3]]
    y = [1, 1, 1, 0]
    model = DummyClassifier(strategy="most_frequent").fit(x, y)
    assert evaluate(model, x, y) == 0.75


def test_compare_models_uses_class_name_as_key():
    x_train, y_train = [[0], [1], [2], [3]], [1, 1, 1, 0]
    x_test, y_test = [[0], [1]], [1, 0]
    results = compare_models(
        x_train, x_test, y_train, y_test, DummyClassifier(strategy="most_frequent")
    )
    assert set(results) == {"DummyClassifier"}
    assert results["DummyClassifier"] == 0.5


def test_cross_validate_model_returns_text():
    df = pd.DataFrame({"a": range(10), "y": [1] * 7 + [0] * 3})
    text = cross_validate_model(DummyClassifier(strategy="most_frequent"), df, "y")
    assert "Среднее" in text
