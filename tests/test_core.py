import numpy as np
import pandas as pd
import psycopg2
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from database import db
from database.db import save_experiment
from logic.core import (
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


def tests_to_classes_threshold_05():
    y_prob = np.array([[0.7, 0.3], [0.4, 0.6]])
    result = to_classes(y_prob, threshold=0.5)
    result2 = to_classes(y_prob, threshold=0.3)
    assert np.array_equal(result, [0, 1])
    assert np.array_equal(result2, [1, 1])


def tests_threshold_report_at_05():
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


def tests_to_classes_all_below_threshold():
    y_prob = np.array([[0.9, 0.1], [0.8, 0.2]])
    assert np.array_equal(to_classes(y_prob, threshold=0.5), [0, 0])


def tests_check_data_finds_missing():
    df = pd.DataFrame({"a": [1, None, 3], "y": [0, 1, 0]})
    warnings = check_data(df, "y")
    assert any("пропусков" in w for w in warnings)


def tests_make_model_scaler_is_first():
    pipe = make_model(LogisticRegression())
    assert pipe.steps[0][0] == "standardscaler"


def tests_grid_search_returns_best_params():
    x = pd.DataFrame({"a": range(10), "b": [1, 0] * 5})
    y = pd.Series([0] * 5 + [1] * 5)
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    result = grid_search(pipe, x, y, {"logisticregression__alpha": [10.0]})
    assert result["best_params"] == {"logisticregression__alpha": 10.0}
    assert set(result) == {"grid", "best_params", "best_score"}


def tests_confusion_report_simple():
    report = confusion_report([0, 0, 1, 1], [0, 1, 1, 1])
    assert report["matrix"] == [[1, 1], [0, 2]]
    assert report["recall"] == 1.0
    assert report["precision"] == pytest.approx(2 / 3)
    assert report["accuracy"] == 0.75
    assert report["specificity"] == 0.5


def tests_split_data_sizes():
    df = pd.DataFrame({"a": range(10), "y": [0, 1] * 5})
    x_train, x_test, _y_train, _y_test = split_data(df, "y")
    assert len(x_test) == 2
    assert len(x_train) == 8


def tests_save_experiment_rejects_non_dict(fake_db):
    fake_db()  # фейковая база: тест не зависит от того, запущен ли PostgreSQL
    with pytest.raises(TypeError):
        save_experiment("logreg", 123, 1)


def test_load_data_reads_csv_and_keeps_empty_cells(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2\n3,\n5,6\n", encoding="utf-8")
    df = load_data(str(path))
    assert len(df) == 3  # строка с пропуском остаётся


def tests_train_model_returns_fitted_model():
    model = train_model(LogisticRegression(), [[0], [1], [2], [3]], [0, 0, 1, 1])
    assert hasattr(model, "classes_")


def tests_evaluate_majority_baseline():
    x = [[0], [1], [2], [3]]
    y = [1, 1, 1, 0]
    model = DummyClassifier(strategy="most_frequent").fit(x, y)
    assert evaluate(model, x, y) == 0.75


def tests_compare_models_uses_class_name_as_key():
    x_train, y_train = [[0], [1], [2], [3]], [1, 1, 1, 0]
    x_test, y_test = [[0], [1]], [1, 0]
    results = compare_models(
        x_train, x_test, y_train, y_test, DummyClassifier(strategy="most_frequent")
    )
    assert set(results) == {"DummyClassifier"}
    assert results["DummyClassifier"] == 0.5


def tests_cross_validate_model_returns_text():
    df = pd.DataFrame({"a": range(10), "y": [1] * 5 + [0] * 5})
    text = cross_validate_model(DummyClassifier(strategy="most_frequent"), df, "y")
    assert "Среднее" in text


def test_load_data_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_data("нет_такого_файла.csv")


def test_save_experiment_connection_error(monkeypatch):
    def fake_connection():
        raise psycopg2.OperationalError("нет сервера")

    monkeypatch.setattr(db, "get_connection", fake_connection)

    with pytest.raises(psycopg2.OperationalError):
        save_experiment("model", {"accuracy": 0.9}, 1)


def test_load_data_empty_file_raises(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(pd.errors.EmptyDataError):
        load_data(str(empty))


def test_split_data_missing_target_raises():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    with pytest.raises(KeyError):
        split_data(df, "нет_такого_столбца")


def test_split_data_rare_class_raises():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "target": [0, 0, 0, 0, 1]})
    with pytest.raises(ValueError):
        split_data(df, "target")


def test_grid_search_too_few_rows_raises():
    x = np.array([[1.0], [2.0], [3.0]])
    y = np.array([0, 1, 0])
    with pytest.raises(ValueError):
        grid_search(LogisticRegression(), x, y, {"alpha": [1.0]})


def test_train_model_mismatched_lengths_raises():
    x = np.array([[1.0], [2.0], [3.0]])
    y = np.array([0, 1])
    with pytest.raises(ValueError):
        train_model(LogisticRegression(), x, y)


def test_evaluate_mismatched_lengths_raises():
    x_train = np.array([[1.0], [2.0], [3.0], [4.0]])
    y_train = np.array([0, 0, 1, 1])
    model = LogisticRegression().fit(x_train, y_train)
    x_test = np.array([[1.0], [2.0]])
    y_test = np.array([0, 1, 1])
    with pytest.raises(ValueError):
        evaluate(model, x_test, y_test)


def test_cross_validate_model_missing_target_raises():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    with pytest.raises(KeyError):
        cross_validate_model(LogisticRegression(), df, "нет_такого_столбца")


def test_cross_validate_model_too_few_rows_raises():
    df = pd.DataFrame({"a": [1, 2, 3], "target": [0, 1, 0]})
    with pytest.raises(ValueError):
        cross_validate_model(LogisticRegression(), df, "target")


def test_to_classes_one_column_raises_index_error():
    proba = np.array([[0.5], [0.6]])
    with pytest.raises(IndexError):
        to_classes(proba)


def test_to_classes_list_raises_type_error():
    proba = [[0.7, 0.3], [0.4, 0.6]]
    with pytest.raises(TypeError):
        to_classes(proba)