"""Тесты функций logic/core.py, которые появились позже: двоичная цель, автопоиск, прогноз, примеры."""
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from logic.core import find_best_model, load_example, make_binary_target, predict_one


# ----- make_binary_target -----
def test_binary_target_two_values_second_becomes_one():
    df = pd.DataFrame({"sex": ["male", "female", "male", "female"]})
    result = make_binary_target(df, "sex")
    # sorted(["female", "male"]) -> «1» это male
    assert list(result["sex"]) == [1, 0, 1, 0]


def test_binary_target_positive_one_vs_rest():
    df = pd.DataFrame({"class": ["a", "b", "c", "a", "b", "c"]})
    result = make_binary_target(df, "class", positive="b")
    assert list(result["class"]) == [0, 1, 0, 0, 1, 0]


def test_binary_target_threshold():
    df = pd.DataFrame({"price": [1, 5, 10, 20]})
    result = make_binary_target(df, "price", threshold=7)
    assert list(result["price"]) == [0, 0, 1, 1]


def test_binary_target_many_values_without_choice_raises():
    df = pd.DataFrame({"class": ["a", "b", "c"] * 2})
    with pytest.raises(ValueError):
        make_binary_target(df, "class")


def test_binary_target_rare_class_raises():
    df = pd.DataFrame({"class": ["a", "a", "a", "b"]})
    with pytest.raises(ValueError):
        make_binary_target(df, "class", positive="b")  # класс «1» всего 1 строка


def test_binary_target_drops_empty_target_rows():
    df = pd.DataFrame({"y": [0, 1, None, 0, 1]})
    result = make_binary_target(df, "y")
    assert len(result) == 4


def test_binary_target_does_not_change_original():
    df = pd.DataFrame({"sex": ["male", "female", "male", "female"]})
    make_binary_target(df, "sex")
    assert list(df["sex"]) == ["male", "female", "male", "female"]  # работаем с копией


# ----- find_best_model -----
def test_find_best_model_sorted_by_cv_score():
    x = pd.DataFrame({"a": list(range(20))})
    y = pd.Series([0] * 10 + [1] * 10)  # по «a» классы разделяются идеально
    candidates = [
        ("Угадайка", make_pipeline(DummyClassifier(strategy="most_frequent")), {}),
        ("Логистическая регрессия", make_pipeline(StandardScaler(), LogisticRegression()),
         {"logisticregression__alpha": [1.0]}),
    ]
    results = find_best_model(candidates, x, y)
    assert [r["name"] for r in results] == ["Логистическая регрессия", "Угадайка"]
    assert results[0]["cv_score"] >= results[1]["cv_score"]
    assert set(results[0]) == {"name", "model", "best_params", "cv_score"}
    assert hasattr(results[0]["model"], "predict")  # модель уже обучена


# ----- predict_one -----
def test_predict_one_returns_probability():
    x = pd.DataFrame({"a": [0, 1, 2, 3, 10, 11, 12, 13]})
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(x, y)
    high = predict_one(model, {"a": 12})
    low = predict_one(model, {"a": 1})
    assert isinstance(high, float)
    assert 0.0 <= low < 0.5 < high <= 1.0


# ----- load_example -----
@pytest.mark.parametrize("name", ["iris", "wine", "breast_cancer", "digits", "diabetes"])
def test_load_example_returns_table(name):
    df = load_example(name)
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 100
    assert not df.isna().any().any()


def test_load_example_unknown_raises():
    with pytest.raises(ValueError):
        load_example("нет_такого")


def test_iris_example_target_has_three_classes():
    df = load_example("iris")
    assert np.array_equal(sorted(df["target"].unique()), [0, 1, 2])