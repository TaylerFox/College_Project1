import json

import numpy as np
import pytest

from logic.passport import load_passport, passport_path, save_passport


def test_passport_path_next_to_model(tmp_path):
    assert passport_path(tmp_path / "forest.joblib") == tmp_path / "forest.json"


def test_save_and_load_roundtrip(tmp_path):
    model = tmp_path / "forest.joblib"
    info = {"model": "Случайный лес", "target": "Survived",
            "features": ["Age", "Fare"], "metrics": {"accuracy": 0.81}}
    path = save_passport(model, info)
    data = load_passport(model)
    assert path.exists()
    assert data["model"] == "Случайный лес"
    assert data["features"] == ["Age", "Fare"]
    assert "created" in data
    assert "created" not in info  # словарь вызывающего не изменился


def test_russian_letters_stay_readable(tmp_path):
    save_passport(tmp_path / "m.joblib", {"model": "Дерево"})
    assert "Дерево" in (tmp_path / "m.json").read_text(encoding="utf-8")


def test_numpy_numbers_are_saved(tmp_path):
    save_passport(tmp_path / "m.joblib", {"accuracy": np.float64(0.9), "rows": np.int64(100)})
    data = load_passport(tmp_path / "m.joblib")
    assert data["accuracy"] == 0.9 and data["rows"] == 100


def test_no_passport_returns_none(tmp_path):
    assert load_passport(tmp_path / "old.joblib") is None


def test_broken_passport_raises(tmp_path):
    (tmp_path / "m.json").write_text("{не json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_passport(tmp_path / "m.joblib")


def test_passport_must_be_object(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_passport(tmp_path / "m.joblib")
