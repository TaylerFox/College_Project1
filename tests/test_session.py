import json

import pytest

from logic.session import get_user_state, load_session, save_session, set_user_state


def test_no_file_gives_empty_session(tmp_path):
    assert load_session(tmp_path / "session.json") == {"last_user": None, "users": {}}


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "session.json"
    session = load_session(path)
    set_user_state(session, "искандер", {"target": "Survived", "threshold": 50})
    save_session(session, path)
    again = load_session(path)
    assert again["last_user"] == "искандер"
    assert get_user_state(again, "искандер") == {"target": "Survived", "threshold": 50}
    assert not (tmp_path / "session.tmp").exists()  # временный файл подменил основной


def test_users_are_separate(tmp_path):
    session = {"last_user": None, "users": {}}
    set_user_state(session, "a", {"target": "x"})
    set_user_state(session, "b", {"target": "y"})
    assert get_user_state(session, "a") == {"target": "x"}
    assert session["last_user"] == "b"
    assert get_user_state(session, "nobody") == {}


def test_broken_file_raises(tmp_path):
    path = tmp_path / "session.json"
    path.write_text("{oops", encoding="utf-8")
    with pytest.raises(ValueError):
        load_session(path)


def test_wrong_shape_raises(tmp_path):
    path = tmp_path / "session.json"
    path.write_text(json.dumps({"users": [1, 2]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_session(path)


def test_russian_text_readable(tmp_path):
    path = tmp_path / "session.json"
    save_session({"last_user": "искандер", "users": {}}, path)
    assert "искандер" in path.read_text(encoding="utf-8")
