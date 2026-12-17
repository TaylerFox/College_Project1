"""Тесты входа и регистрации из ui/app.py. База подменяется простыми функциями (monkeypatch)."""
import psycopg2
import pytest

from logic.auth import hash_password
from ui import app as ui_app
from ui.app import clean_code, password_problem


@pytest.fixture(autouse=True)
def reset_login_lock():
    """Счётчик попыток общий на всю программу - обнуляем его до и после каждого теста."""
    ui_app.login_lock.update(fails=0, until=0.0)
    yield
    ui_app.login_lock.update(fails=0, until=0.0)


# ----- правила паролей -----
def test_student_password_short_is_rejected():
    assert password_problem("123", "user") is not None
    assert password_problem("1234", "user") is None


@pytest.mark.parametrize("password", ["1234", "teach26", "abcdefgh", "12345678"])
def test_weak_admin_passwords_rejected(password):
    assert password_problem(password, "admin") is not None


def test_good_admin_password_accepted():
    assert password_problem("teach2026", "admin") is None


def test_clean_code_removes_spaces_and_case():
    assert clean_code("  k7f2q9 ") == "K7F2Q9"


# ----- вход -----
@pytest.fixture
def one_user(monkeypatch):
    """В «базе» один пользователь teacher с паролем teach2026."""
    stored = hash_password("teach2026")

    def fake_get_user(login):
        if login == "teacher":
            return {"id": 1, "username": "teacher", "password_hash": stored,
                    "role": "admin", "can_run_code": True}
        return None

    monkeypatch.setattr(ui_app, "get_user", fake_get_user)


def test_login_right_password(one_user):
    assert ui_app.try_login("teacher", "teach2026", None)["username"] == "teacher"


def test_login_same_message_for_wrong_login_and_password(one_user):
    wrong_password = ui_app.try_login("teacher", "nope", None)
    ui_app.login_lock.update(fails=0)
    wrong_login = ui_app.try_login("nobody", "nope", None)
    assert wrong_password == wrong_login  # нельзя понять, какие логины существуют


def test_login_locked_after_five_fails(one_user):
    for _ in range(ui_app.MAX_LOGIN_TRIES):
        ui_app.try_login("teacher", "admin123", None)
    # Даже правильный пароль не пускает, пока идёт пауза
    result = ui_app.try_login("teacher", "teach2026", None)
    assert isinstance(result, str)
    assert "Подождите" in result


def test_login_works_after_lock_ends(one_user):
    for _ in range(ui_app.MAX_LOGIN_TRIES):
        ui_app.try_login("teacher", "admin123", None)
    ui_app.login_lock["until"] = 0.0  # «прошло» 30 секунд
    assert isinstance(ui_app.try_login("teacher", "teach2026", None), dict)


def test_successful_login_resets_counter(one_user):
    ui_app.try_login("teacher", "x", None)
    ui_app.try_login("teacher", "teach2026", None)
    assert ui_app.login_lock["fails"] == 0


# ----- регистрация с кодом кабинета -----
@pytest.fixture
def fake_signup(monkeypatch):
    """Подменяет функции базы и запоминает, что было вызвано."""
    calls = {"created": [], "joined": []}

    def fake_create_user(login, password_hash, role):
        calls["created"].append((login, role))
        return 10

    monkeypatch.setattr(ui_app, "create_user", fake_create_user)
    monkeypatch.setattr(ui_app, "get_user", lambda login: {"id": 10, "username": login, "role": "user"})
    monkeypatch.setattr(ui_app, "get_cabinet_by_code",
                        lambda code: {"id": 1, "name": "ИС-21"} if code == "K7F2Q9" else None)
    monkeypatch.setattr(ui_app, "join_cabinet",
                        lambda user_id, cabinet_id: calls["joined"].append((user_id, cabinet_id)))
    return calls


def test_register_wrong_code_creates_nobody(fake_signup):
    result = ui_app.register("vasya", "qwer", "user", "ZZZZZZ")
    assert isinstance(result, str)
    assert fake_signup["created"] == []  # из-за опечатки в коде лишний аккаунт не появился


def test_register_with_code_joins_cabinet(fake_signup):
    user = ui_app.register("vasya", "qwer", "user", " k7f2q9 ")
    assert user["cabinet_name"] == "ИС-21"
    assert fake_signup["joined"] == [(10, 1)]


def test_register_without_code_joins_nothing(fake_signup):
    ui_app.register("vasya", "qwer", "user")
    assert fake_signup["joined"] == []


def test_register_duplicate_login(fake_signup, monkeypatch):
    def taken(*_args):
        raise psycopg2.IntegrityError("логин занят")

    monkeypatch.setattr(ui_app, "create_user", taken)
    assert ui_app.register("vasya", "qwer", "user") == "Такой логин уже есть."
