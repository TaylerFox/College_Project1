"""Тесты функций database/db.py без настоящей базы: фикстура fake_db из conftest.py.

Проверяем три вещи: какой SQL ушёл в базу (и с какими параметрами), что функция вернула,
и что она сделала commit/rollback и закрыла соединение.
"""
import psycopg2
import pytest

from database.db import (
    create_cabinet,
    create_tables,
    create_user,
    delete_experiment,
    get_cabinet_by_code,
    get_user,
    has_users,
    join_cabinet,
    list_cabinets,
    list_users,
    load_experiments,
    save_experiment,
    set_password,
)


# ----- create_tables -----
def test_create_tables_creates_everything_and_commits(fake_db):
    conn, cur = fake_db()
    create_tables()
    sql = [q for q, _ in cur.queries]
    for table in ("users", "experiments", "metrics", "cabinets"):
        assert any(f"CREATE TABLE IF NOT EXISTS {table}" in q for q in sql)
    assert conn.committed
    assert conn.closed


def test_create_tables_cabinets_before_cabinet_id_column(fake_db):
    _conn, cur = fake_db()
    create_tables()
    sql = [q for q, _ in cur.queries]
    cabinets = next(i for i, q in enumerate(sql) if "CREATE TABLE IF NOT EXISTS cabinets" in q)
    column = next(i for i, q in enumerate(sql) if "ADD COLUMN IF NOT EXISTS cabinet_id" in q)
    assert cabinets < column  # нельзя сослаться на таблицу, которой ещё нет


def test_create_tables_rolls_back_on_error(fake_db):
    conn, _cur = fake_db(error=psycopg2.Error("сбой"))
    with pytest.raises(psycopg2.Error):
        create_tables()
    assert conn.rolled_back
    assert not conn.committed


def test_migrations_skip_already_applied(fake_db):
    from database.db import MIGRATIONS
    _conn, cur = fake_db(one=[(len(MIGRATIONS),)])  # в базе уже последняя версия
    create_tables()
    sql = [q for q, _ in cur.queries]
    assert len(sql) == 2  # только создать schema_version и прочитать версию
    assert not any("CREATE TABLE IF NOT EXISTS users" in q for q in sql)


def test_migrations_apply_only_new(fake_db):
    from database.db import MIGRATIONS
    conn, cur = fake_db(one=[(1,)])  # в базе версия 1: нужны только 2 и 3
    create_tables()
    versions = [p for q, p in cur.queries if q.startswith("UPDATE schema_version")]
    assert versions == [(n,) for n in range(2, len(MIGRATIONS) + 1)]
    assert not any("CREATE TABLE IF NOT EXISTS users" in q for q, _ in cur.queries)
    assert conn.committed


def test_migrations_new_database_starts_from_zero(fake_db):
    _conn, cur = fake_db(one=[None])  # таблица версий только что создана, пустая
    create_tables()
    assert any("INSERT INTO schema_version" in q for q, _ in cur.queries)


# ----- save_experiment -----
def test_save_experiment_returns_id_and_saves_metrics(fake_db):
    conn, cur = fake_db(one=[(42,)])
    exp_id = save_experiment("Логистическая регрессия", {"accuracy": 0.9, "recall": 0.8}, 3)
    assert exp_id == 42
    assert cur.queries[0][1] == ("Логистическая регрессия", 3)
    metric_params = [p for q, p in cur.queries if "INSERT INTO metrics" in q]
    assert metric_params == [(42, "accuracy", 0.9), (42, "recall", 0.8)]
    assert conn.committed


def test_save_experiment_without_metrics(fake_db):
    _conn, cur = fake_db(one=[(1,)])
    save_experiment("knn", {}, 3)
    assert len(cur.queries) == 1  # только сам запуск


# ----- load_experiments: кто что видит -----
def test_load_experiments_all_without_where(fake_db):
    _conn, cur = fake_db()
    load_experiments()
    query, params = cur.queries[0]
    assert "WHERE" not in query
    assert params == ()


def test_load_experiments_student_sees_only_own(fake_db):
    _conn, cur = fake_db()
    load_experiments(5)
    query, params = cur.queries[0]
    assert "WHERE e.user_id = %s" in query
    assert params == (5,)


def test_load_experiments_admin_sees_his_cabinets(fake_db):
    _conn, cur = fake_db()
    load_experiments(admin_id=7)
    query, params = cur.queries[0]
    assert "cabinets WHERE owner_id = %s" in query
    assert params == (7, 7)  # два %s: кабинеты админа и его собственные запуски
    assert query.index("WHERE") < query.index("ORDER BY")


def test_load_experiments_keeps_author(fake_db):
    rows = [(1, "knn", "2026-12-17", "accuracy", 0.7, "vasya")]
    fake_db(rows=rows)
    assert load_experiments()[0]["username"] == "vasya"


# ----- delete_experiment: чужое удалять нельзя -----
def test_delete_experiment_foreign_run_refused(fake_db):
    conn, cur = fake_db(one=[None])  # проверка владельца ничего не нашла
    assert delete_experiment(10, user_id=5) is False
    assert not any("DELETE" in q for q, _ in cur.queries)
    assert not conn.committed


def test_delete_experiment_own_run_deleted(fake_db):
    conn, cur = fake_db(one=[(1,)])
    assert delete_experiment(10, user_id=5) is True
    assert cur.queries[0][1] == (10, 5)
    assert sum("DELETE" in q for q, _ in cur.queries) == 2
    assert conn.committed


# ----- has_users -----
@pytest.mark.parametrize("answer", [True, False])
def test_has_users(fake_db, answer):
    fake_db(one=[(answer,)])
    assert has_users() is answer


# ----- create_user -----
def test_create_user_returns_id(fake_db):
    conn, cur = fake_db(one=[(3,)])
    assert create_user("vasya", "salt$hash", "user") == 3
    assert cur.queries[0][1] == ("vasya", "salt$hash", "user")
    assert conn.committed


def test_create_user_duplicate_rolls_back(fake_db):
    conn, _cur = fake_db(error=psycopg2.IntegrityError("логин занят"))
    with pytest.raises(psycopg2.IntegrityError):
        create_user("vasya", "salt$hash", "user")
    assert conn.rolled_back
    assert conn.closed


# ----- get_user -----
def test_get_user_found(fake_db):
    fake_db(one=[(3, "vasya", "salt$hash", "user", False)])
    user = get_user("vasya")
    assert user == {"id": 3, "username": "vasya", "password_hash": "salt$hash",
                    "role": "user", "can_run_code": False}


def test_get_user_not_found(fake_db):
    fake_db(one=[None])
    assert get_user("nobody") is None


# ----- кабинеты -----
def test_create_cabinet_returns_id(fake_db):
    conn, cur = fake_db(one=[(1,)])
    assert create_cabinet("ИС-21", 7, "K7F2Q9") == 1
    assert cur.queries[0][1] == ("ИС-21", 7, "K7F2Q9")
    assert conn.committed


def test_create_cabinet_same_code_rolls_back(fake_db):
    conn, _cur = fake_db(error=psycopg2.IntegrityError("код занят"))
    with pytest.raises(psycopg2.IntegrityError):
        create_cabinet("ИС-21", 7, "K7F2Q9")
    assert conn.rolled_back


def test_get_cabinet_by_code_found(fake_db):
    fake_db(one=[(1, "ИС-21", 7, "K7F2Q9")])
    assert get_cabinet_by_code("K7F2Q9") == {"id": 1, "name": "ИС-21", "owner_id": 7,
                                             "join_code": "K7F2Q9"}


def test_get_cabinet_by_code_wrong_code(fake_db):
    fake_db(one=[None])
    assert get_cabinet_by_code("ZZZZZZ") is None


def test_join_cabinet_params_order(fake_db):
    conn, cur = fake_db(rowcount=1)
    assert join_cabinet(user_id=3, cabinet_id=1) is True
    assert cur.queries[0][1] == (1, 3)  # SET cabinet_id = 1 ... WHERE id = 3
    assert conn.committed


def test_join_cabinet_no_such_user(fake_db):
    fake_db(rowcount=0)
    assert join_cabinet(user_id=999, cabinet_id=1) is False


def test_join_cabinet_no_such_cabinet_rolls_back(fake_db):
    conn, _cur = fake_db(error=psycopg2.IntegrityError("нет кабинета"))
    with pytest.raises(psycopg2.IntegrityError):
        join_cabinet(3, 999)
    assert conn.rolled_back


def test_list_cabinets(fake_db):
    _conn, cur = fake_db(rows=[(1, "ИС-21", "K7F2Q9", 2), (2, "ИС-22", "A1B2C3", 0)])
    cabinets = list_cabinets(7)
    assert cabinets[1] == {"id": 2, "name": "ИС-22", "join_code": "A1B2C3", "members": 0}
    assert cur.queries[0][1] == (7,)


def test_list_cabinets_empty(fake_db):
    fake_db(rows=[])
    assert list_cabinets(7) == []


# ----- пользователи -----
def test_set_password_params_order(fake_db):
    conn, cur = fake_db(rowcount=1)
    assert set_password(3, "newsalt$newhash") is True
    assert cur.queries[0][1] == ("newsalt$newhash", 3)
    assert conn.committed


def test_set_password_rolls_back_on_error(fake_db):
    conn, _cur = fake_db(error=psycopg2.Error("сбой"))
    with pytest.raises(psycopg2.Error):
        set_password(3, "x$y")
    assert conn.rolled_back


def test_list_users_without_password_hash(fake_db):
    _conn, cur = fake_db(rows=[(3, "vasya", "user", False, "ИС-21")])
    users = list_users(7)
    assert users == [{"id": 3, "username": "vasya", "role": "user",
                      "can_run_code": False, "cabinet": "ИС-21"}]
    assert "password_hash" not in cur.queries[0][0]  # хеш наружу не отдаём
    assert cur.queries[0][1] == (7,)


def test_list_users_closes_connection_on_error(fake_db):
    conn, cur = fake_db(error=psycopg2.Error("сбой"))
    with pytest.raises(psycopg2.Error):
        list_users(7)
    assert cur.closed
    assert conn.closed