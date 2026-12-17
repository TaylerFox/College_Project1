import psycopg2
import pytest

from database import db
from database.db import delete_experiment, load_experiments


class FakeCursor:
    """Ненастоящий курсор: запоминает SQL-запросы и отдаёт заранее заданные строки."""

    def __init__(self, rows=None, error=None):
        self.rows = rows or []
        self.error = error      # ошибка, которую выбросит execute (имитация сбоя БД)
        self.queries = []       # сюда записываем все выполненные запросы
        self.closed = False

    def execute(self, query, params=None):
        if self.error:
            raise self.error
        self.queries.append((query, params))

    def fetchall(self):
        return self.rows

    def close(self):
        self.closed = True


class FakeConnection:
    """Ненастоящее соединение: запоминает commit, rollback и close."""

    def __init__(self, cursor):
        self.fake_cursor = cursor
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def cursor(self):
        return self.fake_cursor

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def use_fake_connection(monkeypatch, cursor):
    """Подменяет get_connection в модуле db, чтобы тесты не требовали PostgreSQL."""
    conn = FakeConnection(cursor)
    monkeypatch.setattr(db, "get_connection", lambda: conn)
    return conn


def test_load_experiments_groups_metrics_by_experiment(monkeypatch):
    date = "2026-12-11 12:00"  # для этой функции дата - просто значение, тип не важен
    rows = [
        (2, "knn", date, "accuracy", 0.7, "vasya"),
        (2, "knn", date, "recall", 0.8, "vasya"),
        (1, "logreg", date, None, None, None),  # запуск без метрик и без автора (LEFT JOIN даёт None)
    ]
    conn = use_fake_connection(monkeypatch, FakeCursor(rows=rows))

    result = load_experiments()

    assert [exp["id"] for exp in result] == [2, 1]  # порядок из запроса сохранился
    assert result[0]["metrics"] == {"accuracy": 0.7, "recall": 0.8}
    assert result[1]["metrics"] == {}
    assert conn.closed


def test_load_experiments_closes_connection_on_error(monkeypatch):
    cursor = FakeCursor(error=psycopg2.Error("сбой запроса"))
    conn = use_fake_connection(monkeypatch, cursor)

    with pytest.raises(psycopg2.Error):
        load_experiments()

    assert cursor.closed
    assert conn.closed


def test_load_experiments_connection_error(monkeypatch):
    def fake_connection():
        raise psycopg2.OperationalError("нет сервера")

    monkeypatch.setattr(db, "get_connection", fake_connection)

    with pytest.raises(psycopg2.OperationalError):
        load_experiments()


def test_delete_experiment_removes_metrics_first(monkeypatch):
    cursor = FakeCursor()
    conn = use_fake_connection(monkeypatch, cursor)

    delete_experiment(5)

    assert "metrics" in cursor.queries[0][0]      # сначала метрики (внешний ключ)
    assert "experiments" in cursor.queries[1][0]  # потом сам запуск
    assert cursor.queries[0][1] == (5,)
    assert conn.committed
    assert conn.closed


def test_delete_experiment_rolls_back_on_error(monkeypatch):
    cursor = FakeCursor(error=psycopg2.Error("сбой удаления"))
    conn = use_fake_connection(monkeypatch, cursor)

    with pytest.raises(psycopg2.Error):
        delete_experiment(5)

    assert conn.rolled_back
    assert not conn.committed
    assert conn.closed
