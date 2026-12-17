"""Общие заготовки для тестов. pytest сам находит этот файл и даёт его фикстуры всем тестам."""
import pytest

import database.db as db


class FakeCursor:
    """Ненастоящий курсор: запоминает запросы и отдаёт заранее заданные ответы.

    rows      - что вернёт fetchall();
    one       - список ответов для fetchone() по очереди (как будто запросов было несколько);
    rowcount  - сколько строк «изменил» UPDATE;
    error     - ошибка, которую выбросит execute (имитация сбоя базы).
    """

    def __init__(self, rows=None, one=None, rowcount=1, error=None):
        self.rows = rows or []
        self.one = list(one or [])
        self.rowcount = rowcount
        self.error = error
        self.queries = []
        self.closed = False

    def execute(self, query, params=None):
        if self.error:
            raise self.error
        self.queries.append((query, params))

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.one.pop(0) if self.one else None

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


@pytest.fixture
def fake_db(monkeypatch):
    """Подменяет get_connection: тесты базы работают без PostgreSQL.

    Использование в тесте: conn, cur = fake_db(one=[(7,)])
    """

    def make(**kwargs):
        cursor = FakeCursor(**kwargs)
        conn = FakeConnection(cursor)
        monkeypatch.setattr(db, "get_connection", lambda: conn)
        return conn, cursor

    return make
