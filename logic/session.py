"""Сессия: временные данные программы в session.json.

Программа запоминает, на чём остановился пользователь (таблица, колонка, модель,
порог), и при следующем запуске восстанавливает это. Пароли сюда не пишем никогда.

Пример файла:
{
  "last_user": "iskander",
  "users": {
    "iskander": {"table": {"kind": "example", "key": "titanic", "name": "Титаник"},
                 "target": "Survived", "model_index": 0, "threshold": 50}
  }
}
"""
import json
import os
from pathlib import Path

# Файл лежит в папке проекта, рядом с main.py
SESSION_FILE = Path(__file__).resolve().parent.parent / "session.json"


def load_session(path=SESSION_FILE):
    """Читает сессию. Файла нет (первый запуск) - возвращает пустую сессию."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)  # битый файл -> json.JSONDecodeError (это ValueError)
    except FileNotFoundError:
        return {"last_user": None, "users": {}}
    if not isinstance(data, dict) or not isinstance(data.get("users", {}), dict):
        raise ValueError("session.json повреждён: ожидался объект с полем users")
    data.setdefault("last_user", None)
    data.setdefault("users", {})
    return data


def save_session(data, path=SESSION_FILE):
    """Записывает сессию. Сначала во временный файл, потом подменяет старый:
    если программа упадёт посреди записи, старый session.json останется целым."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)  # подмена одним действием


def get_user_state(session, username):
    """Что запомнили для этого пользователя (пустой словарь, если ничего)."""
    return session["users"].get(username, {})


def set_user_state(session, username, state):
    """Запоминает состояние пользователя и делает его последним вошедшим."""
    session["users"][username] = state
    session["last_user"] = username
    return session
