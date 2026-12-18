"""Паспорт модели: JSON-файл с описанием модели, который лежит рядом с .joblib.

Файл .joblib человек прочитать не может. Паспорт показывает, на каких признаках
модель училась, что она угадывает и насколько хорошо - без него модель трудно
правильно использовать повторно.
"""
import json
from datetime import datetime
from pathlib import Path


def passport_path(model_path):
    """model.joblib -> model.json (та же папка, то же имя)."""
    return Path(model_path).with_suffix(".json")


def to_plain(value):
    """json не умеет записывать числа numpy (np.float64, np.int64).
    У таких чисел есть .item() - он возвращает обычный float или int."""
    if hasattr(value, "item"):
        return value.item()
    return str(value)  # всё остальное незнакомое записываем как текст


def save_passport(model_path, info):
    """Записывает словарь info в JSON рядом с моделью и возвращает путь к паспорту."""
    data = dict(info)  # копия, чтобы не менять словарь того, кто вызвал
    data["created"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    path = passport_path(model_path)
    # ensure_ascii=False - русские буквы останутся буквами, а не \u0413...
    # indent=2 - файл с отступами, его удобно читать глазами
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=to_plain)
    return path


def load_passport(model_path):
    """Читает паспорт модели. Если паспорта нет - возвращает None."""
    path = passport_path(model_path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)  # битый файл -> json.JSONDecodeError (это ValueError)
    if not isinstance(data, dict):
        raise ValueError("Паспорт модели повреждён: ожидался объект JSON")
    return data
