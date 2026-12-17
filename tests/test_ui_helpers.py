import json
import urllib.request

import pytest

from ui import app as ui_app
from ui.app import ask_ai, compare_with_baseline, format_metric


def test_format_metric_rounds_to_three_digits():
    assert format_metric(0.12345) == "0.123"


def test_format_metric_none_and_nan_show_dash():
    assert format_metric(None) == "—"
    assert format_metric(float("nan")) == "—"


def test_compare_with_baseline_better():
    assert compare_with_baseline({"accuracy": 0.73, "baseline": 0.676})[0] == "лучше угадывания"


def test_compare_with_baseline_worse():
    assert compare_with_baseline({"accuracy": 0.65, "baseline": 0.676})[0] == "хуже угадывания"


def test_compare_with_baseline_same():
    assert compare_with_baseline({"accuracy": 0.676, "baseline": 0.676})[0] == "как угадывание"


def test_compare_with_baseline_without_baseline():
    # у старых запусков в БД нет baseline
    assert compare_with_baseline({"accuracy": 0.7})[0] == "—"


def test_ask_ai_requires_https(monkeypatch):
    monkeypatch.setattr(ui_app, "AI_URL", "http://example.com/v1/chat/completions")

    with pytest.raises(ValueError):
        ask_ai([{"role": "user", "content": "привет"}], "вкладка «Обучение»")


class FakeResponse:
    """Ненастоящий ответ сервера: отдаёт готовый JSON, как настоящий сервис ИИ."""

    def read(self):
        answer = {"choices": [{"message": {"content": "  Recall - доля найденных единиц.  "}}]}
        return json.dumps(answer).encode("utf-8")

    def __enter__(self):  # нужно, чтобы работал with urlopen(...) as response
        return self

    def __exit__(self, *args):
        return False


def test_ask_ai_sends_short_history_and_returns_text(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent["body"] = json.loads(request.data)  # что программа отправила бы в интернет
        return FakeResponse()

    monkeypatch.setattr(ui_app, "AI_URL", "https://example.com/v1/chat/completions")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    messages = [{"role": "user", "content": f"вопрос {i}"} for i in range(10)]

    answer = ask_ai(messages, "вкладка «История»")

    assert answer == "Recall - доля найденных единиц."            # пробелы обрезаны
    assert sent["body"]["messages"][0]["role"] == "system"         # первым идут правила
    assert len(sent["body"]["messages"]) == 1 + ui_app.AI_HISTORY  # только последние сообщения
    assert sent["body"]["messages"][-1]["content"] == "вопрос 9"
    assert sent["body"]["max_tokens"] == ui_app.AI_MAX_TOKENS
