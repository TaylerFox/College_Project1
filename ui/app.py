"""
ML Studio: интерфейс проекта на PyQt5.

Разделы в меню слева:
  1. «Данные»                - таблица до обучения: колонки, пропуски, баланс классов.
  2. «Обучение»              - три режима: «Без кода», «С кодом», «Готовые модели»;
                               автопоиск лучшего способа и прогноз на своём примере.
  3. «История и сравнение»   - сохранённые запуски из PostgreSQL; отмеченные можно сравнить.
  4. «Документация»          - справка по моделям и метрикам.
  5. «Настройки»             - значения по умолчанию, статус базы и ИИ.
Справа у края окна - кнопка «Спросить ИИ», она открывает выезжающую панель.

Слой интерфейса: использует logic.core и database.db, а они о нём не знают.
Запуск: python main.py
"""

import contextlib
import getpass
import io
import json
import logging
import math
import pickle
import traceback
import types
import urllib.error
import urllib.request

import joblib
import pandas as pd
import psycopg2
from PyQt5.QtCore import (
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    Qt,
    QThread,
    pyqtSignal,
)
from PyQt5.QtGui import QColor, QFont, QKeySequence, QPainter, QPolygon, QRegion
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QShortcut,
    QSlider,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config
from database.db import delete_experiment, load_experiments, save_experiment
from logic.core import (
    check_data,
    find_best_model,
    grid_search,
    load_data,
    make_binary_target,
    predict_one,
    split_data,
    threshold_report,
)

logger = logging.getLogger(__name__)

TITANIC_URL = "https://raw.githubusercontent.com/pandas-dev/pandas/main/doc/data/titanic.csv"

# Готовые наборы данных для выпадающего списка: (текст в списке, ключ).
# Титаник скачивается по ссылке, остальные отдаёт load_example(ключ) из logic/core.py.
EXAMPLES = [
    ("Титаник - выживет ли пассажир", "titanic"),
    ("Рак груди - опухоль доброкачественная?", "breast_cancer"),
    ("Ирисы - вид цветка (3 класса)", "iris"),
    ("Вино - сорт вина (3 класса)", "wine"),
    ("Цифры - рукописная цифра 0–9", "digits"),
    ("Диабет - насколько болезнь усилится за год", "diabetes"),
    ("Жильё Калифорнии - цена дома (нужен интернет, 20 000 строк)", "california_housing"),
]
EXAMPLE_HINT = "Готовые датасеты…"


def make_example_box(on_pick):
    """Выпадающий список примеров. on_pick(ключ, название) вызывается при выборе."""
    box = QComboBox()
    box.addItem(EXAMPLE_HINT)  # первая строка - подсказка, а не датасет
    for text, key in EXAMPLES:
        box.addItem(text, key)

    def picked(index):
        if index == 0:
            return
        on_pick(box.itemData(index), box.itemText(index).split(" - ")[0])
        box.setCurrentIndex(0)  # возвращаем подсказку, чтобы тот же пример можно было выбрать снова

    # activated срабатывает только когда выбирает человек, а не когда код меняет индекс
    box.activated.connect(picked)
    return box

# ---------------------------------------------------------------------------
# Настройки ИИ. Значения берутся из config.py, которого нет в git.
# getattr(модуль, "имя", значение_по_умолчанию) не падает, если в config.py
# такой переменной нет: тогда кнопка просто скажет, что ключ не подключён.
# ---------------------------------------------------------------------------
AI_URL = getattr(config, "AI_URL", "")
AI_KEY = getattr(config, "AI_KEY", "")
AI_MODEL = getattr(config, "AI_MODEL", "")
AI_MAX_TOKENS = 300    # длина ответа: меньше токенов - дешевле
AI_HISTORY = 6         # сколько последних сообщений отправлять, а не всю переписку
AI_DAILY_LIMIT = 20    # вопросов за один запуск программы
AI_SYSTEM_PROMPT = (
    "Ты помощник в учебном приложении ML Studio для бинарной классификации на scikit-learn. "
    "Отвечай по-русски, кратко (до 5 предложений), простыми словами, с примером, если нужно. "
    "Темы: машинное обучение, метрики, выбор модели, ошибки Python в этом приложении. "
    "На вопросы не по теме вежливо отвечай, что помогаешь только с ML Studio."
)

# Модели для режима «Без кода».
# (заголовок, подпись, имя для БД, как создать модель, сетка GridSearchCV, строка импорта для кода)
# Ключи сетки начинаются с имени шага пайплайна: make_pipeline называет шаг
# по имени класса маленькими буквами, например "logisticregression".
# lambda нужна, чтобы при каждом обучении создавать НОВУЮ модель.
MODELS = [
    ("Простой", "логистическая регрессия", "logreg",
     lambda: LogisticRegression(),
     {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10, 100]},
     "from sklearn.linear_model import LogisticRegression"),
    ("По соседям", "KNN", "knn",
     lambda: KNeighborsClassifier(),
     {"kneighborsclassifier__n_neighbors": [3, 5, 7, 9]},
     "from sklearn.neighbors import KNeighborsClassifier"),
    ("Дерево решений", "вопросы «да / нет»", "tree",
     lambda: DecisionTreeClassifier(random_state=4),
     {"decisiontreeclassifier__max_depth": [2, 3, 5, None]},
     "from sklearn.tree import DecisionTreeClassifier"),
    ("Случайный лес", "много деревьев", "forest",
     lambda: RandomForestClassifier(random_state=4),
     {"randomforestclassifier__n_estimators": [50, 100]},
     "from sklearn.ensemble import RandomForestClassifier"),
]
# Имя в БД -> понятное название (для Истории и Сравнения)
MODEL_TITLES = {name: title for title, _sub, name, *_rest in MODELS}
# Имя в БД -> вся строка из MODELS (нужно, когда способ выбрал автопоиск)
MODEL_BY_NAME = {entry[2]: entry for entry in MODELS}
AUTO_TEXT = "Найти лучший автоматически"
MIN_CLASS_ROWS = 10  # значение реже этого не предлагаем как «1»: в тест попадёт 1–2 строки
MIN_TEST_EXAMPLES = 5  # если в тесте меньше примеров класса - результат ненадёжен


def plural(count, one, few, many):
    """plural(1, "строка", "строки", "строк") -> "1 строка"; 3 -> "3 строки"; 5 -> "5 строк"."""
    if count % 10 == 1 and count % 100 != 11:
        return f"{count} {one}"
    if 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14:
        return f"{count} {few}"
    return f"{count} {many}"


def short_params(params):
    """{"randomforestclassifier__n_estimators": 100} -> "n_estimators = 100"."""
    if not params:
        return "по умолчанию"
    return ", ".join(f"{key.split('__')[-1]} = {value}" for key, value in params.items())

# Метрики, которые показываем в Истории и Сравнении: (ключ в БД, название, пояснение)
METRIC_ROWS = [
    ("accuracy", "Accuracy", "доля верных ответов"),
    ("recall", "Recall", "нашла класс 1"),
    ("precision", "Precision", "точность ответа «1»"),
    ("specificity", "Specificity", "узнала класс 0"),
    ("cv_score", "Кросс-валидация", "среднее по 5 частям"),
]

CODE_TEMPLATE = '''from logic.core import load_data, split_data, grid_search, threshold_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

url = "https://raw.githubusercontent.com/pandas-dev/pandas/main/doc/data/titanic.csv"
df = load_data(url)
df = df[["Pclass", "Age", "SibSp", "Parch", "Fare", "Survived"]]
x_train, x_test, y_train, y_test = split_data(df, "Survived")

pipe = make_pipeline(StandardScaler(), LogisticRegression())
grid = {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10, 100]}
result = grid_search(pipe, x_train, y_train, grid)
print("Лучшие параметры:", result["best_params"], "CV:", round(result["best_score"], 3))

y_prob = result["grid"].predict_proba(x_test)
print(threshold_report(y_test, y_prob, threshold=0.5))
'''

# Статьи для вкладки «Документация»: заголовок -> HTML.
# QTextBrowser понимает простой HTML: заголовки, абзацы, списки, таблицы.
DOCS = {
    "Как устроен ML Studio": """
<h2>Как устроен ML Studio</h2>
<p>Приложение учит модель угадывать ответ «да / нет» по таблице. Пример - Титаник:
выжил пассажир или нет.</p>
<ul>
<li><b>Данные</b> - посмотреть таблицу до обучения: колонки, пропуски, баланс классов.</li>
<li><b>Обучение</b> - выбрать способ (или «Найти лучший автоматически») и посмотреть результат.</li>
<li><b>История и сравнение</b> - сохранённые запуски из PostgreSQL; отмеченные можно сравнить.</li>
<li><b>Настройки</b> - значения по умолчанию, статус базы и ИИ.</li>
</ul>
<p>Архитектура - монолит: одна программа, один процесс. Интерфейс в <code>ui/app.py</code>,
логика в <code>logic/core.py</code>, работа с базой в <code>database/db.py</code>.</p>""",

    "Логистическая регрессия": """
<h2>Логистическая регрессия <span style="color:#FDBA74">- «Простой»</span></h2>
<p>Модель считает для каждого примера вероятность от 0 до 1. Если вероятность выше порога,
ответ - «1». Каждый признак получает вес: чем он больше, тем сильнее влияет на ответ.</p>
<p><b style="color:#A7F3C0">Когда брать:</b> нужен быстрый первый результат, важно объяснить ответ,
данных немного.</p>
<p><b style="color:#FDBA74">Когда не стоит:</b> связь признаков с ответом сложная,
не «чем больше, тем лучше».</p>
<p><b>Настройка C.</b> Маленькое C - модель осторожная и простая. Большое C - модель подгоняется
под данные и может их запомнить вместо того, чтобы учиться.</p>""",

    "По соседям (KNN)": """
<h2>По соседям (KNN)</h2>
<p>Чтобы ответить про новый пример, модель ищет k самых похожих примеров из обучающей таблицы
и отвечает так, как ответило большинство из них.</p>
<p><b style="color:#A7F3C0">Когда брать:</b> похожие объекты обычно в одном классе.</p>
<p><b style="color:#FDBA74">Когда не стоит:</b> данных очень много (поиск соседей медленный)
или признаки в разных масштабах без масштабирования.</p>
<p><b>Настройка n_neighbors</b> - сколько соседей спрашивать. Мало - модель нервная,
много - слишком усредняет.</p>""",

    "Дерево решений": """
<h2>Дерево решений</h2>
<p>Модель задаёт цепочку вопросов «да / нет», например «Класс билета = 3?», «Возраст &lt; 10?»,
и по ответам приходит к решению.</p>
<p><b style="color:#A7F3C0">Когда брать:</b> хочется увидеть понятные правила «если… то…».</p>
<p><b style="color:#FDBA74">Когда не стоит:</b> глубокое дерево легко запоминает обучающие данные
(переобучение).</p>
<p><b>Настройка max_depth</b> - сколько вопросов подряд можно задать.</p>""",

    "Случайный лес": """
<h2>Случайный лес</h2>
<p>Много деревьев, каждое учится на немного разных данных. Ответ - то, за что проголосовало
большинство деревьев.</p>
<p><b style="color:#A7F3C0">Когда брать:</b> нужна точность выше, чем у одного дерева.</p>
<p><b style="color:#FDBA74">Когда не стоит:</b> нужно простое объяснение каждого ответа.</p>
<p><b>Настройка n_estimators</b> - сколько деревьев в лесу.</p>""",

    "Метрики": """
<h2>Метрики</h2>
<p>Матрица ошибок: <code>[[tn, fp], [fn, tp]]</code>. Строка - правильный ответ,
столбец - ответ модели.</p>
<ul>
<li><b>Accuracy</b> = (tp + tn) / все - доля верных ответов.</li>
<li><b>Recall</b> = tp / (tp + fn) - сколько настоящих «1» модель нашла.</li>
<li><b>Precision</b> = tp / (tp + fp) - как часто ответ «1» верный.</li>
<li><b>Specificity</b> = tn / (tn + fp) - сколько настоящих «0» модель узнала.</li>
</ul>
<p>Если знаменатель равен нулю, метрика - <code>nan</code> (посчитать нельзя).</p>
<p><b>Простое угадывание</b> (DummyClassifier) всем отвечает самым частым классом.
Модель имеет смысл, только если она его обгоняет.</p>""",

    "Порог уверенности": """
<h2>Порог уверенности</h2>
<p>Модель выдаёт вероятность класса 1 (<code>predict_proba</code>). Ответ «1» - когда
вероятность <b>больше или равна</b> порогу.</p>
<ul>
<li>Порог ниже - модель чаще говорит «1»: recall растёт, specificity падает.</li>
<li>Порог выше - модель осторожнее: recall падает, specificity растёт.</li>
</ul>""",

    "Кросс-валидация": """
<h2>Кросс-валидация</h2>
<p>Обучающие данные делятся на 5 частей. Модель 5 раз учится на четырёх частях
и проверяется на пятой. Среднее из пяти оценок надёжнее одной проверки,
особенно когда данных мало.</p>
<p>GridSearchCV использует кросс-валидацию, чтобы выбрать лучшие настройки.</p>""",

    "Какую модель выбрать": """
<h2>Какую модель выбрать</h2>
<table border="1" cellpadding="8" cellspacing="0" style="border-color:#232B36">
<tr><th>Способ</th><th>Скорость</th><th>Понятность</th><th>Хорошо подходит, когда…</th></tr>
<tr><td>Простой</td><td>быстро</td><td>высокая</td><td>нужен базовый результат и объяснение</td></tr>
<tr><td>По соседям</td><td>медленно на больших данных</td><td>средняя</td>
<td>похожие объекты в одном классе</td></tr>
<tr><td>Дерево решений</td><td>быстро</td><td>высокая</td><td>нужны правила «если… то…»</td></tr>
<tr><td>Случайный лес</td><td>средне</td><td>низкая</td><td>нужна точность выше, чем у дерева</td></tr>
</table>""",
}

# Стили, как CSS. objectName (#имя) позволяет красить отдельные виджеты.
STYLE = """
QWidget { color: #E6EAF0; font-family: "Segoe UI"; font-size: 10pt; }
QMainWindow, QWidget#page { background: #11161D; }
QLabel#brand { color: #F97316; font-weight: 700; font-size: 12pt; padding: 0 12px; }
QLabel#user { color: #9AA5B4; font-size: 9pt; padding: 6px 12px 0 12px; }
QGroupBox, QFrame#card { background: #161C25; border: 1px solid #232B36; border-radius: 10px; }
QGroupBox { margin-top: 14px; padding: 18px 12px 12px 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; color: #F97316; }
QLabel { background: transparent; }
QLabel#hint, QLabel#small { color: #9AA5B4; font-size: 9pt; }
QLabel#caption { color: #9AA5B4; font-size: 9pt; font-weight: 600; }
QLabel#headline { font-size: 18pt; font-weight: 700; }
QLabel#title { font-size: 16pt; font-weight: 700; }
QLabel#stat { background: #0B0F14; border: 1px solid #232B36; border-radius: 8px; padding: 10px; font-size: 12pt; }
QPushButton { background: #232B36; border: 1px solid #364152; border-radius: 6px; padding: 8px 12px; }
QPushButton:hover { border-color: #F97316; }
QPushButton:disabled { color: #5B6472; }
QPushButton:checked { background: #2A1A0E; border: 2px solid #F97316; }
QPushButton#primary { background: #F97316; color: #1A0E04; font-weight: 700; border: 0; padding: 12px; }
QPushButton#danger { background: transparent; color: #FCA5A5; border: 1px solid #7F1D1D; }
QPushButton#link { background: transparent; border: 0; color: #FDBA74; text-decoration: underline; }
QPushButton#segment { background: #161C25; color: #C3CBD6; border: 1px solid #364152; border-radius: 16px; padding: 8px 18px; }
QPushButton#segment:checked { background: #F97316; color: #1A0E04; border: 1px solid #F97316; }
QComboBox, QPlainTextEdit, QListWidget, QLineEdit, QDoubleSpinBox {
    background: #0B0F14; border: 1px solid #364152; border-radius: 6px; padding: 6px; }
QPlainTextEdit#mono, QListWidget#mono { font-family: Consolas, monospace; }
QListWidget#nav { background: transparent; border: 0; }
QListWidget#nav::item { padding: 8px; border-radius: 6px; }
QListWidget#nav::item:selected { background: #232B36; color: #FFFFFF; }
QTableWidget { background: #161C25; border: 1px solid #232B36; border-radius: 10px; gridline-color: #232B36; }
QTableWidget::item:selected { background: #2A1A0E; color: #FFFFFF; }
QHeaderView, QTableCornerButton::section { background: #0B0F14; border: 0; }
QHeaderView::section { background: #0B0F14; color: #9AA5B4; border: 0; border-bottom: 1px solid #232B36; padding: 8px; }
QTextBrowser { background: #161C25; border: 1px solid #232B36; border-radius: 10px; padding: 12px; }
QProgressBar { background: #0B0F14; border: 0; border-radius: 5px; max-height: 10px; }
QProgressBar::chunk { background: #4ADE80; border-radius: 5px; }
QFrame#aipanel { background: #161C25; border-left: 1px solid #364152; }
QStatusBar { background: #0B0F14; color: #9AA5B4; }
QSlider::groove:horizontal { height: 4px; background: #364152; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #F97316; border-radius: 2px; }
QSlider::handle:horizontal { background: #F97316; width: 16px; margin: -6px 0; border-radius: 8px; }
/* Выпадающий список у QComboBox: без этого Qt рисует его белым, а текст у нас светлый */
QComboBox QAbstractItemView { background: #0B0F14; color: #E6EAF0; border: 1px solid #364152;
    outline: 0; padding: 4px; selection-background-color: #F97316; selection-color: #1A0E04; }
QComboBox QAbstractItemView::item { min-height: 30px; padding: 0 8px; }
QFrame#sidebar { background: #0B0F14; border-right: 1px solid #232B36; }
QPushButton#navbtn { background: transparent; border: 0; border-radius: 8px; color: #C3CBD6;
    text-align: left; padding: 10px 12px; }
QPushButton#navbtn:hover { background: #161C25; }
QPushButton#navbtn:checked { background: #2A1A0E; border: 0; color: #FFFFFF; font-weight: 600; }
QLabel#bignum { color: #F97316; font-size: 40pt; font-weight: 700; }
QLabel#field { color: #9AA5B4; font-size: 9pt; }
QPushButton#toggle { background: transparent; border: 0; color: #C3CBD6; font-weight: 600;
    text-align: left; padding: 6px 0; }
QPushButton#toggle:checked { background: transparent; border: 0; }
QFrame#actionbar { background: #161C25; border: 1px solid #F97316; border-radius: 10px; }
"""


def page_widget():
    """Пустой виджет с тёмным фоном из STYLE (без WA_StyledBackground фон не рисуется)."""
    widget = QWidget()
    widget.setObjectName("page")
    widget.setAttribute(Qt.WA_StyledBackground, True)
    return widget


def format_metric(value):
    """Число с тремя знаками или «—», если метрики нет или она nan."""
    if value is None or math.isnan(value):  # nan - «не число», посчитать не удалось
        return "—"
    return f"{value:.3f}"


def compare_with_baseline(metrics):
    """Возвращает (текст, цвет): лучше / как / хуже простого угадывания."""
    accuracy = metrics.get("accuracy")
    baseline = metrics.get("baseline")
    if accuracy is None or baseline is None:
        return "—", "#9AA5B4"
    if accuracy > baseline + 0.001:
        return "лучше угадывания", "#86EFAC"
    if accuracy < baseline - 0.001:
        return "хуже угадывания", "#FCA5A5"
    return "как угадывание", "#FDE68A"


# ===========================================================================
# Рисованные виджеты
# ===========================================================================
class DotsWidget(QWidget):
    """Рисует квадратики: зелёный - модель угадала, оранжевый - ошиблась."""

    SIZE = 18  # сторона квадратика в пикселях
    GAP = 4    # расстояние между квадратиками

    def __init__(self):
        super().__init__()
        self.colors = []

    def set_dots(self, correct, wrong):
        self.colors = [QColor("#4ADE80")] * correct + [QColor("#C2410C")] * wrong
        step = self.SIZE + self.GAP
        per_row = max(1, self.width() // step)
        rows = (len(self.colors) + per_row - 1) // per_row  # деление с округлением вверх
        self.setMinimumHeight(rows * step)
        self.update()  # просим Qt перерисовать виджет, он вызовет paintEvent

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(Qt.NoPen)
        step = self.SIZE + self.GAP
        per_row = max(1, self.width() // step)
        for i, color in enumerate(self.colors):
            row, col = divmod(i, per_row)  # номер строки и столбца для i-го квадратика
            painter.setBrush(color)
            painter.drawRoundedRect(col * step, row * step, self.SIZE, self.SIZE, 4, 4)


class BarChart(QWidget):
    """Горизонтальные полоски для сравнения accuracy: [(подпись, значение, цвет), ...]."""

    ROW = 40  # высота одной строки

    def __init__(self):
        super().__init__()
        self.bars = []

    def set_bars(self, bars):
        self.bars = bars
        self.setMinimumHeight(len(bars) * self.ROW)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        width = self.width()
        for i, (label, value, color) in enumerate(self.bars):
            top = i * self.ROW
            painter.setPen(QColor("#E6EAF0"))
            painter.drawText(0, top, width, 18, Qt.AlignLeft, label)
            painter.drawText(0, top, width, 18, Qt.AlignRight, f"{value:.3f}")
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#0B0F14"))
            painter.drawRoundedRect(0, top + 20, width, 12, 4, 4)
            painter.setBrush(QColor(color))
            painter.drawRoundedRect(0, top + 20, int(width * value), 12, 4, 4)


class AskAiButton(QPushButton):
    """Вертикальная кнопка-трапеция у правого края окна.

    В стилях Qt нет clip-path, поэтому форму рисуем сами в paintEvent,
    а setMask делает так, что нажимается только сама трапеция.
    """

    BEVEL = 12  # насколько скошены углы со стороны окна

    def __init__(self):
        super().__init__("Спросить ИИ")
        self.setFixedSize(32, 150)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Спросить ИИ")

    def shape(self):
        # Точки трапеции по часовой стрелке. Длинная сторона - справа, у края окна.
        w, h, b = self.width(), self.height(), self.BEVEL
        return QPolygon([QPoint(0, b), QPoint(w, 0), QPoint(w, h), QPoint(0, h - b)])

    def resizeEvent(self, event):
        self.setMask(QRegion(self.shape()))
        super().resizeEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#FB923C" if self.underMouse() else "#F97316"))
        painter.drawPolygon(self.shape())

        # Текст сверху вниз: переносим начало координат в центр и поворачиваем на 90°
        painter.setPen(QColor("#1A0E04"))
        font = QFont(self.font())
        font.setBold(True)
        font.setPointSize(9)
        painter.setFont(font)
        painter.translate(self.width() / 2, self.height() / 2)
        painter.rotate(90)
        painter.drawText(-self.height() // 2, -self.width() // 2,
                         self.height(), self.width(), Qt.AlignCenter, self.text())


# ===========================================================================
# Вкладка «Обучение» → «Без кода»
# ===========================================================================
class NoCodeTab(QWidget):
    """Загрузка таблицы, выбор модели кнопками, понятный результат."""

    def __init__(self, show_status, on_saved, on_show_code):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.show_status = show_status    # строка статуса главного окна
        self.on_saved = on_saved          # вызвать после сохранения в БД (обновить Историю)
        self.on_show_code = on_show_code  # открыть код запуска в режиме «С кодом»

        self.df = None            # загруженная таблица (только числовые столбцы)
        self.source = None        # откуда загрузили (путь или URL) - для кода запуска
        self.last_model = None    # последняя обученная модель
        self.last_metrics = None  # её метрики для БД
        self.last_name = None     # её имя для БД
        self.auto_results = []    # результаты автопоиска: все 4 способа
        self.table_name = ""
        self.example_key = None   # ключ встроенного примера sklearn, если таблица оттуда
        self.last_positive = None  # что считали «1» при последнем обучении
        self.last_cut = None       # или порог, если колонка числовая
        self.on_data_changed = None  # главное окно подставит сюда функцию раздела «Данные»
        self.feature_values = None  # обучающие признаки - для прогноза на своём примере

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.build_toolbar())
        layout.addWidget(self.build_advanced())
        layout.addWidget(self.build_result(), 1)

    # ---------- верх: таблица, цель, способ и «Обучить» в одну строку ----------
    @staticmethod
    def field(caption, *widgets):
        """Подпись сверху и виджеты под ней - одна «колонка» панели."""
        column = QVBoxLayout()
        column.setSpacing(4)
        label = QLabel(caption)
        label.setObjectName("field")
        column.addWidget(label)
        for widget in widgets:
            column.addWidget(widget)
        column.addStretch()
        return column

    def build_toolbar(self):
        card = QFrame()
        card.setObjectName("card")
        row = QHBoxLayout(card)
        row.setSpacing(14)

        # 1. Таблица: имя файла и две кнопки
        self.file_label = QLabel("Файл не выбран")
        open_btn = QPushButton("Открыть CSV…")
        open_btn.clicked.connect(self.open_file)
        example_box = make_example_box(self.load_example)
        file_buttons = QWidget()
        buttons = QHBoxLayout(file_buttons)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(open_btn)
        buttons.addWidget(example_box, 1)

        # 2. Что угадываем. Если в колонке больше двух значений, ниже появится
        #    вопрос, что считать «1» (выбор значения или порог).
        self.target_box = QComboBox()
        self.target_box.currentTextChanged.connect(self.update_target_options)
        self.positive_label = QLabel("Какое значение считать «1»:")
        self.positive_label.setObjectName("field")
        self.positive_box = QComboBox()
        self.threshold_value_label = QLabel("«1», если значение больше:")
        self.threshold_value_label.setObjectName("field")
        self.threshold_box = QDoubleSpinBox()
        self.threshold_box.setDecimals(2)
        self.threshold_box.setButtonSymbols(QDoubleSpinBox.NoButtons)
        for widget in (self.positive_label, self.positive_box,
                       self.threshold_value_label, self.threshold_box):
            widget.hide()

        # 3. Способ: выпадающий список вместо четырёх кнопок
        self.model_box = QComboBox()
        self.model_box.addItem(AUTO_TEXT)  # индекс 0, поэтому способ из MODELS = индекс - 1
        for title, subtitle, *_rest in MODELS:
            self.model_box.addItem(f"{title} ({subtitle})")
        self.model_box.setCurrentIndex(1)  # по умолчанию «Простой»

        # Кнопка «Настройки» показывает и прячет панель с галочками и ползунком
        self.settings_btn = QPushButton("Настройки")
        self.settings_btn.setCheckable(True)
        self.settings_btn.toggled.connect(lambda on: self.advanced.setVisible(on))
        train_btn = QPushButton("▶  Обучить")
        train_btn.setObjectName("primary")
        train_btn.clicked.connect(self.train)

        row.addLayout(self.field("Таблица", self.file_label, file_buttons), 3)
        row.addLayout(self.field("Что угадываем", self.target_box, self.positive_label,
                                 self.positive_box, self.threshold_value_label,
                                 self.threshold_box), 2)
        row.addLayout(self.field("Способ", self.model_box), 2)
        row.addLayout(self.field(" ", self.settings_btn))
        row.addLayout(self.field(" ", train_btn))
        return card

    # ---------- скрытая панель: дополнительные настройки ----------
    def build_advanced(self):
        self.advanced = QFrame()
        self.advanced.setObjectName("card")
        box = QHBoxLayout(self.advanced)
        box.setSpacing(24)

        self.auto_check = QCheckBox("Подобрать настройки автоматически")
        self.auto_check.setChecked(True)
        self.scale_check = QCheckBox("Привести числа к одному масштабу")
        self.scale_check.setChecked(True)
        checks = QVBoxLayout()
        checks.addWidget(self.auto_check)
        checks.addWidget(self.scale_check)

        # QSlider умеет только целые числа, поэтому шкала 5-95, а порог = значение / 100
        self.threshold_label = QLabel()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(5, 95)
        self.slider.setSingleStep(5)
        self.slider.setValue(50)
        self.slider.valueChanged.connect(self.update_threshold_label)
        self.update_threshold_label(50)
        hint = QLabel("Выше - модель реже отвечает «класс 1», зато ошибается реже.")
        hint.setObjectName("hint")
        slider_box = QVBoxLayout()
        slider_box.addWidget(self.threshold_label)
        slider_box.addWidget(self.slider)
        slider_box.addWidget(hint)

        box.addLayout(checks)
        box.addLayout(slider_box, 1)
        self.advanced.hide()  # по умолчанию спрятана, чтобы не перегружать экран
        return self.advanced

    # ---------- результат: крупная цифра, точки, вывод, подробности ----------
    def build_result(self):
        card = QFrame()
        card.setObjectName("card")
        box = QVBoxLayout(card)
        box.setSpacing(12)

        self.big_label = QLabel("—")
        self.big_label.setObjectName("bignum")
        self.sub_label = QLabel("Загрузите таблицу и нажмите «Обучить»")
        self.sub_label.setObjectName("small")
        number = QVBoxLayout()
        number.addWidget(self.big_label)
        number.addWidget(self.sub_label)
        number.addStretch()
        self.dots = DotsWidget()
        top = QHBoxLayout()
        top.addLayout(number)
        top.addSpacing(24)
        top.addWidget(self.dots, 1)

        self.verdict = QLabel("")
        self.verdict.setWordWrap(True)
        self.verdict.hide()

        # Рейтинг способов - виден только после «Найти лучший автоматически»
        self.board = QTableWidget(0, 5)
        self.board.setHorizontalHeaderLabels(["Место", "Способ", "Лучшие настройки", "Оценка CV", "На тесте"])
        self.board.verticalHeader().hide()
        self.board.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.board.setSelectionMode(QAbstractItemView.NoSelection)
        self.board.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.board.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.board.setFixedHeight(190)
        self.board_note = QLabel("Каждый способ подобран через GridSearchCV, лучший выбран по оценке "
                                 "кросс-валидации (CV). Тест в выборе не участвует - он честная проверка.")
        self.board_note.setObjectName("hint")
        self.board_note.setWordWrap(True)
        self.board.hide()
        self.board_note.hide()

        # «Подробнее» раскрывает карточки и метрики - для тех, кому интересно
        self.details_btn = QPushButton("Подробнее о результате ▸")
        self.details_btn.setObjectName("toggle")
        self.details_btn.setCheckable(True)
        self.details_btn.setEnabled(False)
        self.details_btn.toggled.connect(self.toggle_details)
        self.details = QWidget()
        details_box = QVBoxLayout(self.details)
        details_box.setContentsMargins(0, 0, 0, 0)
        self.legend = QLabel("")
        self.legend.setObjectName("small")
        stats = QHBoxLayout()
        self.found_label = QLabel("—")
        self.found_label.setObjectName("stat")
        self.recognized_label = QLabel("—")
        self.recognized_label.setObjectName("stat")
        stats.addWidget(self.found_label)
        stats.addWidget(self.recognized_label)
        self.metrics_label = QLabel("")
        self.metrics_label.setObjectName("small")
        details_box.addWidget(self.legend)
        details_box.addLayout(stats)
        details_box.addWidget(self.metrics_label)
        self.details.hide()

        actions = QHBoxLayout()
        self.save_btn = QPushButton("Сохранить")
        self.save_btn.clicked.connect(self.save_to_db)
        self.export_btn = QPushButton("Скачать модель")
        self.export_btn.clicked.connect(self.export_model)
        self.save_all_btn = QPushButton("Сохранить все 4")
        self.save_all_btn.clicked.connect(self.save_all_to_db)
        self.save_all_btn.hide()
        self.predict_btn = QPushButton("Попробовать на своём примере")
        self.predict_btn.clicked.connect(self.open_predict)
        self.code_btn = QPushButton("Показать код →")
        self.code_btn.setObjectName("link")
        self.code_btn.clicked.connect(self.show_code)
        for btn in (self.save_btn, self.export_btn, self.predict_btn, self.code_btn):
            btn.setEnabled(False)  # пока нет модели, кнопки выключены
        actions.addWidget(self.save_btn)
        actions.addWidget(self.save_all_btn)
        actions.addWidget(self.export_btn)
        actions.addWidget(self.predict_btn)
        actions.addStretch()
        actions.addWidget(self.code_btn)

        box.addLayout(top)
        box.addWidget(self.board)
        box.addWidget(self.board_note)
        box.addWidget(self.verdict)
        box.addWidget(self.details_btn)
        box.addWidget(self.details)
        box.addStretch(1)  # всё свободное место уходит сюда, а не в точки
        box.addLayout(actions)
        return card

    def toggle_details(self, opened):
        self.details.setVisible(opened)
        self.details_btn.setText("Подробнее о результате ▾" if opened else "Подробнее о результате ▸")

    def update_threshold_label(self, value):
        self.threshold_label.setText(f"Уверенность для ответа «класс 1»: {value}%")

    def data_changed(self):
        target = self.target_box.currentText()
        # target_box.clear() при загрузке новой таблицы на миг даёт пустую строку "".
        # Такой колонки нет, поэтому ждём, пока в списке появится настоящая.
        if self.on_data_changed is None or self.df is None or target not in self.df.columns:
            return
        self.on_data_changed(self.df, self.table_name, target)

    # ---------- значения по умолчанию (их меняют в «Настройках») ----------
    def set_default_threshold(self, percent):
        self.slider.setValue(percent)

    def set_default_auto(self, checked):
        self.auto_check.setChecked(checked)

    def set_default_scale(self, checked):
        self.scale_check.setChecked(checked)

    # ---------- загрузка данных ----------
    def open_file(self):
        # getOpenFileName возвращает пару (путь, фильтр); фильтр нам не нужен
        path, _ = QFileDialog.getOpenFileName(self, "Выберите CSV", "", "CSV (*.csv)")
        if path:  # «Отмена» даёт пустую строку
            self.load_table(path, path.split("/")[-1])

    def load_table(self, path, name):
        """Таблица из файла или по ссылке (CSV)."""
        try:
            df = load_data(path)
        # load_data пробрасывает FileNotFoundError / PermissionError (это OSError)
        # и ошибки pandas (EmptyDataError, ParserError - это ValueError).
        # Нет интернета для примера - тоже OSError.
        except (OSError, ValueError) as err:
            logger.error("Не удалось загрузить: %s", err)
            QMessageBox.warning(self, "Не удалось загрузить", str(err))
            return
        self.example_key = None  # это не встроенный пример sklearn
        self.use_table(df, path, name)

    def load_example(self, key, name):
        """Пример из выпадающего списка: Титаник по ссылке, остальные - из sklearn."""
        if key == "titanic":
            self.load_table(TITANIC_URL, "titanic.csv")
            return
        try:
            # Импорт здесь, а не наверху: пока функции нет в core.py, остальное приложение работает
            from logic.core import load_example
        except ImportError:
            QMessageBox.information(self, "Нужна функция в logic/core.py",
                                    "Чтобы открыть встроенные датасеты sklearn, добавьте в logic/core.py "
                                    "функцию load_example(name) - она возвращает DataFrame, где ответ "
                                    "лежит в колонке «target».")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)  # «Жильё Калифорнии» скачивается пару секунд
        try:
            df = load_example(key)
        # Нет интернета - OSError, неизвестное имя или битые данные - ValueError / KeyError
        except (OSError, ValueError, KeyError) as err:
            logger.error("Не удалось загрузить пример %s: %s", key, err)
            QMessageBox.warning(self, "Не удалось загрузить", str(err))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.example_key = key
        self.use_table(df, key, name)

    def use_table(self, df, source, name):
        """Общая часть для файла и примера: оставляем числа и показываем таблицу."""
        numeric = df.select_dtypes(include="number")  # модели понимают только числа
        # Целый столбец, где все значения разные (например, PassengerId), - это номер строки,
        # а не признак. Дробные столбцы (рост, цена) не трогаем: там совпадения просто редки.
        id_columns = [col for col in numeric.columns
                      if pd.api.types.is_integer_dtype(numeric[col]) and numeric[col].nunique() == len(numeric)]
        numeric = numeric.drop(columns=id_columns)
        if numeric.shape[1] < 2:
            QMessageBox.warning(self, "Мало данных", "Нужно хотя бы два числовых столбца.")
            return

        self.df = numeric
        self.source = source
        self.table_name = name
        self.file_label.setText(f"{name} · {len(numeric)} строк · {numeric.shape[1]} числовых столбцов")
        self.target_box.clear()
        self.target_box.addItems(list(numeric.columns))
        if "Survived" in numeric.columns:
            self.target_box.setCurrentText("Survived")
        elif "target" in numeric.columns:  # так называют ответ датасеты sklearn
            self.target_box.setCurrentText("target")
        else:
            self.target_box.setCurrentIndex(numeric.shape[1] - 1)  # последний столбец

        self.data_changed()
        warnings = check_data(numeric, self.target_box.currentText())
        if warnings:
            self.show_status("Предупреждения: " + "; ".join(warnings))
        else:
            self.show_status(f"Загружено: {name}")


    def update_target_options(self, target):
        self.data_changed()
        for widget in (self.positive_label, self.positive_box,
                       self.threshold_value_label, self.threshold_box):
            widget.hide()
        if self.df is None or target not in self.df.columns:
            return

        col = self.df[target].dropna()
        if col.nunique() == 2:
            return  # уже два класса, ничего спрашивать не нужно
        if col.nunique() <= 10:
            # Немного значений (Pclass, SibSp): выбираем одно, остальные станут 0
            self.positive_box.clear()
            counts = col.value_counts().sort_index()  # значение -> сколько строк
            for value, count in counts.items():
                rest = len(col) - count  # строк, которые станут классом 0
                # Редкие значения не предлагаем: в тест попадёт 1–2 строки,
                # и по ним нельзя понять, хороша модель или ей повезло
                if count >= MIN_CLASS_ROWS and rest >= MIN_CLASS_ROWS:
                    self.positive_box.addItem(f"{value:g}  ({plural(count, 'строка', 'строки', 'строк')})", value)
            if self.positive_box.count() == 0:
                self.positive_label.setText(f"Ни одно значение не встречается {MIN_CLASS_ROWS}+ раз. "
                                            "Выберите другую колонку.")
            else:
                self.positive_label.setText("Какое значение считать «1»:")
            self.positive_label.show()
            self.positive_box.show()
        else:
            # Много значений (Age, Fare): делим по порогу, по умолчанию медиана
            self.threshold_box.setRange(float(col.min()), float(col.max()))
            self.threshold_box.setValue(float(col.median()))
            self.threshold_value_label.show()
            self.threshold_box.show()



    # ---------- обучение ----------
    def train(self):
        if self.df is None:
            QMessageBox.information(self, "Нет данных", "Сначала загрузите таблицу.")
            return

        target = self.target_box.currentText()
        threshold = self.slider.value() / 100
        auto = self.model_box.currentIndex() == 0  # «Найти лучший автоматически»

        positive = None
        cut = None
        if not self.positive_box.isHidden():
            if self.positive_box.count() == 0:
                QMessageBox.information(self, "Нечего угадывать",
                                        "В этой колонке нет значения, которое встречается достаточно часто. "
                                        "Выберите другую колонку в «Что угадываем».")
                return
            positive = self.positive_box.currentData()
        elif not self.threshold_box.isHidden():
            cut = self.threshold_box.value()

        # Поиск по всем способам занимает несколько секунд - показываем часики
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.show_status("Ищем лучший способ…" if auto else "Обучаем…")
        QApplication.processEvents()  # чтобы надпись успела появиться
        self.last_positive, self.last_cut = positive, cut  # нужны «Показать код»
        try:
            data = make_binary_target(self.df, target, positive=positive, threshold=cut)
            x_train, x_test, y_train, y_test = split_data(data, target)

            if auto:
                results = find_best_model(self.make_candidates(), x_train, y_train)
            else:
                results = [self.train_one(MODELS[self.model_box.currentIndex() - 1], x_train, y_train)]

            # Для каждого способа считаем метрики на тесте
            for result in results:
                y_prob = result["model"].predict_proba(x_test)
                result["report"] = threshold_report(y_test, y_prob, threshold)

            dummy = DummyClassifier(strategy="most_frequent")
            dummy.fit(x_train, y_train)
            baseline = dummy.score(x_test, y_test)
        # Ошибки, которые пробрасывают make_binary_target, split_data, grid_search и to_classes
        except (KeyError, ValueError, TypeError, IndexError) as err:
            logger.error("Ошибка обучения: %s", err)
            QMessageBox.critical(self, "Ошибка обучения", str(err))
            return
        finally:
            QApplication.restoreOverrideCursor()  # выполнится и при ошибке, и без неё

        for result in results:
            result["metrics"] = self.make_metrics(result, baseline)
        best = results[0]
        self.auto_results = results if auto else []
        self.last_model = best["model"]
        self.last_name = best["name"]
        self.last_metrics = best["metrics"]
        self.feature_values = x_train  # по ним прогноз подставит средние значения

        self.show_result(best["report"], baseline)
        self.show_board(results if auto else None)
        self.show_status(f"Лучший способ: {MODEL_TITLES[best['name']]}" if auto
                         else f"Обучено: {MODEL_TITLES[best['name']]}")

    def make_candidates(self):
        """Все способы из MODELS в виде (имя, pipeline, сетка) - для автопоиска."""
        candidates = []
        for _title, _sub, name, make_model, param_grid, _import in MODELS:
            candidates.append((name, self.make_pipe(make_model), param_grid))
        return candidates

    def make_pipe(self, make_model):
        if self.scale_check.isChecked():
            return make_pipeline(StandardScaler(), make_model())
        return make_pipeline(make_model())

    def train_one(self, entry, x_train, y_train):
        """Обучает один выбранный способ. Возвращает словарь как у find_best_model."""
        _title, _sub, name, make_model, param_grid, _import = entry
        pipe = self.make_pipe(make_model)
        if self.auto_check.isChecked():
            result = grid_search(pipe, x_train, y_train, param_grid)
            return {"name": name, "model": result["grid"].best_estimator_,
                    "best_params": result["best_params"], "cv_score": result["best_score"]}
        return {"name": name, "model": pipe.fit(x_train, y_train), "best_params": {}, "cv_score": None}

    @staticmethod
    def make_metrics(result, baseline):
        """Числа для БД: метрики теста, baseline и оценка CV, если она есть."""
        metrics = {k: float(v) for k, v in result["report"].items() if k != "matrix"}
        metrics["baseline"] = float(baseline)  # пригодится в Истории и Сравнении
        if result["cv_score"] is not None:
            metrics["cv_score"] = float(result["cv_score"])
        return metrics

    def show_board(self, results):
        """Таблица рейтинга после автопоиска. results=None - спрятать её."""
        visible = results is not None
        self.board.setVisible(visible)
        self.board_note.setVisible(visible)
        self.save_all_btn.setVisible(visible)
        if not visible:
            return
        best_title = MODEL_TITLES[results[0]["name"]]
        self.big_label.setText(f"{results[0]['report']['accuracy']:.0%}")
        self.sub_label.setText(f"лучший способ: {best_title} · {self.sub_label.text()}")
        self.board.setRowCount(len(results))
        for row, result in enumerate(results):
            values = [
                str(row + 1),
                MODEL_TITLES[result["name"]] + ("  ★ лучший" if row == 0 else ""),
                short_params(result["best_params"]),
                format_metric(result["cv_score"]),
                format_metric(result["report"]["accuracy"]),
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if row == 0:
                    item.setForeground(QColor("#F97316"))
                self.board.setItem(row, col, item)

    def show_result(self, report, baseline):
        (tn, fp), (fn, tp) = report["matrix"]
        correct = int(tn + tp)
        total = int(tn + fp + fn + tp)

        self.big_label.setText(f"{correct / total:.0%}")
        self.sub_label.setText(f"угадала {correct} из {total}")
        self.dots.set_dots(correct, total - correct)
        self.legend.setText(
            f'<span style="color:#4ADE80">■</span> угадала ({correct}) &nbsp;&nbsp; '
            f'<span style="color:#C2410C">■</span> ошиблась ({total - correct})')
        self.found_label.setText(f"Нашла класс 1:\n{int(tp)} из {int(tp + fn)}")
        self.recognized_label.setText(f"Узнала класс 0:\n{int(tn)} из {int(tn + fp)}")

        # Разницу с угадыванием считаем в примерах - так понятнее, чем 0.027
        guessed = round(baseline * total)  # сколько угадало бы «всем самый частый класс»
        diff = correct - guessed
        ones, zeros = int(tp + fn), int(tn + fp)  # сколько в тесте примеров каждого класса
        rare = min(ones, zeros)

        if rare < MIN_TEST_EXAMPLES:
            # Самое важное предупреждение: оценке по 1–4 примерам верить нельзя
            rare_class = 1 if ones < zeros else 0
            self.verdict.setText(
                f"<b>Результату нельзя верить.</b> В тесте всего "
                f"{plural(rare, 'пример', 'примера', 'примеров')} класса {rare_class} из {total}. "
                f"Модель угадала {correct}, простое угадывание - {guessed}. По такому малому числу "
                "примеров нельзя понять, хороша модель или ей просто повезло. "
                "Выберите значение или колонку, где оба класса встречаются чаще.")
            self.verdict.setStyleSheet("background:#2A1608; color:#FDBA74; border:1px solid #9A3412; "
                                       "border-radius:8px; padding:10px;")
        elif diff <= 0:
            self.verdict.setText(
                f"<b>Не лучше простого угадывания.</b> Модель угадала {correct} из {total}, "
                f"а если всем отвечать самым частым классом - {guessed} из {total}. "
                "Попробуйте другой способ или поменяйте уверенность.")
            self.verdict.setStyleSheet("background:#2A2108; color:#FDE68A; border-radius:8px; padding:10px;")
        else:
            self.verdict.setText(
                f"<b>Лучше простого угадывания</b> на {diff} из {total} "
                f"(угадывание дало бы {guessed} из {total}).")
            self.verdict.setStyleSheet("background:#0F2A1A; color:#A7F3C0; border-radius:8px; padding:10px;")
        self.verdict.show()
        self.details_btn.setEnabled(True)
        self.predict_btn.setEnabled(True)

        self.metrics_label.setText(
            f"Для любопытных: accuracy {format_metric(report['accuracy'])} · "
            f"recall {format_metric(report['recall'])} · "
            f"precision {format_metric(report['precision'])} · "
            f"specificity {format_metric(report['specificity'])}")
        for btn in (self.save_btn, self.export_btn, self.code_btn):
            btn.setEnabled(True)

    # ---------- сохранение ----------
    def save_to_db(self):
        try:
            exp_id = save_experiment(self.last_name, self.last_metrics)
        except (psycopg2.Error, TypeError) as err:
            logger.error("Ошибка БД: %s", err)
            QMessageBox.critical(self, "Ошибка БД", str(err))
            return
        self.show_status(f"Результат сохранён: эксперимент #{exp_id}")
        self.on_saved()

    def save_all_to_db(self):
        """После автопоиска сохраняет все способы - потом их удобно сравнить в Истории."""
        try:
            for result in self.auto_results:
                save_experiment(result["name"], result["metrics"])
        except (psycopg2.Error, TypeError) as err:
            logger.error("Ошибка БД: %s", err)
            QMessageBox.critical(self, "Ошибка БД", str(err))
            return
        self.show_status(f"Сохранено запусков: {len(self.auto_results)}")
        self.on_saved()

    def open_predict(self):
        dialog = PredictDialog(self.last_model, self.feature_values,
                               MODEL_TITLES[self.last_name], self.slider.value() / 100, self)
        dialog.exec_()

    def export_model(self):
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить модель",
                                              f"{self.last_name}.joblib", "Joblib (*.joblib)")
        if not path:
            return
        try:
            joblib.dump(self.last_model, path)
        except OSError as err:
            logger.error("Не удалось сохранить: %s", err)
            QMessageBox.critical(self, "Не удалось сохранить", str(err))
            return
        self.show_status(f"Модель сохранена: {path}")

    def show_code(self):
        """Собирает скрипт, который повторяет текущий запуск, и открывает его в «С кодом»."""
        # Берём способ, который реально обучен (после автопоиска это победитель)
        _title, _sub, _name, _make, param_grid, import_line = MODEL_BY_NAME[self.last_name]
        class_name = import_line.split()[-1]
        columns = list(self.df.columns)
        steps = f"StandardScaler(), {class_name}()" if self.scale_check.isChecked() else f"{class_name}()"
        if self.example_key:  # пример из sklearn - в скрипте грузим его так же
            loader, load_line = "load_example", f"df = load_example({self.example_key!r})\n"
        else:
            loader, load_line = "load_data", f"df = load_data({self.source!r})\n"
        code = (
            f"from logic.core import {loader}, make_binary_target, split_data, grid_search, threshold_report\n"
            "from sklearn.pipeline import make_pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n"
            f"{import_line}\n\n"
            f"{load_line}"
            f"df = df[{columns!r}]\n"
            f"df = make_binary_target(df, {self.target_box.currentText()!r}, "
            f"positive={self.last_positive!r}, threshold={self.last_cut!r})\n"
            f"x_train, x_test, y_train, y_test = split_data(df, {self.target_box.currentText()!r})\n\n"
            f"pipe = make_pipeline({steps})\n"
        )
        if self.auto_check.isChecked():
            code += (
                f"grid = {param_grid!r}\n"
                "result = grid_search(pipe, x_train, y_train, grid)\n"
                'print("Лучшие параметры:", result["best_params"])\n'
                'model = result["grid"].best_estimator_\n'
            )
        else:
            code += "model = pipe.fit(x_train, y_train)\n"
        code += (
            "\ny_prob = model.predict_proba(x_test)\n"
            f"print(threshold_report(y_test, y_prob, threshold={self.slider.value() / 100}))\n"
        )
        self.on_show_code(code)


# ===========================================================================
# Окно «Попробовать на своём примере»
# ===========================================================================
class PredictDialog(QDialog):
    """Форма: по полю на каждый признак, кнопка «Предсказать» и ответ модели."""

    def __init__(self, model, x_train, model_title, threshold, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Прогноз на своём примере")
        self.setObjectName("page")
        self.setMinimumWidth(560)
        self.model = model
        self.x_train = x_train
        self.threshold = threshold
        self.fields = {}  # колонка -> виджет, из которого берём значение

        title = QLabel("Попробовать на своём примере")
        title.setObjectName("title")
        hint = QLabel(f"Модель: {model_title}. Сначала подставлены типичные значения (медианы) из обучающих данных.")
        hint.setObjectName("small")
        hint.setWordWrap(True)

        form = QFormLayout()
        for column in x_train.columns:
            values = x_train[column].dropna()
            if values.nunique() <= 10:
                # Мало разных значений (класс билета, число родственников) - выбор из списка
                field = QComboBox()
                for value in sorted(values.unique()):
                    field.addItem(f"{value:g}", float(value))  # :g убирает лишние нули: 3.0 -> 3
            else:
                field = QDoubleSpinBox()
                field.setDecimals(2)
                field.setRange(float(values.min()), float(values.max()))
                field.setButtonSymbols(QDoubleSpinBox.NoButtons)
            self.fields[column] = field
            form.addRow(f"{column}  ({values.min():g}–{values.max():g})", field)
        self.reset_values()

        self.answer = QLabel("Нажмите «Предсказать»")
        self.answer.setStyleSheet("font-size:16pt; font-weight:700")
        self.confidence = QProgressBar()
        self.confidence.setRange(0, 100)
        self.confidence.setTextVisible(False)
        self.confidence_label = QLabel("")
        self.confidence_label.setObjectName("small")
        note = QLabel("Это ответ модели, а не факт: она тоже ошибается.")
        note.setObjectName("hint")

        predict_btn = QPushButton("Предсказать")
        predict_btn.setObjectName("primary")
        predict_btn.clicked.connect(self.predict)
        reset_btn = QPushButton("Вернуть типичные")
        reset_btn.clicked.connect(self.reset_values)
        buttons = QHBoxLayout()
        buttons.addWidget(predict_btn)
        buttons.addWidget(reset_btn)
        buttons.addStretch()

        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(hint)
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(self.answer)
        layout.addWidget(self.confidence)
        layout.addWidget(self.confidence_label)
        layout.addWidget(note)

    def reset_values(self):
        for column, field in self.fields.items():
            median = float(self.x_train[column].median())  # медиана - «типичное» значение
            if isinstance(field, QComboBox):
                # выбираем вариант, ближайший к медиане
                values = [field.itemData(i) for i in range(field.count())]
                closest = min(range(len(values)), key=lambda i: abs(values[i] - median))
                field.setCurrentIndex(closest)
            else:
                field.setValue(median)

    def predict(self):
        values = {}
        for column, field in self.fields.items():
            values[column] = field.currentData() if isinstance(field, QComboBox) else field.value()
        try:
            probability = predict_one(self.model, values)
        except (ValueError, KeyError) as err:
            logger.error("Ошибка прогноза: %s", err)
            QMessageBox.critical(self, "Ошибка прогноза", str(err))
            return
        is_one = probability >= self.threshold
        # Уверенность - вероятность того ответа, который модель выбрала
        sure = probability if is_one else 1 - probability
        self.answer.setText("Ответ: класс 1" if is_one else "Ответ: класс 0")
        self.answer.setStyleSheet(f"font-size:16pt; font-weight:700; color:{'#86EFAC' if is_one else '#FDBA74'}")
        self.confidence.setValue(round(sure * 100))
        color = "#4ADE80" if is_one else "#FDBA74"  # цвет полосы как у ответа
        self.confidence.setStyleSheet(f"QProgressBar::chunk {{ background: {color}; border-radius: 5px; }}")
        self.confidence_label.setText(
            f"уверенность {sure:.0%} · вероятность класса 1: {probability:.0%} · порог {self.threshold:.0%}")


# ===========================================================================
# Вкладка «Обучение» → «С кодом»
# ===========================================================================
class CodeTab(QWidget):
    """Редактор, кнопка «Выполнить», консоль и список переменных."""

    def __init__(self, show_status):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.show_status = show_status
        self.namespace = {}  # словарь, в котором живут переменные выполненного кода

        mono = QFont("Consolas", 10)
        self.editor = QPlainTextEdit(CODE_TEMPLATE)
        self.editor.setObjectName("mono")
        self.editor.setFont(mono)
        self.console = QPlainTextEdit()
        self.console.setObjectName("mono")
        self.console.setReadOnly(True)
        self.console.setFont(mono)
        self.variables = QListWidget()
        self.variables.setObjectName("mono")

        run_btn = QPushButton("▶  Выполнить   Ctrl+Enter")
        run_btn.setObjectName("primary")
        run_btn.clicked.connect(self.run_code)
        reset_btn = QPushButton("Вернуть пример")
        reset_btn.clicked.connect(lambda: self.editor.setPlainText(CODE_TEMPLATE))
        clear_btn = QPushButton("Очистить консоль")
        clear_btn.clicked.connect(self.console.clear)
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.run_code)

        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Скрипт (функции из core.py можно импортировать)"))
        toolbar.addStretch()
        toolbar.addWidget(reset_btn)
        toolbar.addWidget(run_btn)

        center = QVBoxLayout()
        center.addLayout(toolbar)
        center.addWidget(self.editor, 3)
        console_bar = QHBoxLayout()
        console_bar.addWidget(QLabel("Консоль"))
        console_bar.addStretch()
        console_bar.addWidget(clear_btn)
        center.addLayout(console_bar)
        center.addWidget(self.console, 2)

        side = QVBoxLayout()
        caption = QLabel("ПЕРЕМЕННЫЕ")
        caption.setObjectName("caption")
        side.addWidget(caption)
        side.addWidget(self.variables)

        layout = QHBoxLayout(self)
        layout.addLayout(center, 4)
        layout.addLayout(side, 1)

    def set_code(self, code):
        self.editor.setPlainText(code)

    def run_code(self):
        code = self.editor.toPlainText()
        buffer = io.StringIO()  # сюда попадёт всё, что код напечатает через print
        self.namespace = {}
        error = None

        self.console.appendPlainText(">>> запуск")
        try:
            with contextlib.redirect_stdout(buffer):
                exec(code, self.namespace)  # noqa: S102
        except Exception as err:
            logger.error("Ошибка: %s", err)
            error = traceback.format_exc()

        output = buffer.getvalue().rstrip()
        if output:
            self.console.appendPlainText(output)
        if error:
            self.console.appendPlainText(error)
            self.show_status("В коде ошибка, подробности в консоли")
        else:
            self.show_status("Код выполнен")
        self.show_variables()

    def show_variables(self):
        self.variables.clear()
        for name, value in self.namespace.items():
            # пропускаем служебные имена, модули, функции и классы
            if name.startswith("_") or isinstance(value, types.ModuleType) or callable(value):
                continue
            if hasattr(value, "shape"):  # у DataFrame и массивов NumPy есть размер
                info = f"{type(value).__name__} {value.shape}"
            else:
                info = type(value).__name__
            self.variables.addItem(f"{name}: {info}")


# ===========================================================================
# Вкладка «Обучение» → «Готовые модели»
# ===========================================================================
class ReadyModelsTab(QWidget):
    """Готовая модель: ввести данные одного примера и получить ответ без обучения."""

    def __init__(self, show_status, get_last_trained):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.show_status = show_status
        self.get_last_trained = get_last_trained  # функция: вернёт (модель, таблица, цель) из «Без кода»
        self.model = None
        self.target = None
        self.inputs = {}  # имя признака -> поле ввода

        # ----- слева: выбор задачи -----
        left = QVBoxLayout()
        caption = QLabel("ВЫБЕРИТЕ ЗАДАЧУ")
        caption.setObjectName("caption")
        last_btn = QPushButton("Модель из «Без кода»\nпоследняя обученная")
        last_btn.setMinimumHeight(60)
        last_btn.clicked.connect(self.use_last_trained)
        file_btn = QPushButton("Своя модель из файла\n.joblib, скачанная раньше")
        file_btn.setMinimumHeight(60)
        file_btn.clicked.connect(self.open_model_file)
        spam_btn = QPushButton("Спам или нет\nв разработке")
        spam_btn.setMinimumHeight(60)
        spam_btn.setEnabled(False)
        note = QLabel("Готовая модель уже обучена. Введите данные одного примера - и получите ответ.")
        note.setObjectName("hint")
        note.setWordWrap(True)
        left.addWidget(caption)
        left.addWidget(last_btn)
        left.addWidget(file_btn)
        left.addWidget(spam_btn)
        left.addWidget(note)
        left.addStretch()

        # ----- справа: форма и ответ -----
        card = QFrame()
        card.setObjectName("card")
        right = QVBoxLayout(card)
        right_caption = QLabel("ПРОВЕРИТЬ ОДИН ПРИМЕР")
        right_caption.setObjectName("caption")
        self.title = QLabel("Модель не выбрана")
        self.title.setObjectName("title")
        self.source_label = QLabel("Выберите задачу слева")
        self.source_label.setObjectName("small")
        self.form = QFormLayout()
        self.predict_btn = QPushButton("Узнать ответ")
        self.predict_btn.setObjectName("primary")
        self.predict_btn.setEnabled(False)
        self.predict_btn.clicked.connect(self.predict)

        self.answer = QLabel("")
        self.answer.setObjectName("headline")
        self.confidence = QProgressBar()
        self.confidence.setRange(0, 100)
        self.confidence.setTextVisible(False)
        self.confidence.hide()
        self.confidence_label = QLabel("")
        self.confidence_label.setObjectName("small")

        right.addWidget(right_caption)
        right.addWidget(self.title)
        right.addWidget(self.source_label)
        right.addLayout(self.form)
        right.addWidget(self.predict_btn)
        right.addWidget(self.answer)
        right.addWidget(self.confidence)
        right.addWidget(self.confidence_label)
        right.addStretch()

        layout = QHBoxLayout(self)
        layout.addLayout(left, 2)
        layout.addWidget(card, 3)

    def use_last_trained(self):
        model, df, target = self.get_last_trained()
        if model is None:
            QMessageBox.information(self, "Нет модели", "Сначала обучите модель в режиме «Без кода».")
            return
        # Средние значения столбцов - удобные значения по умолчанию для полей
        defaults = df.drop(columns=target).mean().to_dict()
        self.set_model(model, target, "последняя модель из «Без кода»", defaults)

    def open_model_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть модель", "", "Joblib (*.joblib)")
        if not path:
            return
        try:
            # joblib.load может выполнить код из файла - открывайте только свои модели
            model = joblib.load(path)
        except (OSError, EOFError, ValueError, pickle.UnpicklingError, AttributeError) as err:
            logger.error("Не удалось открыть: %s", err)
            QMessageBox.critical(self, "Не удалось открыть", str(err))
            return
        self.set_model(model, None, path.split("/")[-1], {})

    def set_model(self, model, target, source, defaults):
        # feature_names_in_ появляется, если модель обучали на DataFrame с названиями столбцов
        names = getattr(model, "feature_names_in_", None)
        if names is None or not hasattr(model, "predict_proba"):
            QMessageBox.warning(self, "Не подходит",
                                "Модель должна быть обучена на таблице с названиями столбцов.")
            return

        self.model = model
        self.target = target
        # Удаляем старые поля формы и создаём новые под признаки этой модели
        while self.form.rowCount():
            self.form.removeRow(0)
        self.inputs = {}
        for name in names:
            field = QDoubleSpinBox()
            field.setRange(-1_000_000, 1_000_000)
            field.setDecimals(2)
            field.setButtonSymbols(QDoubleSpinBox.NoButtons)  # без маленьких стрелок
            field.setValue(float(defaults.get(name, 0)))
            self.form.addRow(name, field)
            self.inputs[name] = field

        self.title.setText(f"Угадываем: {target}" if target else "Своя модель")
        self.source_label.setText(f"Источник: {source} · признаков: {len(names)}")
        self.predict_btn.setEnabled(True)
        self.answer.setText("")
        self.confidence.hide()
        self.confidence_label.setText("")
        self.show_status(f"Готовая модель загружена: {source}")

    def predict(self):
        # Одна строка таблицы с теми же названиями столбцов, что при обучении
        row = pd.DataFrame([{name: field.value() for name, field in self.inputs.items()}])
        try:
            probability = self.model.predict_proba(row)[0, 1]
        except (ValueError, IndexError) as err:
            logger.error("Ошибка предсказания: %s", err)
            QMessageBox.critical(self, "Ошибка предсказания", str(err))
            return

        if self.target == "Survived":
            text = "Скорее выжил" if probability >= 0.5 else "Скорее не выжил"
        else:
            text = "Скорее класс 1" if probability >= 0.5 else "Скорее класс 0"
        self.answer.setText(text)
        self.confidence.setValue(int(probability * 100))
        self.confidence.show()
        self.confidence_label.setText(f"Вероятность класса 1: {probability:.0%} · порог 50%")


# ===========================================================================
# Вкладка «Обучение»: переключатель трёх режимов
# ===========================================================================
class TrainTab(QWidget):
    def __init__(self, nocode, code, ready):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)

        # QStackedWidget показывает одну страницу из нескольких - как вкладки без заголовков
        self.stack = QStackedWidget()
        self.segments = QButtonGroup(self)
        bar = QHBoxLayout()
        title = QLabel("Обучение")
        title.setObjectName("title")
        bar.addWidget(title)
        bar.addStretch()
        for i, (title, page) in enumerate([("Без кода", nocode), ("С кодом", code),
                                           ("Готовые модели", ready)]):
            btn = QPushButton(title)
            btn.setObjectName("segment")
            btn.setCheckable(True)
            self.segments.addButton(btn, i)
            bar.addWidget(btn)
            self.stack.addWidget(page)
        self.segments.button(0).setChecked(True)
        self.segments.idClicked.connect(self.stack.setCurrentIndex)

        layout = QVBoxLayout(self)
        layout.addLayout(bar)
        layout.addWidget(self.stack)

    def open_mode(self, index):
        self.segments.button(index).setChecked(True)
        self.stack.setCurrentIndex(index)


# ===========================================================================
# Раздел «Данные»: посмотреть таблицу до обучения
# ===========================================================================
class BalanceBar(QWidget):
    """Полоса из двух частей: доля класса 1 (зелёным) и класса 0 (оранжевым)."""

    def __init__(self):
        super().__init__()
        self.share = None  # доля класса 1 от 0 до 1
        self.setFixedHeight(26)

    def set_share(self, share):
        self.share = share
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        if self.share is None:
            painter.setBrush(QColor("#232B36"))
            painter.drawRoundedRect(self.rect(), 6, 6)
            return
        green = round(self.width() * self.share)
        painter.setBrush(QColor("#4ADE80"))
        painter.drawRect(0, 0, green, self.height())
        painter.setBrush(QColor("#C2410C"))
        painter.drawRect(green, 0, self.width() - green, self.height())


class DataTab(QWidget):
    def __init__(self, on_open, on_example, on_go_train):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)

        title = QLabel("Данные")
        title.setObjectName("title")
        open_btn = QPushButton("Открыть CSV…")
        open_btn.clicked.connect(on_open)
        example_box = make_example_box(on_example)
        top = QHBoxLayout()
        top.addWidget(title)
        top.addStretch()
        top.addWidget(open_btn)
        top.addWidget(example_box)

        self.summary = QLabel("Таблица ещё не загружена")
        self.summary.setObjectName("small")

        # Карточка «Что угадываем»: баланс классов
        balance_card = QFrame()
        balance_card.setObjectName("card")
        balance_box = QVBoxLayout(balance_card)
        self.target_title = QLabel("Что угадываем")
        self.target_title.setStyleSheet("font-weight:700")
        self.balance = BalanceBar()
        self.balance_text = QLabel("")
        self.balance_note = QLabel("")
        self.balance_note.setObjectName("small")
        self.balance_note.setWordWrap(True)
        balance_box.addWidget(self.target_title)
        balance_box.addWidget(self.balance)
        balance_box.addWidget(self.balance_text)
        balance_box.addWidget(self.balance_note)
        balance_box.addStretch()

        # Карточка «Колонки»: пропуски, мин, среднее, макс
        columns_card = QFrame()
        columns_card.setObjectName("card")
        columns_box = QVBoxLayout(columns_card)
        columns_title = QLabel("Колонки")
        columns_title.setStyleSheet("font-weight:700")
        self.columns = self.make_table(["Колонка", "Пропуски", "Мин", "Среднее", "Макс"])
        columns_box.addWidget(columns_title)
        columns_box.addWidget(self.columns)

        cards = QHBoxLayout()
        cards.addWidget(balance_card, 2)
        cards.addWidget(columns_card, 3)

        preview_title = QLabel("Первые строки")
        preview_title.setStyleSheet("font-weight:700")
        self.preview = self.make_table([])

        go_btn = QPushButton("Перейти к обучению →")
        go_btn.setObjectName("primary")
        go_btn.clicked.connect(on_go_train)
        bottom = QHBoxLayout()
        bottom.addStretch()
        bottom.addWidget(go_btn)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.summary)
        layout.addLayout(cards, 2)
        layout.addWidget(preview_title)
        layout.addWidget(self.preview, 3)
        layout.addLayout(bottom)

    @staticmethod
    def make_table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.NoSelection)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        return table

    def show_data(self, df, name, target):
        missing = int(df.isna().sum().sum())  # сначала по колонкам, потом всё вместе
        self.summary.setText(f"{name} · {len(df)} строк · {df.shape[1]} числовых колонок · "
                             + ("пропусков нет" if missing == 0 else f"пропусков: {missing}"))
        self.show_balance(df, target)

        # Колонки: describe() считает минимум, среднее и максимум сразу для всех
        stats = df.describe()
        self.columns.setRowCount(df.shape[1])
        for row, column in enumerate(df.columns):
            values = [
                column + ("  (цель)" if column == target else ""),
                str(int(df[column].isna().sum())),
                f"{stats.loc['min', column]:g}",
                f"{stats.loc['mean', column]:.2f}",
                f"{stats.loc['max', column]:g}",
            ]
            for col, text in enumerate(values):
                self.columns.setItem(row, col, QTableWidgetItem(text))

        # Первые 20 строк
        head = df.head(20)
        self.preview.setColumnCount(head.shape[1])
        self.preview.setHorizontalHeaderLabels(list(head.columns))
        self.preview.setRowCount(len(head))
        for row in range(len(head)):
            for col in range(head.shape[1]):
                value = head.iat[row, col]  # iat - значение по номеру строки и столбца
                self.preview.setItem(row, col, QTableWidgetItem("—" if pd.isna(value) else f"{value:g}"))

    def show_balance(self, df, target):
        self.target_title.setText(f"Что угадываем: {target}")
        counts = df[target].value_counts()
        if len(counts) != 2:
            self.balance.set_share(None)
            self.balance_text.setText(f"В колонке {len(counts)} разных значений.")
            self.balance_note.setText("На «Обучении» выберите, какое значение считать «1».")
            return
        one = max(counts.index)  # большее значение считаем классом 1
        zero = min(counts.index)
        share = counts[one] / counts.sum()
        self.balance.set_share(share)
        self.balance_text.setText(
            f'<span style="color:#86EFAC"><b>{one:g}:</b> {counts[one]} ({share:.0%})</span>'
            f'&nbsp;&nbsp;&nbsp;<span style="color:#FDBA74"><b>{zero:g}:</b> {counts[zero]} ({1 - share:.0%})</span>')
        self.balance_note.setText(
            f"Если всем отвечать самым частым классом, угадаешь {max(share, 1 - share):.0%}. "
            "Это и есть простое угадывание: хорошая модель должна быть лучше.")


# ===========================================================================
# Раздел «История и сравнение»
# ===========================================================================
def plural_runs(count):
    """1 запуск, 2 запуска, 5 запусков."""
    if count % 10 == 1 and count % 100 != 11:
        return f"{count} запуск"
    if 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14:
        return f"{count} запуска"
    return f"{count} запусков"


class ComparePanel(QFrame):
    """Блок сравнения. Живёт внутри «Истории» и раскрывается после «Сравнить»."""

    def __init__(self, on_close):
        super().__init__()
        self.setObjectName("actionbar")  # та же оранжевая рамка, что у панели действий

        self.title = QLabel("Сравнение")
        self.title.setStyleSheet("font-size:13pt; font-weight:700")
        close_btn = QPushButton("Закрыть сравнение ✕")
        close_btn.clicked.connect(on_close)
        header = QHBoxLayout()
        header.addWidget(self.title)
        header.addStretch()
        header.addWidget(close_btn)

        self.verdict = QLabel("")
        self.verdict.setWordWrap(True)

        self.table = QTableWidget(0, 0)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        note = QLabel("Зелёным - лучшее значение в строке. Если тестовая выборка маленькая, "
                      "разница в 1–2 примера может быть случайной.")
        note.setObjectName("small")
        note.setWordWrap(True)
        left = QVBoxLayout()
        left.addWidget(self.table)
        left.addWidget(note)

        chart_box = QVBoxLayout()
        chart_title = QLabel("Accuracy на графике")
        chart_title.setStyleSheet("font-weight:600")
        self.chart = BarChart()
        chart_box.addWidget(chart_title)
        chart_box.addWidget(self.chart)
        chart_box.addStretch()

        row = QHBoxLayout()
        row.addLayout(left, 3)
        row.addLayout(chart_box, 2)

        layout = QVBoxLayout(self)
        layout.addLayout(header)
        layout.addWidget(self.verdict)
        layout.addLayout(row)

    def show_experiments(self, experiments):
        names = [f"#{e['id']} {MODEL_TITLES.get(e['model_name'], e['model_name'])}" for e in experiments]
        ids = " и ".join(f"#{e['id']}" for e in experiments)
        self.title.setText(f"Сравнение: {ids}" if len(experiments) > 1 else f"Запуск {ids}")
        baseline = experiments[0]["metrics"].get("baseline")

        # Строки - метрики, столбцы - запуски и «Угадывание»
        self.table.clear()
        self.table.setRowCount(len(METRIC_ROWS))
        self.table.setColumnCount(len(experiments) + 1)
        self.table.setHorizontalHeaderLabels(names + ["Угадывание"])
        self.table.setVerticalHeaderLabels([f"{title}\n{hint}" for _k, title, hint in METRIC_ROWS])

        for row, (key, _title, _hint) in enumerate(METRIC_ROWS):
            values = [e["metrics"].get(key) for e in experiments]
            real = [v for v in values if v is not None and not math.isnan(v)]  # без None и nan
            best = max(real) if real else None
            for col, value in enumerate(values):
                item = QTableWidgetItem(format_metric(value))
                item.setTextAlignment(Qt.AlignCenter)
                if value is not None and value == best and len(real) > 1:
                    item.setForeground(QColor("#86EFAC"))
                self.table.setItem(row, col, item)
            # Для простого угадывания честно знаем только accuracy
            base_text = format_metric(baseline) if key == "accuracy" else "—"
            base_item = QTableWidgetItem(base_text)
            base_item.setTextAlignment(Qt.AlignCenter)
            base_item.setForeground(QColor("#9AA5B4"))
            self.table.setItem(row, len(experiments), base_item)

        # Вывод простыми словами
        best_exp = max(experiments, key=lambda e: e["metrics"].get("accuracy") or 0)
        best_acc = best_exp["metrics"].get("accuracy") or 0
        best_name = MODEL_TITLES.get(best_exp["model_name"], best_exp["model_name"])
        lead = f"Лучше всех - #{best_exp['id']} {best_name}" if len(experiments) > 1 \
            else f"#{best_exp['id']} {best_name}"
        text = f"<b>{lead}</b>: угадывает {best_acc * 100:.0f} из 100."
        if baseline is not None:
            diff = (best_acc - baseline) * 100
            text += f" Это на {diff:.0f} из 100 лучше простого угадывания." if diff > 0 \
                else " Но это не лучше простого угадывания."
        self.verdict.setText(text)
        self.verdict.setStyleSheet("background:#0F2A1A; color:#BBF7D0; border:1px solid #1F5130; "
                                   "border-radius:8px; padding:10px;")

        bars = [(name, e["metrics"].get("accuracy") or 0, "#F97316" if e is best_exp else "#93C5FD")
                for name, e in zip(names, experiments, strict=True)]
        if baseline is not None:
            bars.append(("Угадывание", baseline, "#4B5768"))
        self.chart.set_bars(bars)


class HistoryTab(QWidget):
    COLUMNS = ("", "№", "Способ", "Дата", "Accuracy", "Recall", "Порог", "Итог")

    def __init__(self, show_status, on_refresh):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.show_status = show_status
        self.on_refresh = on_refresh  # функция главного окна: перечитать БД
        self.experiments = []

        title = QLabel("История и сравнение")
        title.setObjectName("title")
        self.stats_label = QLabel("")
        self.stats_label.setObjectName("small")
        refresh_btn = QPushButton("Обновить")
        refresh_btn.clicked.connect(self.on_refresh)
        top = QHBoxLayout()
        heading = QVBoxLayout()
        heading.addWidget(title)
        heading.addWidget(self.stats_label)
        top.addLayout(heading)
        top.addStretch()
        top.addWidget(refresh_btn)

        hint = QLabel("Отметьте запуски галочками и нажмите «Сравнить». Клик по строке тоже ставит галочку.")
        hint.setObjectName("small")

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)  # только чтение
        self.table.setSelectionMode(QAbstractItemView.NoSelection)    # выбор - галочками
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)  # по ширине содержимого
        header.setSectionResizeMode(2, QHeaderView.Stretch)         # «Способ» тянется
        header.setSectionResizeMode(7, QHeaderView.Stretch)         # «Итог» тянется
        self.table.cellClicked.connect(self.toggle_row)
        self.table.itemChanged.connect(self.update_checked)

        # Панель действий: появляется, только когда что-то отмечено
        self.action_bar = QFrame()
        self.action_bar.setObjectName("actionbar")
        bar = QHBoxLayout(self.action_bar)
        self.selected_label = QLabel("")
        self.selected_label.setStyleSheet("font-weight:600")
        clear_btn = QPushButton("Снять выбор")
        clear_btn.clicked.connect(self.clear_checks)
        delete_btn = QPushButton("Удалить")
        delete_btn.setObjectName("danger")
        delete_btn.clicked.connect(self.delete_checked)
        compare_btn = QPushButton("Сравнить →")
        compare_btn.setObjectName("primary")
        compare_btn.clicked.connect(self.compare_checked)
        bar.addWidget(self.selected_label)
        bar.addStretch()
        bar.addWidget(clear_btn)
        bar.addWidget(delete_btn)
        bar.addWidget(compare_btn)
        self.action_bar.hide()

        self.compare = ComparePanel(on_close=self.close_compare)
        self.compare.hide()

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(hint)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.action_bar)
        layout.addWidget(self.compare, 3)

    def set_experiments(self, experiments):
        self.experiments = experiments
        self.table.blockSignals(True)  # чтобы itemChanged не срабатывал на каждую ячейку
        self.table.setRowCount(len(experiments))
        for row, exp in enumerate(experiments):
            metrics = exp["metrics"]
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)  # ячейка-галочка
            check.setCheckState(Qt.Unchecked)
            date = exp["created_at"]
            date_text = date.strftime("%d.%m · %H:%M") if hasattr(date, "strftime") else str(date)
            verdict, color = compare_with_baseline(metrics)
            threshold = metrics.get("threshold")
            values = [
                f"#{exp['id']}",
                MODEL_TITLES.get(exp["model_name"], exp["model_name"]),
                date_text,
                format_metric(metrics.get("accuracy")),
                format_metric(metrics.get("recall")),
                f"{threshold:.2f}" if threshold is not None else "—",
                verdict,
            ]
            self.table.setItem(row, 0, check)
            for col, text in enumerate(values, start=1):
                item = QTableWidgetItem(text)
                if col == 7:
                    item.setForeground(QColor(color))
                self.table.setItem(row, col, item)
        self.table.blockSignals(False)
        self.update_stats(experiments)
        self.update_checked()
        self.close_compare()

    def update_stats(self, experiments):
        """Короткая строка над таблицей вместо отдельного «Личного кабинета»."""
        if not experiments:
            self.stats_label.setText("Пока нет сохранённых запусков")
            return
        with_acc = [e for e in experiments if "accuracy" in e["metrics"]]
        better = sum(1 for e in experiments if compare_with_baseline(e["metrics"])[0] == "лучше угадывания")
        text = plural_runs(len(experiments))
        if with_acc:
            best = max(with_acc, key=lambda e: e["metrics"]["accuracy"])
            text += f" · лучший: #{best['id']}, accuracy {best['metrics']['accuracy']:.3f}"
        text += f" · лучше угадывания: {better}"
        self.stats_label.setText(text)

    def toggle_row(self, row, column):
        if column == 0:
            return  # по самой галочке Qt щёлкает сам
        item = self.table.item(row, 0)
        item.setCheckState(Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked)

    def checked_experiments(self):
        return [exp for row, exp in enumerate(self.experiments)
                if self.table.item(row, 0).checkState() == Qt.Checked]

    def update_checked(self):
        chosen = self.checked_experiments()
        # Смена фона тоже вызывает itemChanged, поэтому на время отключаем сигналы,
        # иначе эта функция вызывала бы сама себя без конца
        self.table.blockSignals(True)
        for row, exp in enumerate(self.experiments):  # подсвечиваем отмеченные строки
            color = QColor("#2A1A0E") if exp in chosen else QColor(0, 0, 0, 0)
            for col in range(self.table.columnCount()):
                item = self.table.item(row, col)
                if item is not None:
                    item.setBackground(color)
        self.table.blockSignals(False)
        if chosen:
            ids = ", ".join(f"#{e['id']}" for e in chosen)
            self.selected_label.setText(f"Выбрано {plural_runs(len(chosen))}: {ids}")
        self.action_bar.setVisible(bool(chosen))

    def clear_checks(self):
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            self.table.item(row, 0).setCheckState(Qt.Unchecked)
        self.table.blockSignals(False)
        self.update_checked()

    def compare_checked(self):
        chosen = self.checked_experiments()
        self.compare.show_experiments(chosen)
        self.action_bar.hide()
        self.compare.show()

    def close_compare(self):
        self.compare.hide()
        self.action_bar.setVisible(bool(self.checked_experiments()))

    def delete_checked(self):
        chosen = self.checked_experiments()
        ids = ", ".join(f"#{e['id']}" for e in chosen)
        answer = QMessageBox.question(self, "Удалить запуски",
                                      f"Удалить {ids}? Это нельзя отменить.")
        if answer != QMessageBox.Yes:
            return
        for exp in chosen:
            try:
                delete_experiment(exp["id"])
            except psycopg2.Error as err:
                logger.error("Ошибка БД: %s", err)
                QMessageBox.critical(self, "Ошибка БД", str(err))
                break
        self.show_status(f"Удалено: {ids}")
        self.on_refresh()


# ===========================================================================
# Раздел «Настройки» (вместо «Личного кабинета»: входа по паролю у нас нет)
# ===========================================================================
class SettingsTab(QWidget):
    def __init__(self, on_threshold, on_auto, on_scale):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)

        title = QLabel("Настройки")
        title.setObjectName("title")

        defaults = QGroupBox("Обучение по умолчанию")
        form = QFormLayout(defaults)
        self.threshold_box = QComboBox()
        self.threshold_box.addItems(["30%", "50%", "70%"])
        self.threshold_box.setCurrentText("50%")
        # "50%" -> 50: срезаем знак процента и превращаем в число
        self.threshold_box.currentTextChanged.connect(lambda text: on_threshold(int(text.rstrip("%"))))
        auto_check = QCheckBox("Подбирать настройки автоматически")
        auto_check.setChecked(True)
        auto_check.toggled.connect(on_auto)
        scale_check = QCheckBox("Приводить числа к одному масштабу")
        scale_check.setChecked(True)
        scale_check.toggled.connect(on_scale)
        form.addRow("Порог уверенности", self.threshold_box)
        form.addRow(auto_check)
        form.addRow(scale_check)

        links = QGroupBox("Подключения")
        links_box = QVBoxLayout(links)
        self.db_label = QLabel("PostgreSQL: проверяем…")
        self.ai_label = QLabel("")
        self.ai_label.setWordWrap(True)
        links_box.addWidget(self.db_label)
        links_box.addWidget(self.ai_label)
        self.set_ai_status(0)

        user = QGroupBox("Пользователь")
        user_box = QVBoxLayout(user)
        user_box.addWidget(QLabel(getpass.getuser()))  # имя пользователя Windows
        note = QLabel("Локальный пользователь. Вход по паролю в этой версии не нужен.")
        note.setObjectName("hint")
        user_box.addWidget(note)

        column = QVBoxLayout()
        column.addWidget(title)
        column.addWidget(defaults)
        column.addWidget(links)
        column.addWidget(user)
        column.addStretch()

        layout = QHBoxLayout(self)
        layout.addLayout(column, 1)
        layout.addStretch(1)

    def set_db_status(self, connected):
        if connected:
            self.db_label.setText("● PostgreSQL: подключено")
            self.db_label.setStyleSheet("color:#86EFAC")
        else:
            self.db_label.setText("● PostgreSQL: нет связи. Проверьте DB_PARAMS в config.py.")
            self.db_label.setStyleSheet("color:#FCA5A5")

    def set_ai_status(self, asked):
        if AI_KEY:
            self.ai_label.setText(f"● ИИ: ключ указан · осталось вопросов: {AI_DAILY_LIMIT - asked} "
                                  f"из {AI_DAILY_LIMIT}")
            self.ai_label.setStyleSheet("color:#86EFAC")
        else:
            self.ai_label.setText("● ИИ: ключ не указан. Добавьте AI_KEY в config.py.")
            self.ai_label.setStyleSheet("color:#FDE68A")


# ===========================================================================
# Вкладка «Документация»
# ===========================================================================
class DocsTab(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)

        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setFixedWidth(240)
        self.nav.addItems(list(DOCS))  # список заголовков статей
        self.browser = QTextBrowser()
        self.nav.currentTextChanged.connect(lambda title: self.browser.setHtml(DOCS[title]))
        self.nav.setCurrentRow(0)

        layout = QHBoxLayout(self)
        layout.addWidget(self.nav)
        layout.addWidget(self.browser, 1)


# ===========================================================================
# «Спросить ИИ»
# ===========================================================================
def ask_ai(messages, context):
    """Отправляет вопрос ИИ и возвращает текст ответа.

    Формат запроса - OpenAI-совместимый (/chat/completions). Его понимают многие
    сервисы; если ваш сервис устроен иначе, менять нужно только эту функцию.
    """
    if not AI_URL.startswith("https://"):  # ключ отправляем только по защищённому адресу
        raise ValueError("AI_URL должен начинаться с https://")
    payload = {
        "model": AI_MODEL,
        "max_tokens": AI_MAX_TOKENS,
        # system - правила для ИИ; потом только последние AI_HISTORY сообщений
        "messages": [{"role": "system", "content": f"{AI_SYSTEM_PROMPT}\nЭкран пользователя: {context}"}]
                    + messages[-AI_HISTORY:],
    }
    request = urllib.request.Request(
        AI_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {AI_KEY}"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)
    return data["choices"][0]["message"]["content"].strip()


class AiWorker(QThread):
    """Ждёт ответ ИИ в отдельном потоке, чтобы окно не зависало."""

    answered = pyqtSignal(str)  # сигнал с текстом ответа
    failed = pyqtSignal(str)    # сигнал с текстом ошибки

    def __init__(self, messages, context):
        super().__init__()
        self.messages = messages
        self.context = context

    def run(self):  # выполняется в отдельном потоке после worker.start()
        try:
            self.answered.emit(ask_ai(self.messages, self.context))
        except urllib.error.HTTPError as err:  # сервер ответил ошибкой
            logger.error("Неверный ключ. Проверьте AI_KEY в config.py.: %s", err)
            if err.code == 401:
                self.failed.emit("Неверный ключ. Проверьте AI_KEY в config.py.")
            else:
                self.failed.emit(f"Сервис ИИ ответил ошибкой {err.code}.")
        except (urllib.error.URLError, TimeoutError):  # нет интернета или неверный адрес
            self.failed.emit("Нет связи с сервисом ИИ. Проверьте интернет и AI_URL.")
        except (KeyError, IndexError, ValueError):  # ответ пришёл в неожиданном формате
            self.failed.emit("Не удалось прочитать ответ сервиса.")


class AiPanel(QFrame):
    """Выезжающая справа панель чата с ИИ."""

    QUICK_QUESTIONS = (
        "Какой способ попробовать дальше?",
        "Что такое recall простыми словами?",
        "Почему модель не лучше угадывания?",
    )

    def __init__(self, get_context, on_close):
        super().__init__()
        self.setObjectName("aipanel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setFixedWidth(400)
        self.get_context = get_context  # функция: что сейчас на экране
        self.messages = []              # переписка: [{"role": ..., "content": ...}]
        self.asked = 0
        self.worker = None

        title = QLabel("Спросить ИИ")
        title.setStyleSheet("font-size:13pt; font-weight:700")
        close_btn = QPushButton("✕")
        close_btn.setFixedSize(36, 36)
        close_btn.setToolTip("Закрыть (Esc)")
        close_btn.clicked.connect(on_close)
        header = QHBoxLayout()
        header.addWidget(title)
        header.addStretch()
        header.addWidget(close_btn)

        self.context_label = QLabel()
        self.context_label.setObjectName("small")
        self.context_label.setWordWrap(True)

        self.chat = QTextBrowser()

        quick = QVBoxLayout()
        for question in self.QUICK_QUESTIONS:
            btn = QPushButton(question)
            btn.setStyleSheet("text-align:left")
            # q=question запоминает текст именно этой кнопки внутри lambda
            btn.clicked.connect(lambda _checked, q=question: self.send(q))
            quick.addWidget(btn)

        self.input = QLineEdit()
        self.input.setPlaceholderText("Задайте вопрос…")
        self.input.returnPressed.connect(lambda: self.send(self.input.text()))
        self.send_btn = QPushButton("Отправить")
        self.send_btn.setObjectName("primary")
        self.send_btn.clicked.connect(lambda: self.send(self.input.text()))
        input_row = QHBoxLayout()
        input_row.addWidget(self.input)
        input_row.addWidget(self.send_btn)
        self.counter = QLabel()
        self.counter.setObjectName("small")
        self.update_counter()

        layout = QVBoxLayout(self)
        layout.addLayout(header)
        layout.addWidget(self.context_label)
        layout.addWidget(self.chat, 1)
        layout.addLayout(quick)
        layout.addLayout(input_row)
        layout.addWidget(self.counter)

        if not (AI_URL and AI_KEY and AI_MODEL):
            self.add_note("Ключ не подключён. Добавьте AI_URL, AI_KEY и AI_MODEL в config.py.")

    def refresh_context(self):
        self.context_label.setText("ИИ видит: " + self.get_context())

    def update_counter(self):
        self.counter.setText(f"Ответы короткие · осталось вопросов: {AI_DAILY_LIMIT - self.asked} "
                             f"из {AI_DAILY_LIMIT}")

    def add_message(self, who, text, color):
        safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
        self.chat.append(f"<p><b style='color:{color}'>{who}:</b> {safe}</p>")

    def add_note(self, text):
        self.chat.append(f"<p style='color:#FDE68A'>{text}</p>")

    def send(self, text):
        text = text.strip()
        if not text or (self.worker and self.worker.isRunning()):
            return
        if not (AI_URL and AI_KEY and AI_MODEL):
            self.add_note("Сначала подключите ключ в config.py.")
            return
        if self.asked >= AI_DAILY_LIMIT:
            self.add_note("Лимит вопросов закончился. Перезапустите программу.")
            return

        self.input.clear()
        self.add_message("Вы", text, "#FDBA74")
        self.messages.append({"role": "user", "content": text})
        self.asked += 1
        self.update_counter()
        self.send_btn.setEnabled(False)
        self.send_btn.setText("…")

        # self.worker хранит ссылку на поток, иначе Python удалит его раньше времени
        self.worker = AiWorker(list(self.messages), self.get_context())
        self.worker.answered.connect(self.on_answer)
        self.worker.failed.connect(self.on_error)
        self.worker.start()

    def on_answer(self, text):
        self.messages.append({"role": "assistant", "content": text})
        self.add_message("ИИ", text, "#86EFAC")
        self.finish()

    def on_error(self, text):
        self.messages.pop()  # вопрос без ответа убираем из переписки
        self.add_note(text)
        self.finish()

    def finish(self):
        self.send_btn.setEnabled(True)
        self.send_btn.setText("Отправить")


class Overlay(QWidget):
    """Полупрозрачный фон за панелью ИИ. Клик по нему закрывает панель."""

    def __init__(self, on_click):
        super().__init__()
        self.on_click = on_click
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet("background: rgba(5, 8, 12, 150);")

    def mousePressEvent(self, event):
        self.on_click()


# ===========================================================================
# Главное окно
# ===========================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ML Studio")
        self.resize(1280, 860)
        status = self.statusBar().showMessage  # передаём вкладкам функцию, а не вызываем её

        # ----- разделы -----
        self.nocode = NoCodeTab(status, on_saved=self.refresh_experiments, on_show_code=self.show_code)
        self.code = CodeTab(status)
        self.ready = ReadyModelsTab(status, get_last_trained=self.last_trained)
        self.train_tab = TrainTab(self.nocode, self.code, self.ready)
        self.history = HistoryTab(status, on_refresh=self.refresh_experiments)
        self.data = DataTab(on_open=self.nocode.open_file,
                            on_example=self.nocode.load_example,
                            on_go_train=lambda: self.open_page(1))
        self.nocode.on_data_changed = self.data.show_data  # загрузили таблицу - «Данные» обновятся
        self.docs = DocsTab()
        self.settings = SettingsTab(on_threshold=self.nocode.set_default_threshold,
                                    on_auto=self.nocode.set_default_auto,
                                    on_scale=self.nocode.set_default_scale)

        # QStackedWidget показывает один раздел, меню слева переключает их
        self.pages = QStackedWidget()
        for page in (self.data, self.train_tab, self.history, self.docs, self.settings):
            wrapper = page_widget()  # отступы вокруг раздела
            wrapper_layout = QVBoxLayout(wrapper)
            wrapper_layout.setContentsMargins(20, 16, 28, 16)
            wrapper_layout.addWidget(page)
            self.pages.addWidget(wrapper)

        # ----- меню слева -----
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setAttribute(Qt.WA_StyledBackground, True)
        sidebar.setFixedWidth(210)
        menu = QVBoxLayout(sidebar)
        menu.setContentsMargins(12, 16, 12, 12)
        brand = QLabel("ML Studio")
        brand.setObjectName("brand")
        menu.addWidget(brand)
        menu.addSpacing(16)
        self.nav = QButtonGroup(self)  # нажата может быть только одна кнопка меню
        self.nav_titles = ["Данные", "Обучение", "История и сравнение", "Документация", "Настройки"]
        for i, title in enumerate(self.nav_titles):
            if i == 4:
                menu.addStretch()  # «Настройки» прижаты к низу, как в дизайне
            btn = QPushButton(title)
            btn.setObjectName("navbtn")
            btn.setCheckable(True)
            self.nav.addButton(btn, i)
            menu.addWidget(btn)
        user = QLabel(getpass.getuser())
        user.setObjectName("user")
        menu.addWidget(user)
        self.nav.button(1).setChecked(True)  # стартуем с «Обучения»
        self.pages.setCurrentIndex(1)
        self.nav.idClicked.connect(self.open_page)

        # ----- центральный виджет: меню + разделы, поверх - кнопка и панель ИИ -----
        central = page_widget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(sidebar)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(central)

        # Эти три виджета не в layout: мы сами ставим их на место в resizeEvent
        self.ai_button = AskAiButton()
        self.ai_button.setParent(central)
        self.ai_button.clicked.connect(self.open_ai)
        self.overlay = Overlay(on_click=self.close_ai)
        self.overlay.setParent(central)
        self.overlay.hide()
        self.ai_panel = AiPanel(get_context=self.ai_context, on_close=self.close_ai)
        self.ai_panel.setParent(central)
        self.ai_panel.hide()
        self.animation = QPropertyAnimation(self.ai_panel, b"pos")  # двигаем панель по свойству pos
        self.animation.setDuration(220)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)
        QShortcut(QKeySequence("Escape"), self, activated=self.close_ai)

        # ----- строка статуса: справа индикатор PostgreSQL -----
        self.db_label = QLabel()
        self.statusBar().addPermanentWidget(self.db_label)
        self.refresh_experiments()
        status("Готово")

    # ---------- связь между вкладками ----------
    def last_trained(self):
        return self.nocode.last_model, self.nocode.df, self.nocode.target_box.currentText()

    def open_page(self, index):
        self.nav.button(index).setChecked(True)
        self.pages.setCurrentIndex(index)
        if index == 4:  # в «Настройках» показываем свежий счётчик вопросов ИИ
            self.settings.set_ai_status(self.ai_panel.asked)

    def show_code(self, code):
        self.code.set_code(code)
        self.open_page(1)
        self.train_tab.open_mode(1)

    def refresh_experiments(self):
        """Перечитывает запуски из БД и обновляет «Историю» и «Настройки»."""
        try:
            experiments = load_experiments()
        except psycopg2.Error:
            self.db_label.setText("● PostgreSQL: нет связи")
            self.db_label.setStyleSheet("color:#FCA5A5; padding-right:8px")
            self.settings.set_db_status(connected=False)
            return
        self.db_label.setText("● PostgreSQL")
        self.db_label.setStyleSheet("color:#86EFAC; padding-right:8px")
        self.settings.set_db_status(connected=True)
        self.history.set_experiments(experiments)

    # ---------- панель ИИ ----------
    def ai_context(self):
        """Короткое описание экрана для ИИ: мало текста - мало токенов."""
        tab = self.nav_titles[self.pages.currentIndex()]
        result = self.nocode.metrics_label.text().replace("Для любопытных: ", "") or "модель ещё не обучали"
        return f"вкладка «{tab}»; последний результат: {result}"

    def resizeEvent(self, event):
        super().resizeEvent(event)
        area = self.centralWidget().rect()
        self.ai_button.move(area.width() - self.ai_button.width(), int(area.height() * 0.62))
        self.ai_button.raise_()  # поверх вкладок
        self.overlay.setGeometry(area)
        self.ai_panel.setFixedHeight(area.height())
        if self.ai_panel.isVisible():
            self.ai_panel.move(area.width() - self.ai_panel.width(), 0)

    def open_ai(self):
        width = self.centralWidget().width()
        self.ai_panel.refresh_context()
        self.overlay.show()
        self.overlay.raise_()
        self.ai_panel.move(width, 0)  # старт за правым краем
        self.ai_panel.show()
        self.ai_panel.raise_()
        self.animation.stop()
        self.animation.setStartValue(QPoint(width, 0))
        self.animation.setEndValue(QPoint(width - self.ai_panel.width(), 0))
        self.animation.start()
        self.ai_panel.input.setFocus()

    def close_ai(self):
        if not self.ai_panel.isVisible():
            return
        width = self.centralWidget().width()
        self.overlay.hide()
        self.animation.stop()
        self.animation.setStartValue(self.ai_panel.pos())
        self.animation.setEndValue(QPoint(width, 0))
        self.animation.finished.connect(self.hide_ai_panel)
        self.animation.start()

    def hide_ai_panel(self):
        self.animation.finished.disconnect(self.hide_ai_panel)
        self.ai_panel.hide()