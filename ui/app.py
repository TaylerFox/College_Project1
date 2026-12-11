"""
ML Studio: интерфейс проекта на PyQt5.

Вкладки:
  1. «Обучение»        - три режима: «Без кода», «С кодом», «Готовые модели».
  2. «История»         - все сохранённые запуски из PostgreSQL.
  3. «Сравнение»       - выбранные запуски рядом друг с другом.
  4. «Личный кабинет»  - статистика и настройки.
  5. «Документация»    - справка по моделям и метрикам.
Справа у края окна - кнопка «Спросить ИИ», она открывает выезжающую панель.

Файл лежит в той же папке, что core.py, db.py и config.py.
Запуск: python app.py
"""

import contextlib
import getpass
import io
import json
import math
import pickle
import sys
import traceback
import types
import urllib.error
import urllib.request
from collections import Counter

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
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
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
    QTabWidget,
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
from logic.core import check_data, grid_search, load_data, split_data, threshold_report

TITANIC_URL = "https://raw.githubusercontent.com/pandas-dev/pandas/main/doc/data/titanic.csv"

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
<li><b>Обучение</b> - загрузить таблицу, выбрать способ и посмотреть результат.</li>
<li><b>История</b> - все сохранённые запуски из базы PostgreSQL.</li>
<li><b>Сравнение</b> - несколько запусков рядом, чтобы выбрать лучший.</li>
</ul>
<p>Архитектура - монолит: одна программа, один процесс. Интерфейс в <code>app.py</code>,
логика в <code>core.py</code>, работа с базой в <code>db.py</code>.</p>""",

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
QTabWidget::pane { border: 0; }
QTabWidget#main { background: #0B0F14; }
QTabBar::tab { background: #0B0F14; color: #9AA5B4; padding: 12px 16px; border: 0; }
QTabBar::tab:selected { color: #FFFFFF; font-weight: 600; border-bottom: 2px solid #F97316; }
QLabel#brand { color: #F97316; font-weight: 700; padding: 0 12px; }
QLabel#user { color: #9AA5B4; padding: 0 16px; }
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

        layout = QHBoxLayout(self)
        layout.addLayout(self.build_left(), 2)  # 2 и 3 - доли ширины
        layout.addWidget(self.build_right(), 3)

    # ---------- левая колонка: три шага и кнопка «Обучить» ----------
    def build_left(self):
        column = QVBoxLayout()

        step1 = QGroupBox("1. Загрузите таблицу")
        box1 = QVBoxLayout(step1)
        self.file_label = QLabel("Файл не выбран")
        open_btn = QPushButton("Выбрать CSV…")
        open_btn.clicked.connect(self.open_file)
        example_btn = QPushButton("Пример: Титаник")
        example_btn.clicked.connect(lambda: self.load_table(TITANIC_URL, "titanic.csv"))
        buttons = QHBoxLayout()
        buttons.addWidget(open_btn)
        buttons.addWidget(example_btn)
        box1.addWidget(self.file_label)
        box1.addLayout(buttons)

        step2 = QGroupBox("2. Что угадываем?")
        box2 = QVBoxLayout(step2)
        self.target_box = QComboBox()
        box2.addWidget(self.target_box)

        step3 = QGroupBox("3. Выберите способ")
        box3 = QVBoxLayout(step3)
        grid = QGridLayout()
        self.model_group = QButtonGroup(self)  # выбрать можно только одну кнопку
        for i, (title, subtitle, *_rest) in enumerate(MODELS):
            btn = QPushButton(f"{title}\n{subtitle}")
            btn.setCheckable(True)
            btn.setMinimumHeight(52)
            self.model_group.addButton(btn, i)   # i - номер модели в списке MODELS
            grid.addWidget(btn, i // 2, i % 2)    # сетка 2×2
        self.model_group.button(0).setChecked(True)
        box3.addLayout(grid)

        self.auto_check = QCheckBox("Подобрать настройки автоматически")
        self.auto_check.setChecked(True)
        self.scale_check = QCheckBox("Привести числа к одному масштабу")
        self.scale_check.setChecked(True)
        box3.addWidget(self.auto_check)
        box3.addWidget(self.scale_check)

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
        hint.setWordWrap(True)
        box3.addWidget(self.threshold_label)
        box3.addWidget(self.slider)
        box3.addWidget(hint)

        train_btn = QPushButton("▶  Обучить")
        train_btn.setObjectName("primary")
        train_btn.clicked.connect(self.train)

        column.addWidget(step1)
        column.addWidget(step2)
        column.addWidget(step3)
        column.addWidget(train_btn)
        column.addStretch()
        return column

    # ---------- правая колонка: результат ----------
    def build_right(self):
        card = QFrame()
        card.setObjectName("card")
        box = QVBoxLayout(card)

        caption = QLabel("РЕЗУЛЬТАТ")
        caption.setObjectName("caption")
        self.headline = QLabel("Загрузите таблицу и нажмите «Обучить»")
        self.headline.setObjectName("headline")
        self.headline.setWordWrap(True)
        self.dots = DotsWidget()
        self.legend = QLabel("")
        self.legend.setObjectName("small")

        stats = QHBoxLayout()
        self.found_label = QLabel("—")
        self.found_label.setObjectName("stat")
        self.recognized_label = QLabel("—")
        self.recognized_label.setObjectName("stat")
        stats.addWidget(self.found_label)
        stats.addWidget(self.recognized_label)

        self.verdict = QLabel("")
        self.verdict.setWordWrap(True)

        actions = QHBoxLayout()
        self.save_btn = QPushButton("Сохранить результат")
        self.save_btn.clicked.connect(self.save_to_db)
        self.export_btn = QPushButton("Скачать модель")
        self.export_btn.clicked.connect(self.export_model)
        self.code_btn = QPushButton("Показать код этого запуска →")
        self.code_btn.setObjectName("link")
        self.code_btn.clicked.connect(self.show_code)
        for btn in (self.save_btn, self.export_btn, self.code_btn):
            btn.setEnabled(False)  # пока нет модели, кнопки выключены
        actions.addWidget(self.save_btn)
        actions.addWidget(self.export_btn)
        actions.addStretch()
        actions.addWidget(self.code_btn)

        self.metrics_label = QLabel("")
        self.metrics_label.setObjectName("small")

        box.addWidget(caption)
        box.addWidget(self.headline)
        box.addWidget(self.dots)
        box.addWidget(self.legend)
        box.addLayout(stats)
        box.addWidget(self.verdict)
        box.addLayout(actions)
        box.addWidget(self.metrics_label)
        box.addStretch()
        return card

    def update_threshold_label(self, value):
        self.threshold_label.setText(f"Уверенность для ответа «класс 1»: {value}%")

    def set_default_threshold(self, percent):
        """Вызывается из «Личного кабинета», когда меняют порог по умолчанию."""
        self.slider.setValue(percent)

    # ---------- загрузка данных ----------
    def open_file(self):
        # getOpenFileName возвращает пару (путь, фильтр); фильтр нам не нужен
        path, _ = QFileDialog.getOpenFileName(self, "Выберите CSV", "", "CSV (*.csv)")
        if path:  # «Отмена» даёт пустую строку
            self.load_table(path, path.split("/")[-1])

    def load_table(self, path, name):
        try:
            df = load_data(path)
        # load_data пробрасывает FileNotFoundError / PermissionError (это OSError)
        # и ошибки pandas (EmptyDataError, ParserError - это ValueError).
        # Нет интернета для примера - тоже OSError.
        except (OSError, ValueError) as err:
            QMessageBox.warning(self, "Не удалось загрузить", str(err))
            return

        numeric = df.select_dtypes(include="number")  # модели понимают только числа
        # Столбец, где все значения разные (например, PassengerId), - это номер строки,
        # а не признак. Он только мешает модели.
        id_columns = [col for col in numeric.columns if numeric[col].nunique() == len(numeric)]
        numeric = numeric.drop(columns=id_columns)
        if numeric.shape[1] < 2:
            QMessageBox.warning(self, "Мало данных", "Нужно хотя бы два числовых столбца.")
            return

        self.df = numeric
        self.source = path
        self.file_label.setText(f"{name} · {len(numeric)} строк · {numeric.shape[1]} числовых столбцов")
        self.target_box.clear()
        self.target_box.addItems(list(numeric.columns))
        if "Survived" in numeric.columns:
            self.target_box.setCurrentText("Survived")
        else:
            self.target_box.setCurrentIndex(numeric.shape[1] - 1)  # последний столбец

        warnings = check_data(numeric, self.target_box.currentText())
        if warnings:
            self.show_status("Предупреждения: " + "; ".join(warnings))
        else:
            self.show_status(f"Загружено: {name}")

    # ---------- обучение ----------
    def train(self):
        if self.df is None:
            QMessageBox.information(self, "Нет данных", "Сначала загрузите таблицу (шаг 1).")
            return

        target = self.target_box.currentText()
        title, _subtitle, name, make_model, param_grid, _import = MODELS[self.model_group.checkedId()]
        threshold = self.slider.value() / 100
        cv_score = None

        try:
            x_train, x_test, y_train, y_test = split_data(self.df, target)

            if self.scale_check.isChecked():
                pipe = make_pipeline(StandardScaler(), make_model())
            else:
                pipe = make_pipeline(make_model())

            if self.auto_check.isChecked():
                result = grid_search(pipe, x_train, y_train, param_grid)
                model = result["grid"].best_estimator_
                cv_score = result["best_score"]
            else:
                model = pipe.fit(x_train, y_train)

            y_prob = model.predict_proba(x_test)
            report = threshold_report(y_test, y_prob, threshold)

            dummy = DummyClassifier(strategy="most_frequent")
            dummy.fit(x_train, y_train)
            baseline = dummy.score(x_test, y_test)
        # Ошибки, которые пробрасывают split_data, grid_search, train_model и to_classes
        except (KeyError, ValueError, TypeError, IndexError) as err:
            QMessageBox.critical(self, "Ошибка обучения", str(err))
            return

        self.last_model = model
        self.last_name = name
        self.last_metrics = {k: float(v) for k, v in report.items() if k != "matrix"}
        self.last_metrics["baseline"] = float(baseline)  # пригодится в Истории и Сравнении
        if cv_score is not None:
            self.last_metrics["cv_score"] = float(cv_score)
        self.show_result(report, baseline)
        self.show_status(f"Обучено: {title}")

    def show_result(self, report, baseline):
        (tn, fp), (fn, tp) = report["matrix"]
        correct = int(tn + tp)
        total = int(tn + fp + fn + tp)

        self.headline.setText(
            f'Модель угадала <span style="color:#F97316">{correct} из {total}</span> примеров')
        self.dots.set_dots(correct, total - correct)
        self.legend.setText(
            f'<span style="color:#4ADE80">■</span> угадала ({correct}) &nbsp;&nbsp; '
            f'<span style="color:#C2410C">■</span> ошиблась ({total - correct})')
        self.found_label.setText(f"Нашла класс 1:\n{int(tp)} из {int(tp + fn)}")
        self.recognized_label.setText(f"Узнала класс 0:\n{int(tn)} из {int(tn + fp)}")

        accuracy = report["accuracy"]
        if accuracy <= baseline:
            self.verdict.setText(
                f"<b>Это не лучше простого угадывания</b> (baseline {baseline:.3f}). "
                "Попробуйте другой способ или поменяйте уверенность.")
            self.verdict.setStyleSheet("background:#2A2108; color:#FDE68A; border-radius:8px; padding:10px;")
        else:
            self.verdict.setText(f"<b>Лучше простого угадывания</b> на {accuracy - baseline:.3f}.")
            self.verdict.setStyleSheet("background:#0F2A1A; color:#A7F3C0; border-radius:8px; padding:10px;")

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
        except (psycopg2.Error, TypeError) as err:  # нет связи с БД или не тот тип данных
            QMessageBox.critical(self, "Ошибка БД", str(err))
            return
        self.show_status(f"Результат сохранён: эксперимент #{exp_id}")
        self.on_saved()

    def export_model(self):
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить модель",
                                              f"{self.last_name}.joblib", "Joblib (*.joblib)")
        if not path:
            return
        try:
            joblib.dump(self.last_model, path)
        except OSError as err:  # нет прав на запись, диск заполнен
            QMessageBox.critical(self, "Не удалось сохранить", str(err))
            return
        self.show_status(f"Модель сохранена: {path}")

    def show_code(self):
        """Собирает скрипт, который повторяет текущий запуск, и открывает его в «С кодом»."""
        _title, _sub, _name, _make, param_grid, import_line = MODELS[self.model_group.checkedId()]
        class_name = import_line.split()[-1]
        columns = list(self.df.columns)
        steps = f"StandardScaler(), {class_name}()" if self.scale_check.isChecked() else f"{class_name}()"
        code = (
            "from logic.core import load_data, split_data, grid_search, threshold_report\n"
            "from sklearn.pipeline import make_pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n"
            f"{import_line}\n\n"
            f"df = load_data({self.source!r})\n"
            f"df = df[{columns!r}]\n"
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
            # redirect_stdout временно отправляет print не в терминал, а в buffer
            with contextlib.redirect_stdout(buffer):
                # exec выполняет любой код пользователя. Заранее неизвестно, какая
                # ошибка в нём будет, поэтому здесь (и только здесь) ловим Exception.
                exec(code, self.namespace)  # noqa: S102
        except Exception:  # noqa: BLE001
            error = traceback.format_exc()  # полный текст ошибки с номером строки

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
        for i, (title, page) in enumerate([("Без кода", nocode), ("С кодом", code),
                                           ("Готовые модели", ready)]):
            btn = QPushButton(title)
            btn.setObjectName("segment")
            btn.setCheckable(True)
            self.segments.addButton(btn, i)
            bar.addWidget(btn)
            self.stack.addWidget(page)
        bar.addStretch()
        self.segments.button(0).setChecked(True)
        self.segments.idClicked.connect(self.stack.setCurrentIndex)

        layout = QVBoxLayout(self)
        layout.addLayout(bar)
        layout.addWidget(self.stack)

    def open_mode(self, index):
        self.segments.button(index).setChecked(True)
        self.stack.setCurrentIndex(index)


# ===========================================================================
# Вкладка «История»
# ===========================================================================
class HistoryTab(QWidget):
    COLUMNS = ("", "№", "Способ", "Дата", "Accuracy", "Recall", "Порог", "Итог")

    def __init__(self, show_status, on_compare, on_refresh):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.show_status = show_status
        self.on_compare = on_compare  # функция главного окна: открыть «Сравнение»
        self.on_refresh = on_refresh  # функция главного окна: перечитать БД
        self.experiments = []

        title = QLabel("История моделей")
        title.setObjectName("title")
        subtitle = QLabel("Каждый сохранённый запуск - строка в таблице experiments")
        subtitle.setObjectName("small")
        refresh_btn = QPushButton("Обновить")
        refresh_btn.clicked.connect(self.on_refresh)
        top = QHBoxLayout()
        heading = QVBoxLayout()
        heading.addWidget(title)
        heading.addWidget(subtitle)
        top.addLayout(heading)
        top.addStretch()
        top.addWidget(refresh_btn)

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)  # только чтение
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)  # выделяется вся строка
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)  # по ширине содержимого
        header.setSectionResizeMode(2, QHeaderView.Stretch)         # «Способ» тянется
        header.setSectionResizeMode(7, QHeaderView.Stretch)         # «Итог» тянется
        self.table.itemSelectionChanged.connect(self.show_details)

        bottom = QHBoxLayout()
        self.selected_label = QLabel("Отметьте галочками запуски для сравнения")
        self.selected_label.setObjectName("small")
        compare_btn = QPushButton("Сравнить выбранные →")
        compare_btn.setObjectName("primary")
        compare_btn.clicked.connect(self.compare_checked)
        bottom.addWidget(self.selected_label)
        bottom.addStretch()
        bottom.addWidget(compare_btn)
        self.table.itemChanged.connect(self.update_checked_count)

        center = QVBoxLayout()
        center.addLayout(top)
        center.addWidget(self.table)
        center.addLayout(bottom)

        # ----- справа: подробности выбранного запуска -----
        details = QFrame()
        details.setObjectName("card")
        details.setFixedWidth(320)
        side = QVBoxLayout(details)
        self.details_label = QLabel("Выберите строку в таблице")
        self.details_label.setWordWrap(True)
        self.details_label.setAlignment(Qt.AlignTop)
        self.delete_btn = QPushButton("Удалить запуск")
        self.delete_btn.setObjectName("danger")
        self.delete_btn.setEnabled(False)
        self.delete_btn.clicked.connect(self.delete_selected)
        side.addWidget(self.details_label)
        side.addStretch()
        side.addWidget(self.delete_btn)

        layout = QHBoxLayout(self)
        layout.addLayout(center, 1)
        layout.addWidget(details)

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
        self.update_checked_count()
        self.details_label.setText("Выберите строку в таблице")
        self.delete_btn.setEnabled(False)

    def checked_experiments(self):
        return [exp for row, exp in enumerate(self.experiments)
                if self.table.item(row, 0).checkState() == Qt.Checked]

    def update_checked_count(self):
        count = len(self.checked_experiments())
        self.selected_label.setText(f"Выбрано запусков: {count}" if count
                                    else "Отметьте галочками запуски для сравнения")

    def compare_checked(self):
        chosen = self.checked_experiments()
        if len(chosen) < 2:
            QMessageBox.information(self, "Мало запусков", "Отметьте хотя бы два запуска.")
            return
        self.on_compare(chosen)

    def current_experiment(self):
        row = self.table.currentRow()
        return self.experiments[row] if 0 <= row < len(self.experiments) else None

    def show_details(self):
        exp = self.current_experiment()
        if exp is None:
            return
        metrics = exp["metrics"]
        date = exp["created_at"]
        date_text = date.strftime("%d.%m.%Y, %H:%M") if hasattr(date, "strftime") else str(date)
        lines = "".join(
            f"<tr><td style='color:#9AA5B4; padding-right:12px'>{title}</td>"
            f"<td><b>{format_metric(metrics.get(key))}</b></td></tr>"
            for key, title, _hint in METRIC_ROWS)
        self.details_label.setText(
            f"<p style='color:#9AA5B4'>ЗАПУСК #{exp['id']}</p>"
            f"<h3>{MODEL_TITLES.get(exp['model_name'], exp['model_name'])}</h3>"
            f"<p style='color:#9AA5B4'>{date_text}</p>"
            f"<table>{lines}</table>"
            f"<p>Простое угадывание: {format_metric(metrics.get('baseline'))}</p>")
        self.delete_btn.setEnabled(True)

    def delete_selected(self):
        exp = self.current_experiment()
        if exp is None:
            return
        answer = QMessageBox.question(self, "Удалить запуск",
                                      f"Удалить запуск #{exp['id']}? Это нельзя отменить.")
        if answer != QMessageBox.Yes:
            return
        try:
            delete_experiment(exp["id"])
        except psycopg2.Error as err:
            QMessageBox.critical(self, "Ошибка БД", str(err))
            return
        self.show_status(f"Запуск #{exp['id']} удалён")
        self.on_refresh()


# ===========================================================================
# Вкладка «Сравнение»
# ===========================================================================
class CompareTab(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)

        title = QLabel("Сравнение моделей")
        title.setObjectName("title")
        self.chosen_label = QLabel("Выберите запуски на вкладке «История» и нажмите «Сравнить»")
        self.chosen_label.setObjectName("small")

        self.verdict = QLabel("")
        self.verdict.setWordWrap(True)
        self.verdict.hide()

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

        chart_card = QFrame()
        chart_card.setObjectName("card")
        chart_card.setFixedWidth(360)
        chart_box = QVBoxLayout(chart_card)
        chart_title = QLabel("Accuracy на графике")
        chart_title.setStyleSheet("font-weight:600")
        self.chart = BarChart()
        chart_box.addWidget(chart_title)
        chart_box.addWidget(self.chart)
        chart_box.addStretch()

        row = QHBoxLayout()
        row.addLayout(left, 1)
        row.addWidget(chart_card)

        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(self.chosen_label)
        layout.addWidget(self.verdict)
        layout.addLayout(row)

    def show_experiments(self, experiments):
        names = [f"#{e['id']} {MODEL_TITLES.get(e['model_name'], e['model_name'])}" for e in experiments]
        self.chosen_label.setText("Сравниваем: " + ", ".join(names))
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
        text = (f"<span style='color:#A7F3C0'>Вывод</span><br>"
                f"<b style='font-size:14pt'>Лучше всех - #{best_exp['id']} "
                f"{MODEL_TITLES.get(best_exp['model_name'], best_exp['model_name'])}</b>: "
                f"угадывает {best_acc * 100:.0f} из 100.")
        if baseline is not None:
            diff = (best_acc - baseline) * 100
            text += f" Это на {diff:.0f} из 100 лучше простого угадывания." if diff > 0 \
                else " Но это не лучше простого угадывания."
        self.verdict.setText(text)
        self.verdict.setStyleSheet("background:#0F2A1A; border:1px solid #1F5130; "
                                   "border-radius:10px; padding:14px;")
        self.verdict.show()

        bars = [(name, e["metrics"].get("accuracy") or 0, "#F97316" if e is best_exp else "#FDBA74")
                for name, e in zip(names, experiments, strict=True)]
        if baseline is not None:
            bars.append(("Угадывание", baseline, "#4B5768"))
        self.chart.set_bars(bars)


# ===========================================================================
# Вкладка «Личный кабинет»
# ===========================================================================
class AccountTab(QWidget):
    def __init__(self, on_threshold_changed):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)

        user = getpass.getuser()  # имя пользователя Windows
        name = QLabel(user)
        name.setObjectName("title")
        since = QLabel("Локальный пользователь")
        since.setObjectName("small")

        profile = QFrame()
        profile.setObjectName("card")
        profile_box = QVBoxLayout(profile)
        profile_box.addWidget(name)
        profile_box.addWidget(since)

        # Четыре карточки со статистикой
        self.runs_label = QLabel()
        self.best_label = QLabel()
        self.favorite_label = QLabel()
        self.better_label = QLabel()
        stats = QGridLayout()
        for i, label in enumerate([self.runs_label, self.best_label,
                                   self.favorite_label, self.better_label]):
            label.setObjectName("stat")
            stats.addWidget(label, i // 2, i % 2)
        self.update_stats([])

        settings = QGroupBox("Настройки")
        form = QFormLayout(settings)
        self.threshold_box = QComboBox()
        self.threshold_box.addItems(["30%", "50%", "70%"])
        self.threshold_box.setCurrentText("50%")
        # "50%" -> 50: срезаем знак процента и превращаем в число
        self.threshold_box.currentTextChanged.connect(
            lambda text: on_threshold_changed(int(text.rstrip("%"))))
        form.addRow("Порог по умолчанию", self.threshold_box)

        roles = QLabel("Вход по логину и роли пользователей (user / admin) появятся в следующей версии.")
        roles.setObjectName("hint")
        roles.setWordWrap(True)

        left = QVBoxLayout()
        left.addWidget(profile)
        left.addLayout(stats)
        left.addWidget(settings)
        left.addWidget(roles)
        left.addStretch()

        layout = QHBoxLayout(self)
        layout.addLayout(left, 1)
        layout.addStretch(1)

    def update_stats(self, experiments):
        accuracies = [e["metrics"]["accuracy"] for e in experiments if "accuracy" in e["metrics"]]
        better = sum(1 for e in experiments if compare_with_baseline(e["metrics"])[0] == "лучше угадывания")
        favorite = Counter(e["model_name"] for e in experiments).most_common(1)  # [(имя, сколько)]
        self.runs_label.setText(f"Запусков\n{len(experiments)}")
        self.best_label.setText(f"Лучшая accuracy\n{max(accuracies):.3f}" if accuracies
                                else "Лучшая accuracy\n—")
        self.favorite_label.setText(f"Чаще всего\n{MODEL_TITLES.get(favorite[0][0], favorite[0][0])}"
                                    if favorite else "Чаще всего\n—")
        self.better_label.setText(f"Лучше угадывания\n{better}")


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

        # ----- вкладки -----
        self.nocode = NoCodeTab(status, on_saved=self.refresh_experiments, on_show_code=self.show_code)
        self.code = CodeTab(status)
        self.ready = ReadyModelsTab(status, get_last_trained=self.last_trained)
        self.train_tab = TrainTab(self.nocode, self.code, self.ready)
        self.history = HistoryTab(status, on_compare=self.open_compare, on_refresh=self.refresh_experiments)
        self.compare = CompareTab()
        self.account = AccountTab(on_threshold_changed=self.nocode.set_default_threshold)
        self.docs = DocsTab()

        self.tabs = QTabWidget()
        self.tabs.setObjectName("main")
        self.tabs.setAttribute(Qt.WA_StyledBackground, True)  # тёмная полоса под вкладками
        for widget, title in [(self.train_tab, "Обучение"), (self.history, "История"),
                              (self.compare, "Сравнение"), (self.account, "Личный кабинет"),
                              (self.docs, "Документация")]:
            self.tabs.addTab(widget, title)
        brand = QLabel("ML Studio")
        brand.setObjectName("brand")
        user = QLabel(getpass.getuser())
        user.setObjectName("user")
        # Подписи слева и справа от вкладок - той же высоты, что полоса вкладок
        height = self.tabs.tabBar().sizeHint().height()
        brand.setFixedHeight(height)
        user.setFixedHeight(height)
        self.tabs.setCornerWidget(brand, Qt.TopLeftCorner)
        self.tabs.setCornerWidget(user, Qt.TopRightCorner)

        # ----- центральный виджет: вкладки + слой с кнопкой и панелью ИИ поверх -----
        central = page_widget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tabs)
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

    def show_code(self, code):
        self.code.set_code(code)
        self.train_tab.open_mode(1)

    def open_compare(self, experiments):
        self.compare.show_experiments(experiments)
        self.tabs.setCurrentWidget(self.compare)

    def refresh_experiments(self):
        """Перечитывает запуски из БД и обновляет Историю и Личный кабинет."""
        try:
            experiments = load_experiments()
        except psycopg2.Error:
            self.db_label.setText("● PostgreSQL: нет связи")
            self.db_label.setStyleSheet("color:#FCA5A5; padding-right:8px")
            return
        self.db_label.setText("● PostgreSQL")
        self.db_label.setStyleSheet("color:#86EFAC; padding-right:8px")
        self.history.set_experiments(experiments)
        self.account.update_stats(experiments)

    # ---------- панель ИИ ----------
    def ai_context(self):
        """Короткое описание экрана для ИИ: мало текста - мало токенов."""
        tab = self.tabs.tabText(self.tabs.currentIndex())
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


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
