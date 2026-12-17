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
import csv
import datetime
import io
import json
import logging
import math
import pickle
import tempfile
import time
import traceback
import types
import urllib.error
import urllib.request
from pathlib import Path
from string import Template

import joblib
import numpy as np
import pandas as pd
import psycopg2
from PyQt5.QtCore import (
    QEasingCurve,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSettings,
    QSize,
    Qt,
    QThread,
    QTimer,
    pyqtSignal,
)
from PyQt5.QtGui import (
    QColor,
    QFont,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QPolygon,
    QRegion,
)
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
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSlider,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config
from database import db as db_module
from database.db import (
    create_cabinet,
    create_tables,
    create_user,
    delete_experiment,
    get_cabinet_by_code,
    get_user,
    has_users,
    join_cabinet,
    load_experiments,
    save_experiment,
)
from logic.auth import check_password, hash_password, make_join_code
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


def ask_yes_no(parent, title, text):
    """Вопрос с кнопками «Да» и «Нет». Стандартный QMessageBox.question пишет Yes / No."""
    box = QMessageBox(QMessageBox.Question, title, text, parent=parent)
    yes = box.addButton("Да", QMessageBox.YesRole)
    box.addButton("Нет", QMessageBox.NoRole)
    box.exec_()
    return box.clickedButton() is yes  # True, только если нажали «Да»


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
     {"logisticregression__alpha": [0.01, 0.1, 1, 10, 100, 1000]},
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
    # SVC сам не умеет вероятности: CalibratedClassifierCV учит SVC, а потом «переводит»
    # его оценки в вероятности (в sklearn 1.10 это замена старому SVC(probability=True))
    ("Опорные векторы", "SVM, самая широкая полоса", "svm",
     lambda: CalibratedClassifierCV(SVC(random_state=4), ensemble=False),
     {"calibratedclassifiercv__estimator__C": [0.1, 1, 10]},
     "from sklearn.calibration import CalibratedClassifierCV\nfrom sklearn.svm import SVC"),
    # Histogram-версия бустинга: делит числа на 255 корзин, поэтому быстрая даже на 20 000 строк
    ("Градиентный бустинг", "деревья исправляют друг друга", "boosting",
     lambda: HistGradientBoostingClassifier(random_state=4),
     {"histgradientboostingclassifier__learning_rate": [0.05, 0.1, 0.3]},
     "from sklearn.ensemble import HistGradientBoostingClassifier"),
    ("Наивный Байес", "вероятности по каждому признаку", "bayes",
     lambda: GaussianNB(),
     {"gaussiannb__var_smoothing": [1e-9, 1e-6, 1e-3]},
     "from sklearn.naive_bayes import GaussianNB"),
    # max_iter - сколько раз нейросеть может пройти по всем данным, поправляя веса
    ("Нейросеть", "MLP, слой из 32 нейронов", "mlp",
     lambda: MLPClassifier(hidden_layer_sizes=(32,), max_iter=1000, random_state=4),
     {"mlpclassifier__alpha": [0.0001, 0.01, 1.0]},
     "from sklearn.neural_network import MLPClassifier"),
]
# Как модель записывается в «Показать код», если просто «Класс()» не подходит
MODEL_CODE = {
    "svm": "CalibratedClassifierCV(SVC(), ensemble=False)",
    "mlp": "MLPClassifier(hidden_layer_sizes=(32,), max_iter=1000, random_state=4)",
}
# Большие таблицы (больше 5000 строк):
# - SVC: время обучения растёт примерно как квадрат числа строк, на 16 000 строках - около
#   минуты даже с одной настройкой. Автопоиск его пропускает, вручную - после предупреждения;
# - нейросеть: early_stopping откладывает 10% строк и останавливает обучение, когда на них
#   перестаёт становиться лучше. На маленьких таблицах это вредно (10% - это 15 строк,
#   по ним не понять, когда остановиться), а на больших - быстро и надёжно.
BIG_TABLE_ROWS = 5000
SLOW_ON_BIG = {"svm"}
BIG_TABLE_GRIDS = {
    "svm": {"calibratedclassifiercv__estimator__C": [1]},  # если всё-таки выбрали вручную
    "mlp": {"mlpclassifier__alpha": [0.0001, 0.01], "mlpclassifier__early_stopping": [True]},
}


def grid_for(name, param_grid, rows):
    """Сетка настроек с учётом размера таблицы."""
    if rows > BIG_TABLE_ROWS and name in BIG_TABLE_GRIDS:
        return BIG_TABLE_GRIDS[name]
    return param_grid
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
grid = {"logisticregression__alpha": [0.01, 0.1, 1, 10, 100, 1000]}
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
<h2>Логистическая регрессия <span style="color:{accent_text}">- «Простой»</span></h2>
<p>Модель считает для каждого примера вероятность от 0 до 1. Если вероятность выше порога,
ответ - «1». Каждый признак получает вес: чем он больше, тем сильнее влияет на ответ.</p>
<p><b style="color:{good_fg}">Когда брать:</b> нужен быстрый первый результат, важно объяснить ответ,
данных немного.</p>
<p><b style="color:{accent_text}">Когда не стоит:</b> связь признаков с ответом сложная,
не «чем больше, тем лучше».</p>
<p><b>Настройка alpha.</b> Большое alpha - модель осторожная и простая. Маленькое alpha - модель
подгоняется под данные и может их запомнить вместо того, чтобы учиться.</p>""",

    "По соседям (KNN)": """
<h2>По соседям (KNN)</h2>
<p>Чтобы ответить про новый пример, модель ищет k самых похожих примеров из обучающей таблицы
и отвечает так, как ответило большинство из них.</p>
<p><b style="color:{good_fg}">Когда брать:</b> похожие объекты обычно в одном классе.</p>
<p><b style="color:{accent_text}">Когда не стоит:</b> данных очень много (поиск соседей медленный)
или признаки в разных масштабах без масштабирования.</p>
<p><b>Настройка n_neighbors</b> - сколько соседей спрашивать. Мало - модель нервная,
много - слишком усредняет.</p>""",

    "Дерево решений": """
<h2>Дерево решений</h2>
<p>Модель задаёт цепочку вопросов «да / нет», например «Класс билета = 3?», «Возраст &lt; 10?»,
и по ответам приходит к решению.</p>
<p><b style="color:{good_fg}">Когда брать:</b> хочется увидеть понятные правила «если… то…».</p>
<p><b style="color:{accent_text}">Когда не стоит:</b> глубокое дерево легко запоминает обучающие данные
(переобучение).</p>
<p><b>Настройка max_depth</b> - сколько вопросов подряд можно задать.</p>""",

    "Случайный лес": """
<h2>Случайный лес</h2>
<p>Много деревьев, каждое учится на немного разных данных. Ответ - то, за что проголосовало
большинство деревьев.</p>
<p><b style="color:{good_fg}">Когда брать:</b> нужна точность выше, чем у одного дерева.</p>
<p><b style="color:{accent_text}">Когда не стоит:</b> нужно простое объяснение каждого ответа.</p>
<p><b>Настройка n_estimators</b> - сколько деревьев в лесу.</p>""",

    "Опорные векторы (SVM)": """
<h2>Опорные векторы (SVM)</h2>
<p>Представьте точки двух цветов на листе. SVM проводит между ними границу так, чтобы
<b>полоса</b> вокруг неё была как можно шире. Точки у самого края полосы и называются
опорными векторами: только они и определяют границу.</p>
<p><b style="color:{good_fg}">Когда брать:</b> признаков много, строк - до нескольких тысяч.</p>
<p><b style="color:{accent_text}">Когда не стоит:</b> строк десятки тысяч - время обучения растёт
примерно как квадрат числа строк. На таблицах больше 5000 строк автопоиск SVM пропускает.</p>
<p><b>Настройка C</b> - насколько строго наказывать точки, попавшие внутрь полосы.
Маленькое C - полоса шире, модель проще. Большое C - граница подгоняется под каждую точку.</p>""",

    "Градиентный бустинг": """
<h2>Градиентный бустинг</h2>
<p>Деревья учатся <b>по очереди</b>: первое делает прогноз, второе учится исправлять его ошибки,
третье - ошибки первых двух, и так далее. Лес голосует, а бустинг шаг за шагом исправляет.</p>
<p><b style="color:{good_fg}">Когда брать:</b> нужна максимальная точность на таблице. На соревнованиях
по табличным данным бустинг - один из самых частых победителей.</p>
<p><b style="color:{accent_text}">Когда не стоит:</b> нужно простое объяснение каждого ответа.</p>
<p><b>Настройка learning_rate</b> - насколько сильно каждое следующее дерево исправляет ошибки.
Маленький шаг - точнее, но нужно больше деревьев.</p>""",

    "Наивный Байес": """
<h2>Наивный Байес</h2>
<p>Модель считает, насколько типично каждое значение признака для каждого класса, и перемножает
эти вероятности. «Наивный» - потому что считает признаки независимыми друг от друга,
хотя в жизни это почти никогда не так.</p>
<p><b style="color:{good_fg}">Когда брать:</b> нужен очень быстрый результат, данных мало.</p>
<p><b style="color:{accent_text}">Когда не стоит:</b> признаки сильно связаны (например, рост и вес).</p>
<p><b>Настройка var_smoothing</b> - небольшая добавка, чтобы редкие значения не давали нулевых вероятностей.</p>""",

    "Нейросеть (MLP)": """
<h2>Нейросеть (MLP)</h2>
<p>Слой из 32 «нейронов»: каждый берёт все признаки, умножает на свои веса, складывает
и пропускает через простую нелинейную функцию. Последний нейрон собирает их ответы в вероятность.
Веса подбираются постепенно: модель смотрит на ошибку и чуть-чуть сдвигает каждый вес в сторону,
где ошибка меньше (градиентный спуск). Так же учатся и большие нейросети в PyTorch.</p>
<p><b style="color:{good_fg}">Когда брать:</b> связь признаков с ответом сложная и нелинейная.</p>
<p><b style="color:{accent_text}">Когда не стоит:</b> данных мало - нейросеть легко их запоминает.</p>
<p><b>Настройка alpha</b> - штраф за большие веса, как у логистической регрессии.</p>""",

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
<table border="1" cellpadding="8" cellspacing="0" style="border-color:{border}">
<tr><th>Способ</th><th>Скорость</th><th>Понятность</th><th>Хорошо подходит, когда…</th></tr>
<tr><td>Простой</td><td>быстро</td><td>высокая</td><td>нужен базовый результат и объяснение</td></tr>
<tr><td>По соседям</td><td>медленно на больших данных</td><td>средняя</td>
<td>похожие объекты в одном классе</td></tr>
<tr><td>Дерево решений</td><td>быстро</td><td>высокая</td><td>нужны правила «если… то…»</td></tr>
<tr><td>Случайный лес</td><td>средне</td><td>низкая</td><td>нужна точность выше, чем у дерева</td></tr>
<tr><td>Опорные векторы</td><td>очень медленно на больших данных</td><td>низкая</td>
<td>много признаков, строк до нескольких тысяч</td></tr>
<tr><td>Градиентный бустинг</td><td>быстро</td><td>низкая</td><td>нужна максимальная точность на таблице</td></tr>
<tr><td>Наивный Байес</td><td>очень быстро</td><td>средняя</td><td>данных мало, нужен быстрый ответ</td></tr>
<tr><td>Нейросеть</td><td>средне</td><td>низкая</td><td>связь признаков и ответа сложная</td></tr>
</table>""",
}

# Стили, как CSS. objectName (#имя) позволяет красить отдельные виджеты.
# ===========================================================================
# Темы оформления: палитры, из которых собирается стиль всего приложения
# ===========================================================================
def mix(color_a, color_b, part):
    """Смешивает два цвета: part=0 - первый, part=1 - второй, 0.3 - на 30% ближе ко второму."""
    a = [int(color_a[i:i + 2], 16) for i in (1, 3, 5)]  # "#1E1E1E" -> [30, 30, 30]
    b = [int(color_b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * part):02X}" for x, y in zip(a, b, strict=True))


def make_theme(name, about, bg, side, card, raised, border, text, text2, muted,
               accent, on_accent, accent_text, good, bad):
    """Из 13 основных цветов досчитывает остальные оттенки, чтобы не задавать их вручную.

    Фон - самый тёмный, карточки светлее, поля ввода ещё светлее:
    в тёмной теме «выше» значит «светлее», иначе блоки выглядят как дыры.
    """
    warn = "#E3B341"
    return {
        "name": name, "about": about,
        "bg": bg, "side": side, "card": card, "raised": raised, "border": border,
        "text": text, "text2": text2, "muted": muted,
        "accent": accent, "on_accent": on_accent, "accent_text": accent_text,
        "accent_hover": mix(accent, text, 0.18),
        "sel": mix(side, accent, 0.2),          # выбранный пункт меню, отмеченная строка
        "hover": mix(side, text, 0.06),
        "disabled": mix(card, muted, 0.5),
        "good_strong": mix(good, text, 0.15), "bad_strong": mix(bad, text, 0.2),
        "good": good, "good_bg": mix(card, good, 0.13), "good_bd": mix(card, good, 0.35),
        "good_fg": mix(text, good, 0.45),
        "bad": bad, "bad_bg": mix(card, bad, 0.13), "bad_bd": mix(card, bad, 0.35),
        "bad_fg": mix(text, bad, 0.45),
        "warn_bg": mix(card, warn, 0.13), "warn_bd": mix(card, warn, 0.35), "warn_fg": mix(text, warn, 0.45),
        "other": mix(card, text2, 0.55),        # «не лучший» столбик на графике
    }


# Ключ -> палитра. Первые четыре - по мотивам известных приложений,
# дальше - популярные темы для редакторов кода и две свои.
THEMES = {
    "neon": make_theme("Ночной неон", "почти чёрный фон и сочный зелёный, как в музыкальных плеерах",
                       "#121212", "#000000", "#1E1E1E", "#2A2A2A", "#333333", "#FFFFFF", "#D2D2D2",
                       "#A7A7A7", "#1ED760", "#000000", "#1ED760", "#1ED760", "#F15E6C"),
    "graphite": make_theme("Полночный графит", "серо-синий графит и спокойный синий",
                           "#22272E", "#1C2128", "#2D333B", "#373E47", "#444C56", "#ADBAC7", "#C5D1DE",
                           "#96A2B0", "#316DCA", "#FFFFFF", "#6CB6FF", "#57AB5A", "#E5534B"),
    "cosmos": make_theme("Тихий космос", "нейтральный чёрный и один фиолетовый акцент",
                         "#111113", "#0B0B0D", "#1A1A1E", "#232328", "#2E2E35", "#EDEDF0", "#C9C9D1",
                         "#8E8E99", "#5E6AD2", "#FFFFFF", "#9BA3F0", "#4CB782", "#EB5757"),
    "blue_hour": make_theme("Синий час", "мягкий серый для долгой работы и сине-фиолетовый",
                            "#313338", "#2B2D31", "#383A40", "#41434A", "#4E5058", "#F2F3F5", "#DBDEE1",
                            "#B5BAC1", "#5865F2", "#FFFFFF", "#A4ACF8", "#23A55A", "#F23F43"),
    "polar": make_theme("Полярная ночь", "холодный северный серо-синий и ледяной голубой",
                        "#2E3440", "#272C36", "#3B4252", "#434C5E", "#4C566A", "#ECEFF4", "#D8DEE9",
                        "#AEB7C7", "#88C0D0", "#2E3440", "#88C0D0", "#A3BE8C", "#BF616A"),
    "count": make_theme("Граф Дракула", "фиолетовые сумерки и неоновая сирень",
                        "#282A36", "#21222C", "#343746", "#3E4154", "#4D5066", "#F8F8F2", "#E0E0DA",
                        "#B4B9D4", "#BD93F9", "#21222C", "#BD93F9", "#50FA7B", "#FF5555"),
    "mocha": make_theme("Лавандовый мокко", "пастельная лаванда на мягком тёмно-синем",
                        "#1E1E2E", "#181825", "#313244", "#3A3B50", "#45475A", "#CDD6F4", "#BAC2DE",
                        "#A6ADC8", "#CBA6F7", "#1E1E2E", "#CBA6F7", "#A6E3A1", "#F38BA8"),
    "vinyl": make_theme("Ретро-винил", "тёплый коричнево-серый и жёлтый, как старая пластинка",
                        "#282828", "#1D2021", "#32302F", "#3C3836", "#504945", "#EBDBB2", "#D5C4A1",
                        "#BDAE93", "#FABD2F", "#282828", "#FABD2F", "#B8BB26", "#FB4934"),
    "fireplace": make_theme("Кофейня у камина", "кофейный фон и кирпично-красный",
                            "#1B1615", "#141011", "#262019", "#30281F", "#4A3B37", "#F3EDEA", "#D9CFCA",
                            "#B5A8A3", "#B5452E", "#FFFFFF", "#E8806A", "#7FBF8E", "#E27A6E"),
    "taiga": make_theme("Мятная тайга", "глубокий зелёно-серый и свежая мята",
                        "#141C19", "#0F1513", "#1C2622", "#24302B", "#33423B", "#E8F0EC", "#C8D6CF",
                        "#9FB3A9", "#4FD1A1", "#0F1513", "#6EE0B5", "#6EE0B5", "#F08A7E"),
}
DEFAULT_THEME = "neon"
T = dict(THEMES[DEFAULT_THEME])  # текущая палитра; виджеты берут цвета отсюда


def set_theme(key):
    """Меняет текущую палитру. Стиль окна потом пересобирается через make_style()."""
    T.clear()
    T.update(THEMES.get(key, THEMES[DEFAULT_THEME]))  # неизвестный ключ - тема по умолчанию


def themed(html):
    """Подставляет цвета текущей темы в готовый HTML (статьи Документации)."""
    for key in ("accent_text", "good_fg", "border"):
        html = html.replace("{" + key + "}", T[key])
    return html


STYLE_TEMPLATE = Template("""
QWidget { color: $text; font-family: "Segoe UI"; font-size: 10pt; }
QMainWindow, QWidget#page { background: $bg; }
QLabel#brand { color: $accent_text; font-weight: 700; font-size: 12pt; padding: 0 12px; }
QLabel#user { color: $muted; font-size: 9pt; padding: 6px 12px 0 12px; }
QGroupBox, QFrame#card { background: $card; border: 1px solid $border; border-radius: 10px; }
QGroupBox { margin-top: 14px; padding: 18px 12px 12px 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; color: $accent_text; }
QLabel { background: transparent; }
QLabel#hint, QLabel#small { color: $muted; font-size: 9pt; }
QLabel#caption { color: $muted; font-size: 9pt; font-weight: 600; }
QLabel#headline { font-size: 18pt; font-weight: 700; }
QLabel#title { font-size: 16pt; font-weight: 700; }
QLabel#stat { background: $raised; border: 1px solid $border; border-radius: 8px; padding: 10px; font-size: 12pt; }
QPushButton { background: $raised; border: 1px solid $border; border-radius: 6px; padding: 8px 12px; }
QPushButton:hover { border-color: $accent; }
QPushButton:disabled { color: $disabled; }
QPushButton:checked { background: $sel; border: 2px solid $accent; }
QPushButton#primary { background: $accent; color: $on_accent; font-weight: 700; border: 0; padding: 12px; }
QPushButton#primary:hover { background: $accent_hover; }
QPushButton#primary:disabled { background: $raised; color: $disabled; }
QPushButton#danger { background: transparent; color: $bad_fg; border: 1px solid $bad_bd; }
QPushButton#danger:disabled { color: $disabled; border-color: $border; }
QPushButton#link { background: transparent; border: 0; color: $accent_text; text-decoration: underline; }
QPushButton#segment { background: $card; color: $text2; border: 1px solid $border; border-radius: 16px; padding: 8px 18px; }
QPushButton#segment:checked { background: $accent; color: $on_accent; border: 1px solid $accent; }
QComboBox, QPlainTextEdit, QListWidget, QLineEdit, QDoubleSpinBox {
    background: $raised; border: 1px solid $border; border-radius: 6px; padding: 6px; }
QPlainTextEdit#mono, QListWidget#mono { font-family: Consolas, monospace; }
QListWidget#nav { background: transparent; border: 0; }
QListWidget#nav::item { padding: 8px; border-radius: 6px; }
QListWidget#nav::item:selected { background: $sel; color: $text; }
QTableWidget { background: $card; border: 1px solid $border; border-radius: 10px; gridline-color: $border; }
QTableWidget::item:selected { background: $sel; color: $text; }
QHeaderView, QTableCornerButton::section { background: $raised; border: 0; }
QHeaderView::section { background: $raised; color: $muted; border: 0; border-bottom: 1px solid $border; padding: 8px; }
QTextBrowser { background: $card; border: 1px solid $border; border-radius: 10px; padding: 12px; }
QProgressBar { background: $raised; border: 0; border-radius: 5px; max-height: 10px; }
QProgressBar::chunk { background: $good; border-radius: 5px; }
QFrame#aipanel { background: $card; border-left: 1px solid $border; }
QStatusBar { background: $side; color: $muted; }
QSlider::groove:horizontal { height: 4px; background: $border; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 2px; }
QSlider::handle:horizontal { background: $accent; width: 16px; margin: -6px 0; border-radius: 8px; }
/* Окна сообщений (QMessageBox): по умолчанию Windows рисует их светлыми */
QMessageBox, QDialog { background: $card; }
QMessageBox QLabel { color: $text; font-size: 10pt; }
QMessageBox QPushButton { min-width: 80px; }
/* Выпадающий список у QComboBox: без этого Qt рисует его белым, а текст у нас светлый */
QComboBox QAbstractItemView { background: $raised; color: $text; border: 1px solid $border;
    outline: 0; padding: 4px; selection-background-color: $accent; selection-color: $on_accent; }
QComboBox QAbstractItemView::item { min-height: 30px; padding: 0 8px; }
QFrame#sidebar { background: $side; border-right: 1px solid $border; }
QPushButton#navbtn { background: transparent; border: 0; border-radius: 8px; color: $text2;
    text-align: left; padding: 10px 12px; }
QPushButton#navbtn:hover { background: $hover; }
QPushButton#navbtn:checked { background: $sel; border: 0; color: $text; font-weight: 600; }
QLabel#bignum { color: $accent_text; font-size: 40pt; font-weight: 700; }
QLabel#field { color: $muted; font-size: 9pt; }
QPushButton#toggle { background: transparent; border: 0; color: $text2; font-weight: 600;
    text-align: left; padding: 6px 0; }
QPushButton#toggle:checked { background: transparent; border: 0; }
QFrame#actionbar { background: $card; border: 1px solid $accent; border-radius: 10px; }
QFrame#vsep { background: $border; border: 0; }
/* Выпадающий список: вместо серого прямоугольника справа - просто стрелка вниз */
QComboBox { padding: 6px 30px 6px 10px; min-height: 22px; }
QComboBox:hover { border-color: $muted; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right;
    width: 28px; border: 0; background: transparent; }
QComboBox::down-arrow { image: url("$chevron"); width: 12px; height: 12px; }
/* Галочки (в настройках и в таблице Истории) - заметная рамка, отмеченная - цвета акцента */
QCheckBox::indicator, QTableWidget::indicator { width: 16px; height: 16px; border: 1px solid $muted;
    border-radius: 4px; background: $raised; }
QCheckBox::indicator:checked, QTableWidget::indicator:checked { background: $accent;
    border-color: $accent; image: url("$check"); }
/* Полосы прокрутки в цветах темы: тонкие, без кнопок-стрелок */
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: $border; border-radius: 3px; min-height: 30px; }
QScrollBar::handle:horizontal { background: $border; border-radius: 3px; min-width: 30px; }
QScrollBar::handle:hover { background: $muted; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; border: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
""")


ICONS = {
    "chevron": '<path d="M2 4l4 4 4-4" fill="none" stroke="{c}" stroke-width="1.8" '
               'stroke-linecap="round" stroke-linejoin="round"/>',
    "check": '<path d="M2.5 6.2l2.3 2.3 4.7-5" fill="none" stroke="{c}" stroke-width="1.8" '
             'stroke-linecap="round" stroke-linejoin="round"/>',
}


def icon_file(kind, color):
    """Рисует маленькую иконку (стрелку или галочку) нужного цвета в SVG-файл и возвращает путь.

    Таблица стилей Qt умеет брать картинку только из файла, поэтому иконки
    кладём во временную папку - для каждого цвета свой файл.
    """
    path = Path(tempfile.gettempdir()) / f"mlstudio_{kind}_{color.lstrip('#')}.svg"
    if not path.exists():
        path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12">'
                        + ICONS[kind].format(c=color) + "</svg>", encoding="utf-8")
    return path.as_posix()  # прямые слэши: Qt не понимает «\\» в url()


def make_style():
    """Собирает таблицу стилей из шаблона и текущей палитры T: $bg -> T["bg"] и т. д."""
    return STYLE_TEMPLATE.substitute(T, chevron=icon_file("chevron", T["muted"]),
                                     check=icon_file("check", T["on_accent"]))


STYLE = make_style()  # стиль по умолчанию - его берёт main.py при запуске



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
        return "—", T["muted"]
    if accuracy > baseline + 0.001:
        return "лучше угадывания", T["good_fg"]
    if accuracy < baseline - 0.001:
        return "хуже угадывания", T["bad_fg"]
    return "как угадывание", T["warn_fg"]


# ===========================================================================
# Рисованные виджеты
# ===========================================================================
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
            painter.setPen(QColor(T["text"]))
            painter.drawText(0, top, width, 18, Qt.AlignLeft, label)
            painter.drawText(0, top, width, 18, Qt.AlignRight, f"{value:.3f}")
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(T["raised"]))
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
        painter.setBrush(QColor(T["accent_hover"] if self.underMouse() else T["accent"]))
        painter.drawPolygon(self.shape())

        # Текст сверху вниз: переносим начало координат в центр и поворачиваем на 90°
        painter.setPen(QColor(T["on_accent"]))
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
        self.auto_results = []    # результаты автопоиска: все способы из MODELS
        self.table_name = ""
        self.example_key = None   # ключ встроенного примера sklearn, если таблица оттуда
        self.last_view = None     # последний показанный результат - перерисуем его в новой теме
        self.user_id = None       # кто вошёл - главное окно подставит id, с ним сохраняются запуски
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
        row.setAlignment(Qt.AlignTop)

        # 1. Таблица: один выпадающий список - текущий файл, «Открыть CSV…» и готовые датасеты.
        #    Так все поля панели одной высоты и стоят на одной линии.
        self.table_box = QComboBox()
        self.table_box.addItem("Выберите таблицу…")  # строка 0 - показывает, что загружено
        self.table_box.addItem("Открыть CSV…", "open")
        self.table_box.insertSeparator(2)
        for text, key in EXAMPLES:
            self.table_box.addItem(text, key)
        self.table_box.activated.connect(self.pick_table)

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

        # Одна высота для всех полей и кнопок панели - тогда они стоят ровно в линию
        for widget in (self.table_box, self.target_box, self.model_box, self.settings_btn, train_btn):
            widget.setFixedHeight(40)
        row.addLayout(self.field("Таблица", self.table_box), 3)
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

        # Справа от цифры - две строки: где модель права и где ошиблась
        self.good_label = QLabel("")
        self.bad_label = QLabel("")
        lines = QVBoxLayout()
        lines.setSpacing(12)
        lines.addStretch()
        for label in (self.good_label, self.bad_label):
            label.setTextFormat(Qt.RichText)  # чтобы работали цвета и <b> в тексте
            lines.addWidget(label)
        lines.addStretch()
        self.separator = QFrame()
        self.separator.setObjectName("vsep")  # тонкая вертикальная линия между цифрой и строками
        self.separator.setFixedWidth(1)
        self.separator.hide()
        top = QHBoxLayout()
        top.setSpacing(24)
        top.addLayout(number)
        top.addWidget(self.separator)
        top.addLayout(lines, 1)

        self.verdict = QLabel("")
        self.verdict.setWordWrap(True)
        self.verdict.hide()

        # Рейтинг способов - виден только после «Найти лучший автоматически»
        self.board = QTableWidget(0, 5)
        self.board.setHorizontalHeaderLabels(["Место", "Способ", "Лучшие настройки", "Оценка CV", "На тесте"])
        self.board.verticalHeader().hide()
        self.board.verticalHeader().setDefaultSectionSize(26)  # строки пониже - таблица компактнее
        self.board.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.board.setSelectionMode(QAbstractItemView.NoSelection)
        self.board.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.board.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.board.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # высоту подгоняем под число строк
        self.board.hide()

        # Метрики на экране не показываем (лишний мелкий текст), но их текст
        # нужен «Спросить ИИ», поэтому label есть, просто не добавлен в layout
        self.metrics_label = QLabel("")

        actions = QHBoxLayout()
        # Сохранить и скачать - главные действия после обучения, выделены как «Обучить»
        self.save_btn = QPushButton("Сохранить")
        self.save_btn.setObjectName("primary")
        self.save_btn.clicked.connect(self.save_to_db)
        self.export_btn = QPushButton("Скачать модель")
        self.export_btn.setObjectName("primary")
        self.export_btn.clicked.connect(self.export_model)
        self.save_all_btn = QPushButton(f"Сохранить все {len(MODELS)}")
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
        box.addSpacing(16)  # воздух между результатом и таблицей
        box.addWidget(self.board)
        box.addWidget(self.verdict)
        box.addStretch(1)  # свободное место уходит сюда, кнопки прижаты к низу
        box.addLayout(actions)
        return card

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
    def pick_table(self, index):
        key = self.table_box.itemData(index)
        self.table_box.setCurrentIndex(0)  # в поле всегда видно загруженную таблицу
        if key == "open":
            self.open_file()
        elif key:
            self.load_example(key, self.table_box.itemText(index).split(" - ")[0])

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
        self.table_box.setItemText(0, f"{name} · {plural(len(numeric), 'строка', 'строки', 'строк')}")
        self.table_box.setToolTip(f"{numeric.shape[1]} числовых столбцов")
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

        if not auto:
            name = MODELS[self.model_box.currentIndex() - 1][2]
            if name in SLOW_ON_BIG and len(self.df) > BIG_TABLE_ROWS and not ask_yes_no(
                    self, "Долгое обучение",
                    f"В таблице {len(self.df)} строк. Опорные векторы на таких данных учатся "
                    "минуту и дольше, программа в это время не отвечает. Продолжить?"):
                return

        # Поиск по всем способам занимает несколько секунд - показываем часики
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.show_status("Ищем лучший способ…" if auto else "Обучаем…")
        QApplication.processEvents()  # чтобы надпись успела появиться
        self.last_positive, self.last_cut = positive, cut  # нужны «Показать код»
        try:
            data = make_binary_target(self.df, target, positive=positive, threshold=cut)
            x_train, x_test, y_train, y_test = split_data(data, target)

            if auto:
                results = find_best_model(self.make_candidates(len(x_train)), x_train, y_train)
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

        self.last_view = (best["report"], baseline, results if auto else None)  # для смены темы
        self.show_result(best["report"], baseline)
        self.show_board(results if auto else None)
        skipped = ""
        if auto and len(x_train) > BIG_TABLE_ROWS:
            skipped = " · опорные векторы пропущены: больше 5000 строк, учатся слишком долго"
        self.show_status(f"Лучший способ: {MODEL_TITLES[best['name']]}{skipped}" if auto
                         else f"Обучено: {MODEL_TITLES[best['name']]}")

    def make_candidates(self, rows):
        """Все способы из MODELS в виде (имя, pipeline, сетка) - для автопоиска."""
        candidates = []
        for _title, _sub, name, make_model, param_grid, _import in MODELS:
            if rows > BIG_TABLE_ROWS and name in SLOW_ON_BIG:
                continue  # слишком долго на больших таблицах
            candidates.append((name, self.make_pipe(make_model), grid_for(name, param_grid, rows)))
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
            result = grid_search(pipe, x_train, y_train, grid_for(name, param_grid, len(x_train)))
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
        self.save_all_btn.setVisible(visible)
        if not visible:
            return
        self.big_label.setText(f"{results[0]['report']['accuracy']:.0%}")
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
                    item.setForeground(QColor(T["accent_text"]))
                self.board.setItem(row, col, item)
        # Высоту считаем по настоящим размерам: на Windows шрифт и строки бывают выше, чем у нас
        rows_height = sum(self.board.rowHeight(r) for r in range(self.board.rowCount()))
        header = self.board.horizontalHeader()
        header_height = max(header.height(), header.sizeHint().height())  # пока не показан, height() бывает 0
        self.board.setFixedHeight(header_height + rows_height
                                  + 2 * self.board.frameWidth())

    def restyle(self):
        """После смены темы заново показывает последний результат уже новыми цветами."""
        if self.last_view is not None:
            report, baseline, results = self.last_view
            self.show_result(report, baseline)
            self.show_board(results)

    @staticmethod
    def box_style(kind):
        """Стиль плашки с выводом: kind - "good", "warn" или "bad" (цвета из текущей темы)."""
        return (f"background:{T[kind + '_bg']}; color:{T[kind + '_fg']}; "
                f"border:1px solid {T[kind + '_bd']}; border-radius:8px; padding:10px;")

    def show_result(self, report, baseline):
        (tn, fp), (fn, tp) = report["matrix"]
        correct = int(tn + tp)
        total = int(tn + fp + fn + tp)

        self.big_label.setText(f"{correct / total:.0%}")
        self.sub_label.hide()  # подсказка «Загрузите таблицу…» больше не нужна
        line = ('<span style="color:{dot}">●</span>&nbsp; <b style="color:{strong}; font-size:12pt">{title}</b>'
                '&nbsp;&nbsp;<span style="color:{small}">{details}</span>')
        self.good_label.setText(line.format(
            dot=T["good"], strong=T["good_strong"], small=T["text2"],
            title=f"Угадала {correct} из {total}", details=f"класс 1: {int(tp)} · класс 0: {int(tn)}"))
        # fp - сказала «1», а там 0; fn - сказала «0», а там 1
        self.bad_label.setText(line.format(
            dot=T["bad"], strong=T["bad_strong"], small=T["text2"],
            title=f"Ошиблась {total - correct} из {total}",
            details=f"лишний класс 1: {int(fp)} · лишний класс 0: {int(fn)}"))
        self.separator.show()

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
            self.verdict.setStyleSheet(self.box_style("bad"))
        elif diff <= 0:
            self.verdict.setText(
                f"<b>Не лучше простого угадывания.</b> Модель угадала {correct} из {total}, "
                f"а если всем отвечать самым частым классом - {guessed} из {total}. "
                "Попробуйте другой способ или поменяйте уверенность.")
            self.verdict.setStyleSheet(self.box_style("warn"))
        else:
            self.verdict.setText(
                f"<b>Лучше простого угадывания</b> на {diff} из {total} "
                f"(угадывание дало бы {guessed} из {total}).")
            self.verdict.setStyleSheet(self.box_style("good"))
        self.verdict.show()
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
            exp_id = save_experiment(self.last_name, self.last_metrics, self.user_id)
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
                save_experiment(result["name"], result["metrics"], self.user_id)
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
        model_code = MODEL_CODE.get(_name, f"{import_line.split()[-1]}()")
        columns = list(self.df.columns)
        steps = f"StandardScaler(), {model_code}" if self.scale_check.isChecked() else model_code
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
                f"grid = {grid_for(_name, param_grid, len(self.df))!r}\n"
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
        self.answer.setStyleSheet(f"font-size:16pt; font-weight:700; color:{T['good_fg'] if is_one else T['bad_fg']}")
        self.confidence.setValue(round(sure * 100))
        color = T["good"] if is_one else T["bad"]  # цвет полосы как у ответа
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

        self.can_run = True  # разрешено ли выполнять код (решает администратор)
        run_btn = QPushButton("▶  Выполнить   Ctrl+Enter")
        run_btn.setObjectName("primary")
        run_btn.clicked.connect(self.run_code)
        self.run_btn = run_btn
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

    def set_can_run(self, allowed):
        """exec выполняет любой код на компьютере, поэтому ученикам это разрешает администратор."""
        self.can_run = allowed
        self.run_btn.setEnabled(allowed)
        if not allowed:
            self.run_btn.setToolTip("Выполнять код может только тот, кому разрешил администратор")
            self.console.setPlainText("Код можно читать и менять, но выполнять его разрешает администратор.")

    def run_code(self):
        if not self.can_run:  # проверка ещё и здесь: Ctrl+Enter работает и без кнопки
            return
        code = self.editor.toPlainText()
        buffer = io.StringIO()  # сюда попадёт всё, что код напечатает через print
        self.namespace = {}
        error = None

        self.console.appendPlainText(">>> запуск")
        try:
            with contextlib.redirect_stdout(buffer):
                exec(code, self.namespace)  # noqa: S102
        # Код пишет пользователь, он может упасть с любой ошибкой - поэтому ловим все
        except Exception as err:  # noqa: BLE001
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
            painter.setBrush(QColor(T["raised"]))
            painter.drawRoundedRect(self.rect(), 6, 6)
            return
        green = round(self.width() * self.share)
        painter.setBrush(QColor(T["good"]))
        painter.drawRect(0, 0, green, self.height())
        painter.setBrush(QColor(T["bad"]))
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
            f'<span style="color:{T["good_fg"]}"><b>{one:g}:</b> {counts[one]} ({share:.0%})</span>'
            f'&nbsp;&nbsp;&nbsp;<span style="color:{T["bad_fg"]}"><b>{zero:g}:</b> {counts[zero]} ({1 - share:.0%})</span>')
        self.balance_note.setText(
            f"Если всем отвечать самым частым классом, угадаешь {max(share, 1 - share):.0%}. "
            "Это и есть простое угадывание: хорошая модель должна быть лучше.")


# ===========================================================================
# Раздел «Рисование»: холст, на котором модель угадывает нарисованную цифру
# ===========================================================================
CANVAS_SIZE = 420  # холст 420×420; размеры ниже считаются от него, чтобы при смене всё осталось в пропорции
GUIDE_MARGIN = CANVAS_SIZE * 3 // 28  # пунктирная рамка: рисунок у самого края обрезается, и модель видит не ту форму
MIN_DRAWING = CANVAS_SIZE // 7  # рисунок меньше седьмой части холста после обрезки раздуется в кляксу - просим крупнее
PEN_WIDTH = CANVAS_SIZE * 3 // 28  # толстое перо (30 на холсте 280), как маркер: в load_digits линии толстые (цифра «1» - полоса в 2 клетки из 8)


class DrawCanvas(QWidget):
    """Холст для рисования мышкой. Рисунок хранится в QImage, где важна только прозрачность:
    0 - пусто, 255 - закрашено. Цвет пера берётся из темы только при показе."""

    def __init__(self, on_drawn):
        super().__init__()
        self.on_drawn = on_drawn  # вызываем, когда отпустили кнопку мыши - можно угадывать
        self.setFixedSize(CANVAS_SIZE, CANVAS_SIZE)
        self.setCursor(Qt.CrossCursor)
        self.image = QImage(CANVAS_SIZE, CANVAS_SIZE, QImage.Format_ARGB32_Premultiplied)
        self.last_point = None
        self.clear()

    def clear(self):
        self.image.fill(Qt.transparent)
        self.update()

    def is_empty(self):
        return self.ink().max() == 0

    def ink(self):
        """Рисунок как массив numpy 280×280 из чисел 0..1 - его и получает drawing_to_digit."""
        alpha = self.image.convertToFormat(QImage.Format_Alpha8)
        ptr = alpha.constBits()
        ptr.setsize(alpha.sizeInBytes())
        # bytesPerLine бывает больше ширины (строки выравниваются), поэтому обрезаем до 280
        rows = np.frombuffer(ptr, dtype=np.uint8).reshape(CANVAS_SIZE, alpha.bytesPerLine())
        return rows[:, :CANVAS_SIZE] / 255.0

    def draw_line(self, start, end):
        painter = QPainter(self.image)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("white"), PEN_WIDTH, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        if start == end:
            painter.drawPoint(start)  # линию нулевой длины Qt не рисует, а точку - да
        else:
            painter.drawLine(start, end)
        painter.end()
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.last_point = event.pos()
            self.draw_line(self.last_point, self.last_point)  # точка от одного клика

    def mouseMoveEvent(self, event):
        if self.last_point is not None:
            self.draw_line(self.last_point, event.pos())
            self.last_point = event.pos()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.last_point is not None:
            self.last_point = None
            self.on_drawn()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(T["border"]), 1))
        painter.setBrush(QColor(T["raised"]))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)
        # Красим рисунок в цвет темы: SourceIn оставляет цвет только там, где рисунок не прозрачный
        colored = QImage(self.image)
        tint = QPainter(colored)
        tint.setCompositionMode(QPainter.CompositionMode_SourceIn)
        tint.fillRect(colored.rect(), QColor(T["text"]))
        tint.end()
        guide = QPen(QColor(T["muted"]), 1, Qt.DashLine)
        painter.setPen(guide)
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(QRectF(self.rect()).adjusted(GUIDE_MARGIN, GUIDE_MARGIN, -GUIDE_MARGIN, -GUIDE_MARGIN))
        painter.drawImage(0, 0, colored)
        if self.is_empty():
            painter.setPen(QColor(T["muted"]))
            painter.drawText(self.rect(), Qt.AlignCenter, "Нарисуйте цифру\nвнутри рамки")

    def drawing_size(self):
        """Больший из размеров рисунка в пикселях (ширина или высота), 0 - если пусто."""
        filled = self.ink() > 0.5
        if not filled.any():
            return 0
        rows = np.where(filled.any(axis=1))[0]
        cols = np.where(filled.any(axis=0))[0]
        return max(rows[-1] - rows[0], cols[-1] - cols[0]) + 1


class PixelGrid(QWidget):
    """Картинка 8×8 крупно: так рисунок выглядит для модели (числа 0..16 -> яркость)."""

    def __init__(self):
        super().__init__()
        self.image = None
        self.setFixedSize(240, 240)  # 8 клеток по 30 пикселей

    def set_image(self, image):
        self.image = None if image is None else np.asarray(image, dtype=float)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        cell = self.width() / 8
        painter.fillRect(self.rect(), QColor(T["raised"]))
        ink = QColor(T["accent"])
        for row in range(8):
            for col in range(8):
                value = 0.0 if self.image is None else self.image[row, col]
                if value > 0:
                    ink.setAlphaF(min(value / 16, 1.0))
                    painter.fillRect(QRectF(col * cell, row * cell, cell, cell), ink)
        painter.setPen(QPen(QColor(T["border"]), 1))
        for i in range(9):
            painter.drawLine(QPointF(i * cell, 0), QPointF(i * cell, self.height()))
            painter.drawLine(QPointF(0, i * cell), QPointF(self.width(), i * cell))


class ProbabilityBars(QWidget):
    """Десять полосок: насколько модель уверена, что это 0, 1, …, 9."""

    def __init__(self):
        super().__init__()
        self.probabilities = None
        self.setFixedWidth(380)
        self.setFixedHeight(10 * 30)

    def set_probabilities(self, probabilities):
        self.probabilities = probabilities
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        best = None if self.probabilities is None else int(np.argmax(self.probabilities))
        label_w, value_w, row_h = 26, 56, 30
        bar_w = self.width() - label_w - value_w
        for digit in range(10):
            y = digit * row_h
            p = 0.0 if self.probabilities is None else self.probabilities[digit]
            color = QColor(T["accent"]) if digit == best else QColor(T["muted"])
            painter.setPen(QColor(T["accent_text"] if digit == best else T["text"]))
            painter.drawText(QRectF(0, y, label_w, row_h), Qt.AlignVCenter | Qt.AlignLeft, str(digit))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(T["raised"]))
            painter.drawRoundedRect(QRectF(label_w, y + 6, bar_w, row_h - 12), 4, 4)
            if p > 0:
                painter.setBrush(color)
                painter.drawRoundedRect(QRectF(label_w, y + 6, max(bar_w * p, 4), row_h - 12), 4, 4)
            painter.setPen(QColor(T["text"] if digit == best else T["muted"]))
            painter.drawText(QRectF(label_w + bar_w, y, value_w, row_h), Qt.AlignVCenter | Qt.AlignRight,
                             f"{p:.0%}")


class DrawTab(QWidget):
    """Нарисуйте цифру - модель, обученная на load_digits, скажет, что это."""

    def __init__(self, show_status):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.show_status = show_status
        self.trained = None  # словарь из train_digit_model; учим при первом открытии раздела

        title = QLabel("Рисование")
        title.setObjectName("title")
        self.model_info = QLabel("Модель ещё не обучена")
        self.model_info.setObjectName("hint")
        header = QHBoxLayout()
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self.model_info)

        self.canvas = DrawCanvas(on_drawn=self.recognize)
        clear_btn = QPushButton("Очистить")
        clear_btn.clicked.connect(self.clear)
        sample_btn = QPushButton("Картинка из набора")
        sample_btn.setToolTip("Случайная цифра из тестовой части load_digits, которую модель не видела")
        sample_btn.clicked.connect(self.show_sample)
        buttons = QHBoxLayout()
        buttons.addWidget(clear_btn)
        buttons.addWidget(sample_btn)
        buttons.addStretch()
        left = QVBoxLayout()
        left.addWidget(self.canvas)
        left.addLayout(buttons)
        left.addStretch()

        self.answer = QLabel("—")
        self.answer.setObjectName("bignum")
        self.answer_note = QLabel("Нарисуйте цифру слева и отпустите кнопку мыши")
        self.answer_note.setWordWrap(True)
        self.bars = ProbabilityBars()
        self.grid = PixelGrid()
        grid_title = QLabel("Что видит модель: 8×8, как в наборе")
        grid_title.setObjectName("caption")
        right = QVBoxLayout()
        right.addWidget(self.answer)
        right.addWidget(self.answer_note)
        right.addSpacing(8)
        right.addWidget(self.bars)
        right.addSpacing(12)
        right.addWidget(grid_title)
        right.addWidget(self.grid)
        right.addStretch()

        body = QHBoxLayout()
        body.addLayout(left)
        body.addSpacing(40)
        body.addLayout(right)
        body.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addLayout(header)
        layout.addSpacing(8)
        layout.addLayout(body)

    def digits_module(self):
        """logic/digits.py пишется отдельно: пока его нет, раздел объясняет, чего не хватает."""
        try:
            from logic import digits
        except ImportError as err:
            self.answer_note.setText(f"Нужен файл logic/digits.py ({err})")
            return None
        missing = [name for name in ("train_digit_model", "drawing_to_digit", "predict_digit")
                   if not hasattr(digits, name)]
        if missing:
            self.answer_note.setText("В logic/digits.py не хватает: " + ", ".join(missing))
            return None
        return digits

    def ensure_model(self):
        """Учим модель один раз - при первом открытии раздела (около секунды)."""
        if self.trained is not None:
            return True
        digits = self.digits_module()
        if digits is None:
            return False
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.show_status("Учим модель на рукописных цифрах…")
        QApplication.processEvents()
        try:
            self.trained = digits.train_digit_model()
        except Exception as err:  # чужой код логики: показываем любую ошибку, а не падаем
            logger.error("Не удалось обучить модель цифр: %s", err)
            self.answer_note.setText(f"Не удалось обучить модель: {err}")
            return False
        finally:
            QApplication.restoreOverrideCursor()
        self.model_info.setText(f"Нейросеть · точность на тесте {self.trained['accuracy']:.1%}")
        self.show_status("Модель для цифр готова")
        return True

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self.ensure_model)  # сначала показать раздел, потом учить

    def clear(self):
        self.canvas.clear()
        self.answer.setText("—")
        self.answer_note.setText("Нарисуйте цифру слева и отпустите кнопку мыши")
        self.bars.set_probabilities(None)
        self.grid.set_image(None)

    def show_prediction(self, image, true_digit=None):
        digits = self.digits_module()
        if digits is None or not self.ensure_model():
            return
        try:
            digit, probabilities = digits.predict_digit(self.trained["model"], image)
        except Exception as err:
            logger.error("Ошибка прогноза цифры: %s", err)
            self.answer_note.setText(f"Ошибка прогноза: {err}")
            return
        self.grid.set_image(image)
        self.bars.set_probabilities(probabilities)
        self.answer.setText(str(digit))
        note = f"Уверенность {probabilities[digit]:.0%}"
        if true_digit is not None:
            note += (f" · правильный ответ {true_digit} ✓" if digit == true_digit
                     else f" · правильный ответ {true_digit}, модель ошиблась")
        self.answer_note.setText(note)

    def recognize(self):
        digits = self.digits_module()
        if digits is None or not self.ensure_model():
            return
        size = self.canvas.drawing_size()
        if 0 < size < MIN_DRAWING:
            self.answer.setText("—")
            self.bars.set_probabilities(None)
            self.grid.set_image(None)
            self.answer_note.setText("Рисунок слишком маленький - нарисуйте цифру крупнее, почти на всю рамку")
            return
        try:
            image = digits.drawing_to_digit(self.canvas.ink())
        except ValueError as err:  # например, пустой холст
            self.answer_note.setText(str(err))
            return
        except Exception as err:
            logger.error("Ошибка drawing_to_digit: %s", err)
            self.answer_note.setText(f"Ошибка в drawing_to_digit: {err}")
            return
        if image is None or np.shape(image) != (8, 8):
            self.answer_note.setText(f"drawing_to_digit должна вернуть картинку 8×8, "
                                     f"а вернула {None if image is None else np.shape(image)}")
            return
        self.show_prediction(image)

    def show_sample(self):
        if not self.ensure_model():
            return
        if "test_images" in self.trained:
            images, labels = self.trained["test_images"], self.trained["test_labels"]
            note = ""
        else:  # train_digit_model не вернула тестовые картинки - берём весь набор
            from sklearn.datasets import load_digits
            data = load_digits()
            images, labels = data.images, data.target
            note = " (из всего набора: модель могла видеть её при обучении)"
        index = int(np.random.randint(len(images)))
        self.canvas.clear()
        self.show_prediction(images[index], int(labels[index]))
        self.answer_note.setText(self.answer_note.text() + note)

    def restyle(self):
        for widget in (self.canvas, self.grid, self.bars):
            widget.update()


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
                    item.setForeground(QColor(T["good_fg"]))
                self.table.setItem(row, col, item)
            # Для простого угадывания честно знаем только accuracy
            base_text = format_metric(baseline) if key == "accuracy" else "—"
            base_item = QTableWidgetItem(base_text)
            base_item.setTextAlignment(Qt.AlignCenter)
            base_item.setForeground(QColor(T["muted"]))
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
        self.verdict.setStyleSheet(f"background:{T['good_bg']}; color:{T['good_fg']}; border:1px solid {T['good_bd']}; "
                                   "border-radius:8px; padding:10px;")

        bars = [(name, e["metrics"].get("accuracy") or 0, T["accent"] if e is best_exp else T["other"])
                for name, e in zip(names, experiments, strict=True)]
        if baseline is not None:
            bars.append(("Угадывание", baseline, T["border"]))
        self.chart.set_bars(bars)


class HistoryTab(QWidget):
    COLUMNS = ("", "№", "Способ", "Дата", "Accuracy", "Recall", "Порог", "Итог", "Автор")
    AUTHOR = 8  # номер колонки «Автор» - её видит только администратор

    def __init__(self, show_status, on_refresh):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.show_status = show_status
        self.on_refresh = on_refresh  # функция главного окна: перечитать БД
        self.experiments = []
        self.owner_id = None  # None - администратор (можно всё), иначе id ученика

        title = QLabel("История и сравнение")
        title.setObjectName("title")
        refresh_btn = QPushButton("Обновить")
        refresh_btn.clicked.connect(self.on_refresh)
        self.export_btn = QPushButton("Выгрузить журнал (CSV)")
        self.export_btn.clicked.connect(self.export_csv)
        self.export_btn.hide()  # покажем только администратору
        top = QHBoxLayout()
        top.addWidget(title)
        top.addStretch()
        top.addWidget(self.export_btn)
        top.addWidget(refresh_btn)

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
        layout.addWidget(self.table, 1)
        layout.addWidget(self.action_bar)
        layout.addWidget(self.compare, 3)

    def set_access(self, owner_id):
        """owner_id=None - администратор: видит автора и может выгрузить журнал."""
        self.owner_id = owner_id
        is_admin = owner_id is None
        self.table.setColumnHidden(self.AUTHOR, not is_admin)
        self.export_btn.setVisible(is_admin)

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
                exp.get("username") or "—",  # у старых запусков автора нет
            ]
            self.table.setItem(row, 0, check)
            for col, text in enumerate(values, start=1):
                item = QTableWidgetItem(text)
                if col == 7:
                    item.setForeground(QColor(color))
                self.table.setItem(row, col, item)
        self.table.blockSignals(False)
        self.update_checked()
        self.close_compare()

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
            color = QColor(T["sel"]) if exp in chosen else QColor(0, 0, 0, 0)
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
        if not ask_yes_no(self, "Удалить запуски", f"Удалить {ids}? Это нельзя отменить."):
            return
        refused = []
        for exp in chosen:
            try:
                # ученик передаёт свой id: база удалит только его запуски и вернёт False для чужих
                if not delete_experiment(exp["id"], self.owner_id):
                    refused.append(f"#{exp['id']}")
            except psycopg2.Error as err:
                logger.error("Ошибка БД: %s", err)
                QMessageBox.critical(self, "Ошибка БД", str(err))
                break
        if refused:
            QMessageBox.warning(self, "Не удалено", f"Можно удалять только свои запуски: {', '.join(refused)}")
        self.show_status(f"Удалено: {ids}")
        self.on_refresh()

    def export_csv(self):
        """Журнал всех запусков в CSV: преподаватель открывает его в Excel и ставит оценки."""
        default = f"ml_studio_journal_{datetime.date.today()}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить журнал", default, "CSV (*.csv)")
        if not path:
            return
        columns = ["№", "Автор", "Способ", "Дата", "accuracy", "recall", "precision", "specificity", "Итог"]
        try:
            # utf-8-sig и «;» - чтобы русский Excel открыл файл сразу, без кракозябр
            with open(path, "w", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file, delimiter=";")
                writer.writerow(columns)
                for exp in self.experiments:
                    metrics = exp["metrics"]
                    date = exp["created_at"]
                    writer.writerow([
                        exp["id"], exp.get("username") or "—",
                        MODEL_TITLES.get(exp["model_name"], exp["model_name"]),
                        date.strftime("%d.%m.%Y %H:%M") if hasattr(date, "strftime") else date,
                        *(format_metric(metrics.get(k)) for k in ("accuracy", "recall", "precision", "specificity")),
                        compare_with_baseline(metrics)[0],
                    ])
        except OSError as err:
            QMessageBox.warning(self, "Не удалось сохранить", str(err))
            return
        self.show_status(f"Журнал сохранён: {path}")


# ===========================================================================
# Вход, первый запуск и управление пользователями
# ===========================================================================
ROLE_TITLES = {"admin": "администратор", "user": "ученик"}
WANTS_REGISTER = 2  # код, с которым окно входа закрывается по ссылке «Зарегистрироваться»
MAX_LOGIN_TRIES = 5  # столько неверных паролей подряд можно ввести...
LOCK_SECONDS = 30  # ...а потом вход закрывается на полминуты: перебор паролей становится долгим
login_lock = {"fails": 0, "until": 0.0}  # общий счётчик на весь запуск программы


def password_problem(password, role):
    """Что не так с паролем (текст) или None, если пароль подходит.
    Ученику хватает 4 символов, администратору нужен пароль посложнее."""
    if role == "admin":
        if len(password) < 8:
            return "Пароль администратора должен быть не короче 8 символов."
        if not any(ch.isdigit() for ch in password) or not any(ch.isalpha() for ch in password):
            return "Пароль администратора должен содержать и буквы, и цифры."
        return None
    if len(password) < 4:
        return "Пароль должен быть не короче 4 символов."
    return None


def apply_saved_theme():
    """Тема, выбранная в прошлый раз (QSettings помнит её между запусками)."""
    key = QSettings("MLStudio", "MLStudio").value("theme", DEFAULT_THEME)
    if key not in THEMES:
        key = DEFAULT_THEME
    set_theme(key)  # до создания виджетов: часть из них сразу берёт цвета из T
    QApplication.instance().setStyleSheet(make_style())
    return key


class AccountDialog(QDialog):
    """Окно «логин + пароль». submit(логин, пароль, роль) возвращает пользователя или текст ошибки."""

    def __init__(self, title, intro, button_text, submit, confirm=False, choose_role=False,
                 extra_text=None, ask_code=False, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(380)
        self.submit = submit
        self.confirm = confirm
        self.user = None  # сюда попадёт пользователь после успешного входа

        heading = QLabel(title)
        heading.setObjectName("title")
        self.login = QLineEdit()
        self.login.setPlaceholderText("Логин")
        self.password = QLineEdit()
        self.password.setPlaceholderText("Пароль")
        self.password.setEchoMode(QLineEdit.Password)  # точки вместо букв
        self.repeat = QLineEdit()
        self.repeat.setPlaceholderText("Повторите пароль")
        self.repeat.setEchoMode(QLineEdit.Password)
        self.repeat.setVisible(confirm)
        self.role = QComboBox()
        self.role.addItem("Ученик", "user")
        self.role.addItem("Администратор", "admin")
        self.role.setVisible(choose_role)
        self.code = QLineEdit()
        self.code.setPlaceholderText("Код кабинета (если дал преподаватель)")
        self.code.setVisible(ask_code)
        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.hide()
        button = QPushButton(button_text)
        button.setObjectName("primary")
        button.setDefault(True)  # Enter нажимает эту кнопку
        button.clicked.connect(self.try_submit)

        layout = QVBoxLayout(self)
        layout.addWidget(heading)
        if intro:
            text = QLabel(intro)
            text.setObjectName("hint")
            text.setWordWrap(True)
            layout.addWidget(text)
        for widget in (self.login, self.password, self.repeat, self.role, self.code, self.error, button):
            layout.addWidget(widget)
        if extra_text:  # ссылка под кнопкой, например «Нет аккаунта? Зарегистрироваться»
            extra = QPushButton(extra_text)
            extra.setObjectName("link")
            extra.clicked.connect(lambda: self.done(WANTS_REGISTER))
            layout.addWidget(extra)

    def show_error(self, text):
        self.error.setText(text)
        self.error.setStyleSheet(f"color:{T['bad_fg']}")
        self.error.show()

    def try_submit(self):
        login = self.login.text().strip()
        password = self.password.text()
        if not login or not password:
            self.show_error("Введите логин и пароль.")
            return
        if self.confirm and password != self.repeat.text():
            self.show_error("Пароли не совпадают.")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)  # хеш пароля считается ~полсекунды
        try:
            result = self.submit(login, password, self.role.currentData(), self.code.text())
        except psycopg2.Error as err:
            logger.error("Ошибка БД при входе: %s", err)
            self.show_error("Нет связи с базой данных. Проверьте, что PostgreSQL запущен.")
            return
        finally:
            QApplication.restoreOverrideCursor()
        if isinstance(result, str):  # строка - это текст ошибки
            self.show_error(result)
            return
        self.user = result
        self.accept()


def clean_code(text):
    """« k7f2q9 » -> «K7F2Q9»: пробелы и регистр не должны мешать ученику."""
    return text.strip().upper()


def try_login(login, password, _role, _code=""):
    wait = math.ceil(login_lock["until"] - time.monotonic())
    if wait > 0:
        return f"Слишком много неверных попыток. Подождите {wait} сек."
    user = get_user(login)
    # Одно сообщение и для «нет логина», и для «не тот пароль»: так не узнать, какие логины есть
    if user is None or not check_password(password, user["password_hash"]):
        login_lock["fails"] += 1
        logger.warning("Неудачная попытка входа под логином %s", login)  # пароль в журнал не пишем
        if login_lock["fails"] >= MAX_LOGIN_TRIES:
            login_lock["fails"] = 0
            login_lock["until"] = time.monotonic() + LOCK_SECONDS
            return f"Слишком много неверных попыток. Вход закрыт на {LOCK_SECONDS} сек."
        left = MAX_LOGIN_TRIES - login_lock["fails"]
        return f"Неверный логин или пароль. Осталось попыток: {left}."
    login_lock["fails"] = 0
    return user


def register(login, password, role, code=""):
    """Создаёт пользователя (пароль хранится только как хеш) и возвращает его.
    Если указан код кабинета - сразу добавляет в этот кабинет."""
    problem = password_problem(password, role)
    if problem:
        return problem
    cabinet = None
    code = clean_code(code)
    if code:
        # Код проверяем ДО создания аккаунта, чтобы из-за опечатки не остался лишний пользователь
        cabinet = get_cabinet_by_code(code)
        if cabinet is None:
            return "Кабинета с таким кодом нет. Проверьте код у преподавателя."
    try:
        user_id = create_user(login, hash_password(password), role)
    except psycopg2.IntegrityError:
        return "Такой логин уже есть."
    user = get_user(login)
    if cabinet is not None:
        join_cabinet(user_id, cabinet["id"])
        user["cabinet_id"] = cabinet["id"]
        user["cabinet_name"] = cabinet["name"]
    return user


def login_flow():
    """Первый запуск - создать администратора, иначе - вход. Возвращает пользователя или None."""
    apply_saved_theme()
    try:
        create_tables()  # на новом компьютере таблиц ещё нет; IF NOT EXISTS ничего не ломает
        first_run = not has_users()
    except psycopg2.Error as err:
        QMessageBox.critical(None, "Нет связи с базой",
                             f"Не удалось подключиться к PostgreSQL.\nПроверьте DB_PARAMS в config.py.\n\n{err}")
        return None
    if first_run:
        dialog = AccountDialog(
            "Первый запуск",
            "Пользователей ещё нет. Создайте администратора: он управляет учениками "
            "и решает, кому можно выполнять код. Пароль - от 8 символов, буквы и цифры.",
            "Создать администратора",
            submit=lambda login, password, _role, _code: register(login, password, "admin"),
            confirm=True)
        return dialog.user if dialog.exec_() == QDialog.Accepted else None

    while True:  # вход; из него можно уйти в регистрацию и вернуться обратно
        dialog = AccountDialog("Вход в ML Studio", "", "Войти", submit=try_login,
                               extra_text="Нет аккаунта? Зарегистрироваться")
        code = dialog.exec_()
        if code == QDialog.Accepted:
            return dialog.user
        if code != WANTS_REGISTER:
            return None  # окно закрыли крестиком
        # Сам себе человек создаёт только ученика: права администратора выдаёт администратор
        signup = AccountDialog(
            "Регистрация",
            "Новый аккаунт создаётся с ролью «ученик». Если преподаватель дал код кабинета, "
            "введите его - тогда он увидит ваши запуски.",
            "Зарегистрироваться",
            submit=lambda login, password, _role, code: register(login, password, "user", code),
            confirm=True, ask_code=True)
        if signup.exec_() == QDialog.Accepted:
            return signup.user  # после регистрации сразу входим
        # отменили регистрацию - снова показываем окно входа


class UsersBox(QGroupBox):
    """Только для администратора: ученики, их пароли и разрешение выполнять код."""

    def __init__(self, me, show_status):
        super().__init__("Ученики моих кабинетов")
        self.me = me
        self.show_status = show_status
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Логин", "Роль", "Кабинет", "Код разрешён"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumHeight(160)
        self.users = []

        add_btn = QPushButton("Добавить")
        add_btn.clicked.connect(self.add_user)
        self.code_btn = QPushButton("Разрешить / запретить код")
        self.code_btn.clicked.connect(self.toggle_code)
        self.password_btn = QPushButton("Сбросить пароль")
        self.password_btn.clicked.connect(self.reset_password)
        self.delete_btn = QPushButton("Удалить")
        self.delete_btn.setObjectName("danger")
        self.delete_btn.clicked.connect(self.delete_user)
        # Кнопки работают, когда в database/db.py есть нужная функция
        for button, name in ((self.code_btn, "set_can_run_code"), (self.password_btn, "set_password"),
                             (self.delete_btn, "delete_user")):
            if not hasattr(db_module, name):
                button.setEnabled(False)
                button.setToolTip(f"Нужна функция {name} в database/db.py")
        buttons = QHBoxLayout()
        for button in (add_btn, self.code_btn, self.password_btn, self.delete_btn):
            buttons.addWidget(button)

        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        self.refresh()

    def refresh(self):
        if not hasattr(db_module, "list_users"):
            self.table.setRowCount(0)
            self.table.setToolTip("Список появится, когда в database/db.py будет функция list_users")
            return
        try:
            self.users = db_module.list_users(self.me["id"])  # ученики моих кабинетов
        except psycopg2.Error as err:
            logger.error("Ошибка БД: %s", err)
            return
        self.table.setRowCount(len(self.users))
        for row, user in enumerate(self.users):
            values = (user["username"], ROLE_TITLES.get(user["role"], user["role"]),
                      user.get("cabinet") or "—",
                      "да" if user["can_run_code"] or user["role"] == "admin" else "нет")
            for col, text in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(text))

    def selected(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self.users):
            QMessageBox.information(self, "Пользователи", "Сначала выберите пользователя в таблице.")
            return None
        return self.users[row]

    def add_user(self):
        dialog = AccountDialog("Новый пользователь", "", "Создать", submit=register,
                               confirm=True, choose_role=True, parent=self)
        if dialog.exec_() == QDialog.Accepted:
            self.show_status(f"Создан пользователь {dialog.user['username']}")
            self.refresh()

    def toggle_code(self):
        user = self.selected()
        if user is None:
            return
        if user["role"] == "admin":
            QMessageBox.information(self, "Пользователи", "Администратору код разрешён всегда.")
            return
        allowed = not user["can_run_code"]
        try:
            db_module.set_can_run_code(user["id"], allowed)
        except psycopg2.Error as err:
            QMessageBox.critical(self, "Ошибка БД", str(err))
            return
        self.show_status(f"{user['username']}: код {'разрешён' if allowed else 'запрещён'}")
        self.refresh()

    def reset_password(self):
        user = self.selected()
        if user is None:
            return
        password, ok = QInputDialog.getText(self, "Сбросить пароль", f"Новый пароль для {user['username']}:",
                                            QLineEdit.Password)
        if not ok or not password:
            return
        problem = password_problem(password, user["role"])
        if problem:
            QMessageBox.warning(self, "Пароль", problem)
            return
        try:
            db_module.set_password(user["id"], hash_password(password))
        except psycopg2.Error as err:
            QMessageBox.critical(self, "Ошибка БД", str(err))
            return
        self.show_status(f"Пароль для {user['username']} изменён")

    def delete_user(self):
        user = self.selected()
        if user is None:
            return
        if user["id"] == self.me["id"]:
            QMessageBox.information(self, "Пользователи", "Нельзя удалить самого себя.")
            return
        if not ask_yes_no(self, "Удалить пользователя",
                          f"Удалить {user['username']}? Его запуски останутся, но без автора."):
            return
        try:
            db_module.delete_user(user["id"])
        except psycopg2.Error as err:
            QMessageBox.critical(self, "Ошибка БД", str(err))
            return
        self.show_status(f"Пользователь {user['username']} удалён")
        self.refresh()


class ChangePasswordDialog(QDialog):
    """Сменить свой пароль: старый (чтобы чужой за вашим компьютером не сменил), новый и повтор."""

    def __init__(self, user, parent=None):
        super().__init__(parent)
        self.user = user
        self.setWindowTitle("Сменить пароль")
        self.setMinimumWidth(380)
        heading = QLabel("Сменить пароль")
        heading.setObjectName("title")
        self.old = QLineEdit()
        self.old.setPlaceholderText("Текущий пароль")
        self.new = QLineEdit()
        self.new.setPlaceholderText("Новый пароль")
        self.repeat = QLineEdit()
        self.repeat.setPlaceholderText("Повторите новый пароль")
        for field in (self.old, self.new, self.repeat):
            field.setEchoMode(QLineEdit.Password)
        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.hide()
        button = QPushButton("Сохранить")
        button.setObjectName("primary")
        button.setDefault(True)
        button.clicked.connect(self.save)
        layout = QVBoxLayout(self)
        for widget in (heading, self.old, self.new, self.repeat, self.error, button):
            layout.addWidget(widget)

    def show_error(self, text):
        self.error.setText(text)
        self.error.setStyleSheet(f"color:{T['bad_fg']}")
        self.error.show()

    def save(self):
        new = self.new.text()
        if new != self.repeat.text():
            self.show_error("Новые пароли не совпадают.")
            return
        problem = password_problem(new, self.user["role"])
        if problem:
            self.show_error(problem)
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)  # два хеша - около секунды
        try:
            fresh = get_user(self.user["username"])  # хеш берём из базы, а не из памяти
            if fresh is None or not check_password(self.old.text(), fresh["password_hash"]):
                self.show_error("Текущий пароль введён неверно.")
                return
            db_module.set_password(self.user["id"], hash_password(new))
        except psycopg2.Error as err:
            logger.error("Ошибка БД при смене пароля: %s", err)
            self.show_error("Нет связи с базой данных.")
            return
        finally:
            QApplication.restoreOverrideCursor()
        logger.info("Пользователь %s сменил пароль", self.user["username"])
        self.accept()


class CabinetsBox(QGroupBox):
    """Только для администратора: свои кабинеты (группы учеников) и коды для вступления."""

    def __init__(self, me, show_status, on_change):
        super().__init__("Мои кабинеты")
        self.me = me
        self.show_status = show_status
        self.on_change = on_change  # после создания кабинета обновим историю
        self.created = []  # кабинеты этого сеанса - если в db.py ещё нет list_cabinets

        self.name = QLineEdit()
        self.name.setPlaceholderText("Название, например ИС-21")
        create_btn = QPushButton("Создать кабинет")
        create_btn.setObjectName("primary")
        create_btn.clicked.connect(self.create)
        top = QHBoxLayout()
        top.addWidget(self.name, 1)
        top.addWidget(create_btn)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Кабинет", "Код", "Учеников"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumHeight(120)
        copy_btn = QPushButton("Скопировать код")
        copy_btn.clicked.connect(self.copy_code)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.table)
        layout.addWidget(copy_btn, 0, Qt.AlignLeft)
        self.refresh()

    def load(self):
        """Кабинеты из базы, а пока нет list_cabinets - созданные в этом сеансе."""
        if hasattr(db_module, "list_cabinets"):
            try:
                return db_module.list_cabinets(self.me["id"])
            except psycopg2.Error as err:
                logger.error("Ошибка БД: %s", err)
        return self.created

    def refresh(self):
        self.cabinets = self.load()
        self.table.setRowCount(len(self.cabinets))
        for row, cabinet in enumerate(self.cabinets):
            members = cabinet.get("members")
            values = (cabinet["name"], cabinet["join_code"], "—" if members is None else str(members))
            for col, text in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(text))

    def create(self):
        name = self.name.text().strip()
        if not name:
            QMessageBox.information(self, "Кабинет", "Введите название кабинета.")
            return
        # Код случайный; если вдруг совпал с существующим (UNIQUE), пробуем другой
        for _attempt in range(5):
            code = make_join_code()
            try:
                cabinet_id = create_cabinet(name, self.me["id"], code)
                break
            except psycopg2.IntegrityError:
                continue
            except psycopg2.Error as err:
                QMessageBox.critical(self, "Ошибка БД", str(err))
                return
        else:
            QMessageBox.critical(self, "Кабинет", "Не удалось придумать свободный код. Попробуйте ещё раз.")
            return
        self.created.append({"id": cabinet_id, "name": name, "join_code": code, "members": None})
        self.name.clear()
        self.refresh()
        self.on_change()
        self.show_status(f"Кабинет «{name}» создан, код {code}")
        QMessageBox.information(
            self, "Кабинет создан",
            f"Кабинет «{name}» создан.\n\nКод для учеников: {code}\n\n"
            "Ученик вводит его при регистрации или в «Настройках».")

    def copy_code(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self.cabinets):
            QMessageBox.information(self, "Кабинет", "Сначала выберите кабинет в таблице.")
            return
        code = self.cabinets[row]["join_code"]
        QApplication.clipboard().setText(code)
        self.show_status(f"Код {code} скопирован")


class JoinCabinetBox(QGroupBox):
    """Для ученика: вступить в кабинет преподавателя по коду."""

    def __init__(self, me, show_status):
        super().__init__("Кабинет")
        self.me = me
        self.show_status = show_status
        self.state = QLabel()
        self.state.setWordWrap(True)
        self.code = QLineEdit()
        self.code.setPlaceholderText("Код от преподавателя, например K7F2Q9")
        join_btn = QPushButton("Вступить")
        join_btn.setObjectName("primary")
        join_btn.clicked.connect(self.join)
        self.code.returnPressed.connect(self.join)
        row = QHBoxLayout()
        row.addWidget(self.code, 1)
        row.addWidget(join_btn)
        layout = QVBoxLayout(self)
        layout.addWidget(self.state)
        layout.addLayout(row)
        self.show_state()

    def show_state(self):
        if self.me.get("cabinet_name"):
            self.state.setText(f"Вы в кабинете «{self.me['cabinet_name']}». "
                               "Преподаватель видит ваши запуски.")
        elif self.me.get("cabinet_id"):
            self.state.setText("Вы состоите в кабинете. Преподаватель видит ваши запуски.")
        else:
            self.state.setText("Вы пока не в кабинете. Введите код, который дал преподаватель.")

    def join(self):
        code = clean_code(self.code.text())
        if not code:
            return
        try:
            cabinet = get_cabinet_by_code(code)
            if cabinet is None:
                QMessageBox.warning(self, "Кабинет", "Кабинета с таким кодом нет. Проверьте код.")
                return
            join_cabinet(self.me["id"], cabinet["id"])
        except psycopg2.Error as err:
            QMessageBox.critical(self, "Ошибка БД", str(err))
            return
        self.me["cabinet_id"] = cabinet["id"]
        self.me["cabinet_name"] = cabinet["name"]
        self.code.clear()
        self.show_state()
        self.show_status(f"Вы вступили в кабинет «{cabinet['name']}»")


# ===========================================================================
# Раздел «Настройки» (вместо «Личного кабинета»: входа по паролю у нас нет)
# ===========================================================================
def theme_icon(theme):
    """Картинка для списка тем: два квадратика - цвет фона и главный цвет."""
    pixmap = QPixmap(44, 20)
    pixmap.fill(Qt.transparent)  # прозрачный холст, иначе углы будут чёрными
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QColor(theme["border"]))
    painter.setBrush(QColor(theme["bg"]))
    painter.drawRoundedRect(1, 1, 18, 18, 4, 4)
    painter.setBrush(QColor(theme["accent"]))
    painter.drawRoundedRect(24, 1, 18, 18, 4, 4)
    painter.end()  # закончить рисование до того, как картинку начнут использовать
    return QIcon(pixmap)


class SettingsTab(QWidget):
    def __init__(self, on_threshold, on_auto, on_scale, on_theme, theme_key, user, show_status,
                 on_cabinets=lambda: None):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)

        title = QLabel("Настройки")
        title.setObjectName("title")

        # Оформление: список тем, у каждой - два квадратика с цветами и название
        look = QGroupBox("Оформление")
        look_box = QVBoxLayout(look)
        self.theme_box = QComboBox()
        self.theme_box.setIconSize(QSize(44, 20))
        for key, theme in THEMES.items():
            self.theme_box.addItem(theme_icon(theme), theme["name"], key)
            # Подсказка при наведении - что это за стиль
            self.theme_box.setItemData(self.theme_box.count() - 1, theme["about"], Qt.ToolTipRole)
        self.theme_box.setCurrentIndex(self.theme_box.findData(theme_key))
        self.theme_about = QLabel(THEMES[theme_key]["about"])
        self.theme_about.setObjectName("hint")
        self.theme_box.currentIndexChanged.connect(
            lambda index: self.pick_theme(self.theme_box.itemData(index), on_theme))
        look_box.addWidget(QLabel("Тема"))
        look_box.addWidget(self.theme_box)
        look_box.addWidget(self.theme_about)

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

        account = QGroupBox("Вы вошли как")
        account_box = QVBoxLayout(account)
        account_row = QHBoxLayout()
        account_row.addWidget(QLabel(f"{user['username']} · {ROLE_TITLES[user['role']]}"), 1)
        password_btn = QPushButton("Сменить пароль")
        password_btn.clicked.connect(lambda: self.change_password(user, show_status))
        if not hasattr(db_module, "set_password"):
            password_btn.setEnabled(False)
            password_btn.setToolTip("Нужна функция set_password в database/db.py")
        account_row.addWidget(password_btn)
        account_box.addLayout(account_row)
        self.users = UsersBox(user, show_status) if user["role"] == "admin" else None
        if user["role"] == "admin":
            self.cabinets = CabinetsBox(user, show_status, on_cabinets)
        else:
            self.cabinets = JoinCabinetBox(user, show_status)

        column = QVBoxLayout()
        column.addWidget(title)
        column.addWidget(look)
        column.addWidget(defaults)
        column.addWidget(links)
        column.addWidget(account)
        column.addWidget(self.cabinets)
        if self.users is not None:
            column.addWidget(self.users)
        column.addStretch()

        # У администратора блоков много - даём «Настройкам» прокрутку
        inner = QWidget()
        inner.setObjectName("page")
        inner.setAttribute(Qt.WA_StyledBackground, True)
        inner_layout = QHBoxLayout(inner)
        inner_layout.setContentsMargins(0, 0, 8, 0)
        inner_layout.addLayout(column, 1)
        inner_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(inner)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)

    def change_password(self, user, show_status):
        if ChangePasswordDialog(user, self).exec_() == QDialog.Accepted:
            show_status("Пароль изменён")

    def pick_theme(self, key, on_theme):
        self.theme_about.setText(THEMES[key]["about"])
        on_theme(key)

    def set_db_status(self, connected):
        if connected:
            self.db_label.setText("● PostgreSQL: подключено")
            self.db_label.setStyleSheet(f"color:{T['good_fg']}")
        else:
            self.db_label.setText("● PostgreSQL: нет связи. Проверьте DB_PARAMS в config.py.")
            self.db_label.setStyleSheet(f"color:{T['bad_fg']}")

    def set_ai_status(self, asked):
        if AI_KEY:
            self.ai_label.setText(f"● ИИ: ключ указан · осталось вопросов: {AI_DAILY_LIMIT - asked} "
                                  f"из {AI_DAILY_LIMIT}")
            self.ai_label.setStyleSheet(f"color:{T['good_fg']}")
        else:
            self.ai_label.setText("● ИИ: ключ не указан. Добавьте AI_KEY в config.py.")
            self.ai_label.setStyleSheet(f"color:{T['warn_fg']}")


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
        self.nav.currentTextChanged.connect(self.show_article)
        self.nav.setCurrentRow(0)

        layout = QHBoxLayout(self)
        layout.addWidget(self.nav)
        layout.addWidget(self.browser, 1)

    def show_article(self, title=None):
        """Показывает статью с цветами текущей темы (вызывается и после смены темы)."""
        title = title or self.nav.currentItem().text()
        self.browser.setHtml(themed(DOCS[title]))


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
        self.chat.append(f"<p style='color:{T["warn_fg"]}'>{text}</p>")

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
        self.add_message("Вы", text, T["accent_text"])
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
        self.add_message("ИИ", text, T["good_fg"])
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
    def __init__(self, user):
        super().__init__()
        self.user = user  # словарь из get_user: id, username, role, can_run_code
        self.is_admin = user["role"] == "admin"
        self.logged_out = False  # main.py смотрит сюда: закрыли окно или вышли из аккаунта
        self.setWindowTitle("ML Studio")
        self.resize(1280, 860)
        status = self.statusBar().showMessage  # передаём вкладкам функцию, а не вызываем её

        # QSettings хранит выбор между запусками (в Windows - в реестре, пароль туда не попадает)
        self.prefs = QSettings("MLStudio", "MLStudio")
        theme_key = apply_saved_theme()

        # ----- разделы -----
        self.nocode = NoCodeTab(status, on_saved=self.refresh_experiments, on_show_code=self.show_code)
        self.code = CodeTab(status)
        self.ready = ReadyModelsTab(status, get_last_trained=self.last_trained)
        self.train_tab = TrainTab(self.nocode, self.code, self.ready)
        self.history = HistoryTab(status, on_refresh=self.refresh_experiments)
        # Права по роли: ученик сохраняет запуски на себя, видит и удаляет только свои
        self.nocode.user_id = user["id"]
        self.history.set_access(None if self.is_admin else user["id"])
        self.code.set_can_run(self.is_admin or bool(user["can_run_code"]))
        self.data = DataTab(on_open=self.nocode.open_file,
                            on_example=self.nocode.load_example,
                            on_go_train=lambda: self.open_page(1))
        self.nocode.on_data_changed = self.data.show_data  # загрузили таблицу - «Данные» обновятся
        self.docs = DocsTab()
        self.draw = DrawTab(status)
        self.settings = SettingsTab(on_threshold=self.nocode.set_default_threshold,
                                    on_auto=self.nocode.set_default_auto,
                                    on_scale=self.nocode.set_default_scale,
                                    on_theme=self.apply_theme, theme_key=theme_key,
                                    user=user, show_status=status,
                                    on_cabinets=lambda: self.refresh_experiments())

        # QStackedWidget показывает один раздел, меню слева переключает их
        self.pages = QStackedWidget()
        for page in (self.data, self.train_tab, self.draw, self.history, self.docs, self.settings):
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
        self.nav_titles = ["Данные", "Обучение", "Рисование", "История и сравнение", "Документация",
                           "Настройки"]
        self.settings_index = self.nav_titles.index("Настройки")
        for i, title in enumerate(self.nav_titles):
            if i == self.settings_index:
                menu.addStretch()  # «Настройки» прижаты к низу, как в дизайне
            btn = QPushButton(title)
            btn.setObjectName("navbtn")
            btn.setCheckable(True)
            self.nav.addButton(btn, i)
            menu.addWidget(btn)
        who = QLabel(f"{user['username']} · {ROLE_TITLES[user['role']]}")
        who.setObjectName("user")
        menu.addWidget(who)
        logout_btn = QPushButton("Выйти из аккаунта")
        logout_btn.setObjectName("link")
        logout_btn.clicked.connect(self.logout)
        menu.addWidget(logout_btn)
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

    def apply_theme(self, key):
        """Меняет тему на лету и запоминает выбор до следующего запуска."""
        set_theme(key)
        QApplication.instance().setStyleSheet(make_style())  # пересобираем стиль всего окна
        self.prefs.setValue("theme", key)
        self.docs.show_article()           # статьи с цветами новой темы
        self.nocode.restyle()              # результат обучения - тоже
        self.draw.restyle()                # холст и полоски вероятностей
        self.refresh_experiments()         # история перекрасит «лучше / хуже угадывания»
        self.ai_button.update()            # нарисованные виджеты перерисуются
        self.statusBar().showMessage(f"Тема: {T['name']}")

    def open_page(self, index):
        self.nav.button(index).setChecked(True)
        self.pages.setCurrentIndex(index)
        if index == self.settings_index:  # в «Настройках» показываем свежий счётчик вопросов ИИ
            self.settings.set_ai_status(self.ai_panel.asked)

    def show_code(self, code):
        self.code.set_code(code)
        self.open_page(1)
        self.train_tab.open_mode(1)

    def logout(self):
        """Закрывает окно; main.py увидит logged_out и снова покажет окно входа."""
        logger.info("Пользователь %s вышел из аккаунта", self.user["username"])
        self.logged_out = True
        self.close()

    def refresh_experiments(self):
        """Перечитывает запуски из БД и обновляет «Историю» и «Настройки»."""
        try:
            # администратор видит запуски учеников своих кабинетов и свои, ученик - только свои
            if self.is_admin:
                experiments = load_experiments(admin_id=self.user["id"])
            else:
                experiments = load_experiments(self.user["id"])
        except psycopg2.Error:
            self.db_label.setText("● PostgreSQL: нет связи")
            self.db_label.setStyleSheet(f"color:{T['bad_fg']}; padding-right:8px")
            self.settings.set_db_status(connected=False)
            return
        self.db_label.setText("● PostgreSQL")
        self.db_label.setStyleSheet(f"color:{T['good_fg']}; padding-right:8px")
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