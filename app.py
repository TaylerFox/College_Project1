"""
ML Studio: интерфейс проекта на PyQt5.

Две вкладки:
  1. «Без кода»  - всё делается кнопками, результат объясняется словами.
  2. «С кодом»   - редактор Python, кнопка «Выполнить» и консоль для программистов.

Файл кладётся в ту же папку, что core.py, db.py и config.py.
Запуск: python app.py
"""

import contextlib
import io
import sys
import traceback
import types

import joblib
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFont, QKeySequence, QPainter
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QShortcut,
    QSlider,
    QTabWidget,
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

# Наши собственные функции из core.py и db.py
from core import check_data, grid_search, load_data, split_data, threshold_report
from db import save_experiment

TITANIC_URL = (
    "https://raw.githubusercontent.com/pandas-dev/pandas/main/doc/data/titanic.csv"
)

# Список моделей для вкладки «Без кода».
# Каждая строка: (заголовок, подпись, имя для БД, как создать модель, сетка для GridSearchCV).
# Ключи сетки начинаются с имени шага пайплайна: make_pipeline называет шаг
# по имени класса маленькими буквами, например "logisticregression".
# lambda нужна, чтобы при каждом обучении создавать НОВУЮ модель, а не переиспользовать старую.
MODELS = [
    (
        "Простой",
        "логистическая регрессия",
        "logreg",
        lambda: LogisticRegression(),
        {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10, 100]},
    ),
    (
        "По соседям",
        "KNN",
        "knn",
        lambda: KNeighborsClassifier(),
        {"kneighborsclassifier__n_neighbors": [3, 5, 7, 9]},
    ),
    (
        "Дерево решений",
        "вопросы «да / нет»",
        "tree",
        lambda: DecisionTreeClassifier(random_state=4),
        {"decisiontreeclassifier__max_depth": [2, 3, 5, None]},
    ),
    (
        "Случайный лес",
        "много деревьев",
        "forest",
        lambda: RandomForestClassifier(random_state=4),
        {"randomforestclassifier__n_estimators": [50, 100]},
    ),
]

# Готовый пример для вкладки «С кодом»
CODE_TEMPLATE = """from core import load_data, split_data, grid_search, threshold_report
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
"""

# Стили, как CSS. objectName (#имя) позволяет красить отдельные виджеты.
STYLE = """
QWidget { color: #E6EAF0; font-family: "Segoe UI"; font-size: 10pt; }
QMainWindow, QWidget#page { background: #11161D; }
QTabWidget::pane { border: 0; }
QTabBar::tab { background: #0B0F14; color: #9AA5B4; padding: 10px 18px; border: 0; }
QTabBar::tab:selected { color: #FFFFFF; border-bottom: 2px solid #F97316; }
QGroupBox, QFrame#card { background: #161C25; border: 1px solid #232B36; border-radius: 10px; }
QGroupBox { margin-top: 14px; padding: 18px 12px 12px 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; color: #F97316; }
QLabel { background: transparent; }
QLabel#hint, QLabel#small { color: #9AA5B4; font-size: 9pt; }
QLabel#headline { font-size: 18pt; font-weight: 700; }
QLabel#stat { background: #0B0F14; border: 1px solid #232B36; border-radius: 8px; padding: 10px; font-size: 12pt; }
QPushButton { background: #232B36; border: 1px solid #364152; border-radius: 6px; padding: 8px 12px; }
QPushButton:hover { border-color: #F97316; }
QPushButton:disabled { color: #5B6472; }
QPushButton:checked { background: #2A1A0E; border: 2px solid #F97316; }
QPushButton#primary { background: #F97316; color: #1A0E04; font-weight: 700; border: 0; padding: 12px; }
QComboBox, QPlainTextEdit, QListWidget { background: #0B0F14; border: 1px solid #364152; border-radius: 6px; padding: 6px; }
QPlainTextEdit, QListWidget { font-family: Consolas, monospace; }
"""


class DotsWidget(QWidget):
    """Рисует квадратики: зелёный - модель угадала, оранжевый - ошиблась."""

    SIZE = 18  # сторона квадратика в пикселях
    GAP = 4  # расстояние между квадратиками

    def __init__(self):
        super().__init__()
        self.colors = []

    def set_dots(self, correct, wrong):
        self.colors = [QColor("#4ADE80")] * correct + [QColor("#C2410C")] * wrong
        # Считаем, сколько строк квадратиков поместится, чтобы виджет был нужной высоты
        step = self.SIZE + self.GAP
        per_row = max(1, self.width() // step)
        rows = (len(self.colors) + per_row - 1) // per_row
        self.setMinimumHeight(rows * step)
        self.update()  # просим Qt перерисовать виджет, он вызовет paintEvent

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(Qt.NoPen)  # без обводки
        step = self.SIZE + self.GAP
        per_row = max(1, self.width() // step)
        for i, color in enumerate(self.colors):
            row, col = divmod(i, per_row)  # номер строки и столбца для i-го квадратика
            painter.setBrush(color)
            painter.drawRoundedRect(col * step, row * step, self.SIZE, self.SIZE, 4, 4)


class NoCodeTab(QWidget):
    """Вкладка «Без кода»: загрузка таблицы, выбор модели кнопками, понятный результат."""

    def __init__(self, show_status):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(
            Qt.WA_StyledBackground, True
        )  # без этого фон из STYLE не рисуется
        self.show_status = show_status  # функция строки статуса главного окна

        self.df = None  # загруженная таблица (только числовые столбцы)
        self.last_model = None  # последняя обученная модель
        self.last_metrics = None  # её метрики для БД
        self.last_name = None  # её имя для БД

        layout = QHBoxLayout(self)
        layout.addLayout(self.build_left(), 2)  # 2 и 3 - доли ширины
        layout.addWidget(self.build_right(), 3)

    # ---------- левая колонка: три шага и кнопка «Обучить» ----------
    def build_left(self):
        column = QVBoxLayout()

        # Шаг 1: файл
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

        # Шаг 2: что угадываем
        step2 = QGroupBox("2. Что угадываем?")
        box2 = QVBoxLayout(step2)
        self.target_box = QComboBox()
        box2.addWidget(self.target_box)

        # Шаг 3: модель и настройки
        step3 = QGroupBox("3. Выберите способ")
        box3 = QVBoxLayout(step3)
        grid = QGridLayout()
        self.model_group = QButtonGroup(
            self
        )  # группа: выбрать можно только одну кнопку
        for i, (title, subtitle, *_rest) in enumerate(MODELS):
            btn = QPushButton(f"{title}\n{subtitle}")
            btn.setCheckable(True)  # кнопка остаётся нажатой
            btn.setMinimumHeight(52)
            self.model_group.addButton(btn, i)  # i - номер модели в списке MODELS
            grid.addWidget(btn, i // 2, i % 2)  # сетка 2×2
        self.model_group.button(0).setChecked(True)
        box3.addLayout(grid)

        self.auto_check = QCheckBox("Подобрать настройки автоматически")
        self.auto_check.setChecked(True)
        self.scale_check = QCheckBox("Привести числа к одному масштабу")
        self.scale_check.setChecked(True)
        box3.addWidget(self.auto_check)
        box3.addWidget(self.scale_check)

        # QSlider умеет только целые числа, поэтому шкала 0-100, а порог = значение / 100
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
        column.addStretch()  # прижимает всё вверх
        return column

    # ---------- правая колонка: результат ----------
    def build_right(self):
        card = QFrame()
        card.setObjectName("card")
        box = QVBoxLayout(card)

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
        self.save_btn = QPushButton("Сохранить результат в БД")
        self.save_btn.clicked.connect(self.save_to_db)
        self.export_btn = QPushButton("Скачать модель (.joblib)")
        self.export_btn.clicked.connect(self.export_model)
        self.save_btn.setEnabled(False)  # пока нет модели, кнопки выключены
        self.export_btn.setEnabled(False)
        actions.addWidget(self.save_btn)
        actions.addWidget(self.export_btn)

        self.metrics_label = QLabel("")
        self.metrics_label.setObjectName("small")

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

    # ---------- загрузка данных ----------
    def open_file(self):
        # getOpenFileName возвращает пару (путь, фильтр); фильтр нам не нужен
        path, _ = QFileDialog.getOpenFileName(self, "Выберите CSV", "", "CSV (*.csv)")
        if path:  # если пользователь нажал «Отмена», path будет пустой строкой
            self.load_table(path, path.split("/")[-1])

    def load_table(self, path, name):
        try:
            df = load_data(path)
        except Exception as err:  # например, нет интернета или файл битый
            QMessageBox.warning(self, "Не удалось загрузить", str(err))
            return
        if df is None:  # load_data из core.py возвращает None, если файл не найден
            QMessageBox.warning(self, "Не удалось загрузить", "Файл не найден.")
            return

        numeric = df.select_dtypes(include="number")  # модели понимают только числа
        # Столбец, где все значения разные (например, PassengerId), - это номер строки,
        # а не признак. Он только мешает модели, поэтому убираем такие столбцы.
        id_columns = [
            col for col in numeric.columns if numeric[col].nunique() == len(numeric)
        ]
        numeric = numeric.drop(columns=id_columns)
        if numeric.shape[1] < 2:
            QMessageBox.warning(
                self, "Мало данных", "Нужно хотя бы два числовых столбца."
            )
            return

        self.df = numeric
        self.file_label.setText(
            f"{name} · {len(numeric)} строк · {numeric.shape[1]} числовых столбцов"
        )
        self.target_box.clear()
        self.target_box.addItems(list(numeric.columns))
        if "Survived" in numeric.columns:
            self.target_box.setCurrentText("Survived")
        else:
            self.target_box.setCurrentIndex(numeric.shape[1] - 1)  # последний столбец

        # check_data из core.py возвращает список предупреждений о данных
        warnings = check_data(numeric, self.target_box.currentText())
        if warnings:
            self.show_status("Предупреждения: " + "; ".join(warnings))
        else:
            self.show_status(f"Загружено: {name}")

    # ---------- обучение ----------
    def train(self):
        if self.df is None:
            QMessageBox.information(
                self, "Нет данных", "Сначала загрузите таблицу (шаг 1)."
            )
            return

        target = self.target_box.currentText()
        title, _subtitle, name, make_model, param_grid = MODELS[
            self.model_group.checkedId()
        ]
        threshold = self.slider.value() / 100

        try:
            x_train, x_test, y_train, y_test = split_data(self.df, target)

            if self.scale_check.isChecked():
                pipe = make_pipeline(StandardScaler(), make_model())
            else:
                pipe = make_pipeline(make_model())

            if self.auto_check.isChecked():
                result = grid_search(pipe, x_train, y_train, param_grid)
                model = result["grid"].best_estimator_
            else:
                model = pipe.fit(x_train, y_train)

            y_prob = model.predict_proba(x_test)
            report = threshold_report(y_test, y_prob, threshold)

            dummy = DummyClassifier(strategy="most_frequent")
            dummy.fit(x_train, y_train)
            baseline = dummy.score(x_test, y_test)
        except Exception as err:
            # Любая ошибка (неподходящий столбец, опечатка в core.py…) показывается окном,
            # а приложение не закрывается
            QMessageBox.critical(
                self, "Ошибка обучения", f"{type(err).__name__}: {err}"
            )
            return

        self.last_model = model
        self.last_name = name
        self.last_metrics = {k: float(v) for k, v in report.items() if k != "matrix"}
        self.show_result(report, baseline)
        self.show_status(f"Обучено: {title}")

    def show_result(self, report, baseline):
        (tn, fp), (fn, tp) = report["matrix"]
        correct = int(tn + tp)
        total = int(tn + fp + fn + tp)

        self.headline.setText(f"Модель угадала {correct} из {total} примеров")
        self.dots.set_dots(correct, total - correct)
        # QLabel понимает простой HTML, поэтому квадратики в подписи можно покрасить
        self.legend.setText(
            f'<span style="color:#4ADE80">■</span> угадала ({correct}) &nbsp;&nbsp; '
            f'<span style="color:#C2410C">■</span> ошиблась ({total - correct})'
        )
        self.found_label.setText(f"Нашла класс 1:\n{int(tp)} из {int(tp + fn)}")
        self.recognized_label.setText(f"Узнала класс 0:\n{int(tn)} из {int(tn + fp)}")

        accuracy = report["accuracy"]
        if accuracy <= baseline:
            self.verdict.setText(
                f"Это не лучше простого угадывания (baseline {baseline:.3f}). "
                "Попробуйте другой способ или поменяйте уверенность."
            )
            self.verdict.setStyleSheet(
                "background:#2A2108; color:#FDE68A; border-radius:8px; padding:10px;"
            )
        else:
            self.verdict.setText(
                f"Лучше простого угадывания на {accuracy - baseline:.3f}."
            )
            self.verdict.setStyleSheet(
                "background:#0F2A1A; color:#A7F3C0; border-radius:8px; padding:10px;"
            )

        self.metrics_label.setText(
            f"Для любопытных: accuracy {report['accuracy']:.3f} · recall {report['recall']:.3f} · "
            f"precision {report['precision']:.3f} · specificity {report['specificity']:.3f}"
        )
        self.save_btn.setEnabled(True)
        self.export_btn.setEnabled(True)

    # ---------- сохранение ----------
    def save_to_db(self):
        try:
            exp_id = save_experiment(self.last_name, self.last_metrics)
        except Exception as err:  # например, PostgreSQL не запущен
            QMessageBox.critical(self, "Ошибка БД", str(err))
            return
        self.show_status(f"Сохранено в БД: эксперимент #{exp_id}")

    def export_model(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить модель", f"{self.last_name}.joblib", "Joblib (*.joblib)"
        )
        if path:
            joblib.dump(self.last_model, path)
            self.show_status(f"Модель сохранена: {path}")


class CodeTab(QWidget):
    """Вкладка «С кодом»: редактор, кнопка «Выполнить», консоль и список переменных."""

    def __init__(self, show_status):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.show_status = show_status
        self.namespace = {}  # словарь, в котором живут переменные выполненного кода

        mono = QFont("Consolas", 10)

        self.editor = QPlainTextEdit(CODE_TEMPLATE)
        self.editor.setFont(mono)
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)  # в консоль пользователь не пишет
        self.console.setFont(mono)
        self.variables = QListWidget()

        run_btn = QPushButton("▶  Выполнить   Ctrl+Enter")
        run_btn.setObjectName("primary")
        run_btn.clicked.connect(self.run_code)
        reset_btn = QPushButton("Вернуть пример")
        reset_btn.clicked.connect(lambda: self.editor.setPlainText(CODE_TEMPLATE))
        clear_btn = QPushButton("Очистить консоль")
        clear_btn.clicked.connect(self.console.clear)
        # Горячая клавиша Ctrl+Enter запускает тот же метод, что и кнопка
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
        side.addWidget(QLabel("Переменные"))
        side.addWidget(self.variables)

        layout = QHBoxLayout(self)
        layout.addLayout(center, 4)
        layout.addLayout(side, 1)

    def run_code(self):
        code = self.editor.toPlainText()
        buffer = io.StringIO()  # сюда попадёт всё, что код напечатает через print
        self.namespace = {}
        error = None

        self.console.appendPlainText(">>> запуск")
        try:
            # redirect_stdout временно отправляет print не в терминал, а в buffer
            with contextlib.redirect_stdout(buffer):
                # exec выполняет любой код, поэтому вкладку стоит давать только своим
                exec(code, self.namespace)
        except ruff check --fix --show-fixesException:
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
            # пропускаем служебные имена, импортированные модули, функции и классы
            if (
                name.startswith("_")
                or isinstance(value, types.ModuleType)
                or callable(value)
            ):
                continue
            if hasattr(value, "shape"):  # у DataFrame и массивов NumPy есть размер
                info = f"{type(value).__name__} {value.shape}"
            else:
                info = type(value).__name__
            self.variables.addItem(f"{name}: {info}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ML Studio")
        self.resize(1200, 800)

        status = (
            self.statusBar().showMessage
        )  # передаём вкладкам функцию, а не вызываем её
        tabs = QTabWidget()
        tabs.addTab(NoCodeTab(status), "Без кода")
        tabs.addTab(CodeTab(status), "С кодом")
        self.setCentralWidget(tabs)
        status("Готово")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
