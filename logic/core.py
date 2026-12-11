import pandas as pd
from sklearn import metrics
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from database.db import save_experiment


def load_data(path):
    try:
        df = pd.read_csv(path)
        df = df.dropna()
        return df
    except FileNotFoundError as err:
        raise FileNotFoundError(f"Файл не найден: {path}\nВот детали: {err}")

    except pd.errors.EmptyDataError as err:
        raise pd.errors.EmptyDataError(f"Ваш файл пустой!: {path}\nВот детали: {err}")

    except pd.errors.ParserError as err:
        raise pd.errors.ParserError(f"Ваш файл испорчен! "
                                    f"(К примеру строки с разным количеством столбцов): {path}"
                                    f"\nВот детали: {err}")

    except UnicodeDecodeError as err:
        raise ValueError(f"Кодировка файла не совпадает с той, что ожидает программа: {path}\nВот детали: {err}")

    except PermissionError as err:
        raise PermissionError(f"нет прав на чтение файла!: {path}"
                                 f"\nВот детали: {err}")

    except ValueError as err:
        raise ValueError(f"Данные есть но они не подходят!: {path}\nВот детали: {err}")


def check_data(df, target):
    warnings = []
    if target not in df.columns:
        warnings.append(f"Столбца {target} нет в таблице")
        return warnings

    missing = df.isna().sum()
    for column, count in missing.items():
        if count > 0:
            warnings.append(f"В столбце {column} пропусков: {count}")

    duplicates = df.duplicated().sum()
    if duplicates > 0:
        warnings.append(f"Полностью повторяющихся строк: {duplicates}")

    shares = df[target].value_counts(normalize=True)
    if shares.min() < 0.2:
        warnings.append(f"Самый редкий класс в {target}: {shares.min():.0%}")
    return warnings


def split_data(df, target, test_size=0.2, random_state=4):
    try:
        x = df.drop(columns=target)
        y = df[target]
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=test_size, random_state=random_state, stratify=y
        )
        return x_train, x_test, y_train, y_test

    except KeyError as err:
        raise KeyError(f"нет столбца {target}\nВот детали: {err}")

    except ValueError as err:
        raise ValueError(f"слишком мало примеров в классе для stratify\nВот детали: {err}")


def train_model(model, x_train, y_train):
    try:
        model.fit(x_train, y_train)
        return model

    except ValueError as err:
        raise ValueError(f"Произошла ошибка при тренировке модели!\nВот детали: {err}")


def evaluate(model, x_test, y_test):
    try:
        y_pred = model.predict(x_test)
        return metrics.accuracy_score(y_test, y_pred)

    except ValueError as err:
        raise ValueError(f"Произошла ошибка при расчете результатов модели!\nВот детали: {err}")


def compare_models(x_train, x_test, y_train, y_test, *models):
    results = {}
    for model in models:
        name = type(model).__name__
        train_model(model, x_train, y_train)
        results[name] = evaluate(model, x_test, y_test)
    return results


def make_model(classifier):
    pipe = make_pipeline(StandardScaler(), classifier)
    return pipe


def cross_validate_model(model, df, target):
    try:
        x = df.drop(columns=target)
        y = df[target]
        cv_scores = cross_val_score(model, x, y, cv=5, scoring="accuracy")
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        return f"Среднее нашей кросс валидаций: {cv_mean:.3f}\nСтандартное отклонение:{cv_std:.3f}"

    except KeyError as err:
        raise KeyError(f"Нет столбца: {target}\nВот детали: {err}")

    except ValueError as err:
        raise ValueError(f"Мало строк для кросс валидаций!\nВот детали: {err}")


def confusion_report(y_true, y_pred):
    conf_matrix = metrics.confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = conf_matrix.ravel()
    if tp + fn == 0:
        recall = float("nan")
    else:
        recall = tp / (tp + fn)

    if tp + fp == 0:
        precision = float("nan")
    else:
        precision = tp / (tp + fp)

    if tp + tn + fp + fn == 0:
        accuracy = float("nan")
    else:
        accuracy = (tp + tn) / (tp + tn + fp + fn)

    if tn + fp == 0:
        specificity = float("nan")
    else:
        specificity = tn / (tn + fp)
    report = {
        "matrix": [[tn, fp], [fn, tp]],
        "recall": recall,
        "precision": precision,
        "accuracy": accuracy,
        "specificity": specificity,
    }
    return report


def to_classes(positive_proba, threshold=0.5):
    try:
        y_proba = positive_proba[:, 1]
        return (y_proba >= threshold).astype(int)

    except IndexError as err:
        raise IndexError(f"массив из одного столбца!\nВот детали: {err}")

    except TypeError as err:
        raise TypeError(f"передан обычный список а не numpy array!\nВот детали: {err}")


def threshold_report(y_true, y_prob, threshold):
    y_pred = to_classes(y_prob, threshold=threshold)
    report = confusion_report(y_true, y_pred)
    report.update({"threshold": threshold})
    return report


def grid_search(model, x_train, y_train, param_grid):
    try:
        grid = GridSearchCV(model, param_grid, cv=5, scoring="accuracy")
        grid.fit(x_train, y_train)
        return {
            "grid": grid,
            "best_params": grid.best_params_,
            "best_score": grid.best_score_,
        }

    except ValueError as err:
        raise ValueError(f"Произошла ошибка при поиске параметров!\nВот детали: {err}")


if __name__ == "__main__":
    url = (
        "https://raw.githubusercontent.com/pandas-dev/pandas/main/doc/data/titanic.csv"
    )
    df = load_data(url)
    df = df[["Pclass", "Age", "SibSp", "Parch", "Fare", "Survived"]]
    x_train, x_test, y_train, y_test = split_data(df, "Survived")
    knn_model = KNeighborsClassifier(n_neighbors=4)
    knn_model.fit(x_train, y_train)
    logreg = LogisticRegression()
    logreg.fit(x_train, y_train)
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    pipe.fit(x_train, y_train)
    pipe_pred = pipe.predict(x_test)
    pipe_proba = pipe.predict_proba(x_test)
    print(evaluate(knn_model, x_test, y_test), end="\n\n")
    print(evaluate(logreg, x_test, y_test), end="\n\n")
    print(compare_models(x_train, x_test, y_train, y_test, knn_model, logreg), end="\n\n")
    print(metrics.accuracy_score(y_test, pipe.predict(x_test)), end="\n\n")
    print(cross_validate_model(logreg, df, "Survived"), end="\n\n")
    print(confusion_report(y_test, pipe_pred), end="\n\n")
    print(threshold_report(y_test, pipe_proba, 0.5))
    print(threshold_report(y_test, pipe_proba, 0.3))
    c_values = [0.001, 0.01, 0.1, 1, 10, 100]
    param_grid = {"logisticregression__C": c_values}
    grid_pipe = make_pipeline(StandardScaler(), LogisticRegression())
    result = grid_search(grid_pipe, x_train, y_train, param_grid)
    print(
        f"настройки grid: {result['grid']}"
        f"\nПараметры Лучшей Модели: {result['best_params']}"
        f"\nТочность лучшей модели: {result['best_score']}"
    )
    dummy_clf = DummyClassifier(strategy="most_frequent")
    dummy_clf.fit(x_train, y_train)
    print(
        "Точность DummyClassifier для сравнения",
        metrics.accuracy_score(y_test, dummy_clf.predict(x_test)),
    )
    knn_pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
    knn_pipe.fit(x_train, y_train)
    knn_pipe_pred = knn_pipe.predict(x_test)
    knn_pipe_report = confusion_report(y_test, knn_pipe_pred)
    knn_pipe_metrics = {label: float(value) for label, value in knn_pipe_report.items() if label != "matrix"}
    report = confusion_report(y_test, pipe_pred)
    metrics_dict = {label: float(value) for label, value in report.items() if label != "matrix"}
    save_experiment("logreg", metrics_dict)
    save_experiment("knn", knn_pipe_metrics)
