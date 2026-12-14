import logging

import pandas as pd
from sklearn import metrics
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_iris,
    load_wine,
    fetch_california_housing
)


logger = logging.getLogger(__name__)

def load_data(path):
    try:
        df = pd.read_csv(path)
        df = df.dropna()
        return df
    except FileNotFoundError as err:
        logger.error("Файл не найден: %s", err)
        raise FileNotFoundError(f"Файл не найден: {path}\nВот детали: {err}")

    except pd.errors.EmptyDataError as err:
        logger.error("Ваш файл пустой!: %s", err)
        raise pd.errors.EmptyDataError(f"Ваш файл пустой!: {path}\nВот детали: {err}")

    except pd.errors.ParserError as err:
        logger.error("Файл испорчен: %s", err)
        raise pd.errors.ParserError(f"Ваш файл испорчен! "
                                    f"(К примеру строки с разным количеством столбцов): {path}"
                                    f"\nВот детали: {err}")

    except UnicodeDecodeError as err:
        logger.error("Кодировка файла не совпадает с той, что ожидает программа: %s", err)
        raise ValueError(f"Кодировка файла не совпадает с той, что ожидает программа: {path}\nВот детали: {err}")

    except PermissionError as err:
        logger.error("нет прав на чтение файла: %s", err)
        raise PermissionError(f"нет прав на чтение файла!: {path}"
                                 f"\nВот детали: {err}")

    except ValueError as err:
        logger.error("Данные есть но они не подходят: %s", err)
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
        logger.error("нет столбца: %s", err)
        raise KeyError(f"нет столбца {target}\nВот детали: {err}")

    except ValueError as err:
        logger.error("слишком мало примеров в классе для stratify: %s", err)
        raise ValueError(f"слишком мало примеров в классе для stratify\nВот детали: {err}")


def train_model(model, x_train, y_train):
    try:
        model.fit(x_train, y_train)
        return model

    except ValueError as err:
        logger.error("Произошла ошибка при тренировке модели: %s", err)
        raise ValueError(f"Произошла ошибка при тренировке модели!\nВот детали: {err}")


def evaluate(model, x_test, y_test):
    try:
        y_pred = model.predict(x_test)
        return metrics.accuracy_score(y_test, y_pred)

    except ValueError as err:
        logger.error("Произошла ошибка при расчете результатов модели: %s", err)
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
        logger.error("Нет столбца: %s", err)
        raise KeyError(f"Нет столбца: {target}\nВот детали: {err}")

    except ValueError as err:
        logger.error("Мало строк для кросс валидаций: %s", err)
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
        logger.error("массив из одного столбца: %s", err)
        raise IndexError(f"массив из одного столбца!\nВот детали: {err}")

    except TypeError as err:
        logger.error("передан обычный список а не numpy array: %s", err)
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
        logger.error("Произошла ошибка при поиске параметров: %s", err)
        raise ValueError(f"Произошла ошибка при поиске параметров!\nВот детали: {err}")


def make_binary_target(df, target, positive=None, threshold=None):
    df = df.dropna(subset=[target]).copy()
    col = df[target]

    if threshold is not None:
        df[target] = (col > threshold).astype(int)
    elif positive is not None:
        df[target] = (col == positive).astype(int)
    elif col.nunique() == 2:
        positive = sorted(col.unique())[1]
        df[target] = (col == positive).astype(int)
    else:
        raise ValueError(
            f"В колонке «{target}» {col.nunique()} разных значений. "
            "Выберите, какое значение считать «1», или задайте порог."
        )

    counts = df[target].value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError(
            "После разбиения на два класса в одном из них меньше 2 строк. "
            "Выберите другое значение или порог."
        )
    return df


def find_best_model(candidates, x_train, y_train):
    results = []
    for name, pipe, param_grid in candidates:
        result = grid_search(pipe, x_train, y_train, param_grid)
        results.append({
            "name": name,
            "model": result["grid"].best_estimator_,
            "best_params": result["best_params"],
            "cv_score": result["best_score"],
        })
    results.sort(key=lambda r: r["cv_score"], reverse=True)  # лучший - первый
    return results


def predict_one(model, values):
    row = pd.DataFrame([values])  # одна строка с теми же колонками, что при обучении
    return float(model.predict_proba(row)[0][1])


def load_example(name):
    match name:
        case "iris":
            return load_iris(as_frame=True).frame
        case "digits":
            return load_digits(as_frame=True).frame
        case "breast_cancer":
            return load_breast_cancer(as_frame=True).frame
        case "diabetes":
            return load_diabetes(as_frame=True).frame
        case "wine":
            return load_wine(as_frame=True).frame
        case "california_housing":
            return fetch_california_housing(as_frame=True).frame
        case _:
            raise ValueError(f"Неизвестный датасет: {name}")
