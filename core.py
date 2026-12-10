import pandas as pdd
from sklearn import metrics
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from db import save_experiment


def load_data(path):
    try:
        df = pdd.read_csv(path)
        df = df.dropna()
        return df
    except FileNotFoundError as err:
        print(f"Ваш файл не был найден!\nвот детали: {err}")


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
    x = df.drop(columns=target)
    y = df[target]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return x_train, x_test, y_train, y_test


def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return metrics.accuracy_score(y_test, y_pred)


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
    x = df.drop(columns=target)
    y = df[target]
    cross_val = cross_val_score(model, x, y, cv=5, scoring="accuracy")
    val_mean = cross_val.mean()
    val_std = cross_val.std()
    return f"Среднее нашей кросс валидаций: {val_mean:.3f}\nСтандартное отклонение:{val_std}"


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
    end_result = {
        "matrix": [[tn, fp], [fn, tp]],
        "recall": recall,
        "precision": precision,
        "accuracy": accuracy,
        "specificity": specificity,
    }
    return end_result


def to_classes(y_prob, threshold=0.5):
    y_proba = y_prob[:, 1]
    return (y_proba >= threshold).astype(int)


def threshold_report(y_true, y_prob, threshold):
    y_pred = to_classes(y_prob, threshold=threshold)
    report = confusion_report(y_true, y_pred)
    report.update({"threshold": threshold})
    return report


def grid_search(model, x_train, y_train, param_grid):
    grid = GridSearchCV(model, param_grid, cv=5, scoring="accuracy")
    grid.fit(x_train, y_train)
    return {
        "grid": grid,
        "best_params": grid.best_params_,
        "best_score": grid.best_score_,
    }


if __name__ == "__main__":
    url = (
        "https://raw.githubusercontent.com/pandas-dev/pandas/main/doc/data/titanic.csv"
    )
    df = load_data(url)
    df = df[["Pclass", "Age", "SibSp", "Parch", "Fare", "Survived"]]
    x_train, x_test, y_train, y_test = split_data(df, "Survived")
    knn_N1 = KNeighborsClassifier(n_neighbors=4)
    knn_N1.fit(x_train, y_train)
    logreg = LogisticRegression()
    logreg.fit(x_train, y_train)
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_test)
    proba = pipe.predict_proba(x_test)
    print(evaluate(knn_N1, x_test, y_test), end="\n\n")
    print(evaluate(logreg, x_test, y_test), end="\n\n")
    print(compare_models(x_train, x_test, y_train, y_test, knn_N1, logreg), end="\n\n")
    print(metrics.accuracy_score(y_test, pipe.predict(x_test)), end="\n\n")
    print(cross_validate_model(logreg, df, "Survived"), end="\n\n")
    print(confusion_report(y_test, pred), end="\n\n")
    print(threshold_report(y_test, proba, 0.5))
    print(threshold_report(y_test, proba, 0.3))
    param_logreg = [0.001, 0.01, 0.1, 1, 10, 100]
    reg_param = {"logisticregression__C": param_logreg}
    pipe_log_reg = make_pipeline(StandardScaler(), LogisticRegression())
    result = grid_search(pipe_log_reg, x_train, y_train, reg_param)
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
    kn_pipe_report = confusion_report(y_test, knn_pipe_pred)
    kn_pipe_metrics = {l: float(b) for l, b in kn_pipe_report.items() if l != "matrix"}
    report = confusion_report(y_test, pred)
    metrics_dict = {k: float(v) for k, v in report.items() if k != "matrix"}
    save_experiment("logreg", metrics_dict)
    save_experiment("knn", kn_pipe_metrics)
