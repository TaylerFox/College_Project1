import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
def load_data(path):
    try:
        df = pd.read_csv(path)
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
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=random_state, stratify=y)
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
if __name__ == "__main__":
    df= load_data("nov25_2026work.csv")
    x_train, x_test, y_train, y_test = split_data(df, "passed")
    knn_N1 = KNeighborsClassifier(n_neighbors= 4)
    knn_N1.fit(x_train, y_train)
    logreg = LogisticRegression()
    logreg.fit(x_train, y_train)
    print(evaluate(knn_N1, x_test, y_test))
    print(evaluate(logreg, x_test, y_test))
    print(compare_models(x_train, x_test, y_train, y_test, knn_N1, logreg))
    for w in check_data(df, "passed"):
        print(w)
    print(logreg.coef_, logreg.intercept_)
