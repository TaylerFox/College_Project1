import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


def train_spam_model(path="data/sms_spam.tsv"):
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"])
    df = df.drop_duplicates()
    y = df["label"] == "spam"
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], y, test_size=0.2, random_state=4, stratify=y)
    model = make_pipeline(TfidfVectorizer(), MultinomialNB(alpha=0.1))
    model.fit(x_train, y_train)
    accuracy = model.score(x_test, y_test)
    recall = recall_score(y_test, model.predict(x_test))
    return {"model": model, "accuracy": accuracy, "recall": recall}


def predict_spam(model, text):
    return float(model.predict_proba([text])[0][1])