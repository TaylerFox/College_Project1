import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


def train_digit_model():
    digits = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        digits.data, digits.target, test_size=0.2, random_state=4, stratify=digits.target)
    model = MLPClassifier(hidden_layer_sizes=(64,), max_iter=1000, random_state=4)
    model.fit(x_train, y_train)
    accuracy = model.score(x_test, y_test)
    return {"model": model, "accuracy": accuracy}


def drawing_to_digit(ink):
    filled = np.asarray(ink) > 0.5
    if not filled.any():
        raise ValueError("Холст пустой - нарисуйте цифру")
    rows = np.where(filled.any(axis=1))[0]
    cols = np.where(filled.any(axis=0))[0]
    crop = filled[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    side = max(crop.shape)
    square = np.zeros((side, side), dtype=bool)
    top = (side - crop.shape[0]) // 2
    left = (side - crop.shape[1]) // 2
    square[top:top + crop.shape[0], left:left + crop.shape[1]] = crop
    big = np.zeros((32, 32), dtype=bool)
    big[2:30, 2:30] = resize_nearest(square, 28, 28)
    small = big.reshape(8, 4, 8, 4).sum(axis=(1, 3))
    return small.astype(float)


def resize_nearest(image, height, width):
    rows = (np.arange(height) * image.shape[0] / height).astype(int)
    cols = (np.arange(width) * image.shape[1] / width).astype(int)
    return image[rows][:, cols]


def predict_digit(model, image):
    row = np.asarray(image).reshape(1, -1)
    proba = model.predict_proba(row)[0]
    best = int(np.argmax(proba))
    return best, list(proba)


if __name__ == "__main__":
    result = train_digit_model()
    print(result["accuracy"])