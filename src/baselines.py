"""
Baselines.
    B0: always predict the most frequent label.
    B1: TF-IDF (single words + word pairs) and logistic regression, tuned on dev.

Run from the project root (after python src/split_data.py):
    python src/baselines.py
"""

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer  # turns texts into TF-IDF numbers

from classify import train_and_evaluate
from evaluate import evaluate
from load_data import get_labels, get_texts, load_split


def run_b0(name, train_rows, dev_rows, test_rows):
    """B0: learn the most frequent label from train, then always predict it."""
    # B0 ignores the text. sklearn still expects one feature per row,
    # so we give every row a dummy feature [0].
    model = DummyClassifier(strategy="most_frequent")
    model.fit([[0]] * len(train_rows), get_labels(train_rows))
    print(f"\n{name} always predicts:", model.predict([[0]])[0])

    evaluate(f"{name} dev", get_labels(dev_rows), model.predict([[0]] * len(dev_rows)))
    evaluate(f"{name} test", get_labels(test_rows), model.predict([[0]] * len(test_rows)))


def run_b1(name, train_rows, dev_rows, test_rows):
    """B1: TF-IDF features and logistic regression, tuned on dev."""
    # TF-IDF: turn each passage into a vector of word weights.
    # ngram_range=(1, 2): use single words ("salty") and word pairs ("so salty").
    # lowercase=True: "Salty" and "salty" count as the same word.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)

    # fit_transform: learn the vocabulary and word weights from TRAIN only,
    # then turn the training texts into vectors.
    train_x = vectorizer.fit_transform(get_texts(train_rows))

    # transform: turn dev and test into vectors using the TRAIN vocabulary.
    # We never fit on dev or test, so the model can't peek at them.
    dev_x = vectorizer.transform(get_texts(dev_rows))
    test_x = vectorizer.transform(get_texts(test_rows))

    # Logistic regression, tuned on dev (same function as M1 and M2).
    train_and_evaluate(name, [0.1, 1, 10],
                       train_x, get_labels(train_rows),
                       dev_x, get_labels(dev_rows),
                       test_x, get_labels(test_rows))


if __name__ == "__main__":
    # E1: the normal split (all 10 words). The split is made once by split_data.py.
    train_rows = load_split("train")
    dev_rows = load_split("dev")
    test_rows = load_split("test")
    run_b0("B0", train_rows, dev_rows, test_rows)
    run_b1("B1", train_rows, dev_rows, test_rows)
