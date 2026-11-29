"""
Training and evaluating our four models:
  - Baseline 0: Most-frequent class (DummyClassifier)
  - Baseline 1: TF-IDF (unigrams + bigrams) + Logistic Regression
  - Model 1:    Frozen DistilBERT target-word vector + Logistic Regression
  - Model 2:    Frozen DistilBERT whole-passage average vector + Logistic Regression
"""

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from data_utils import LABELS, print_results


def run_baseline_0(name, train_labels, dev_labels, test_labels):
    """Baseline 0: always predict the most common label in the training set."""
    # DummyClassifier ignores the input text, so we pass a placeholder [0] per row.
    clf = DummyClassifier(strategy="most_frequent")
    clf.fit([[0]] * len(train_labels), train_labels)

    most_common = clf.predict([[0]])[0]
    print(f"\n{name} always predicts: {most_common}")

    dev_preds = clf.predict([[0]] * len(dev_labels))
    test_preds = clf.predict([[0]] * len(test_labels))

    print_results(f"{name} (dev)", dev_labels, dev_preds)
    return print_results(f"{name} (test)", test_labels, test_preds)


def tune_logistic_regression(
    name, c_values, train_x, train_labels, dev_x, dev_labels, test_x, test_labels
):
    """
    Try different Logistic Regression settings on the dev set, pick the one with
    the highest dev macro-F1, and evaluate that winner once on the test set.
    """
    best_dev_f1 = -1.0
    best_model = None
    best_c = None
    best_class_weight = None

    print(f"\n{name} tuning on dev:")
    for c in c_values:
        # class_weight="balanced" gives extra weight to the rarer "slang" class (17%).
        for class_weight in [None, "balanced"]:
            clf = LogisticRegression(
                C=c,
                class_weight=class_weight,
                max_iter=2000,
                random_state=42,
            )
            clf.fit(train_x, train_labels)

            dev_preds = clf.predict(dev_x)
            dev_f1 = f1_score(
                dev_labels, dev_preds, labels=LABELS, average="macro", zero_division=0
            )
            print(f"  C={c:<5} class_weight={str(class_weight):<8} dev macro-F1={dev_f1:.3f}")

            if dev_f1 > best_dev_f1:
                best_dev_f1 = dev_f1
                best_model = clf
                best_c = c
                best_class_weight = class_weight

    print(
        f"Best on dev: C={best_c}, class_weight={best_class_weight} "
        f"(dev macro-F1={best_dev_f1:.3f})"
    )

    # Evaluate the best model on dev and (once) on test.
    print_results(f"{name} (dev)", dev_labels, best_model.predict(dev_x))
    return print_results(f"{name} (test)", test_labels, best_model.predict(test_x))


def run_baseline_1(
    name, train_texts, train_labels, dev_texts, dev_labels, test_texts, test_labels
):
    """Baseline 1: TF-IDF word unigrams & bigrams + Logistic Regression (as in Assignment 2)."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)

    # Learn vocabulary and IDF weights from TRAIN only (never peek at dev or test).
    train_x = vectorizer.fit_transform(train_texts)
    dev_x = vectorizer.transform(dev_texts)
    test_x = vectorizer.transform(test_texts)

    return tune_logistic_regression(
        name, [0.1, 1, 10], train_x, train_labels, dev_x, dev_labels, test_x, test_labels
    )


def run_embedding_model(
    name, train_x, train_labels, dev_x, dev_labels, test_x, test_labels
):
    """Model 1 or Model 2: scale DistilBERT vectors, then train Logistic Regression."""
    # StandardScaler puts each of the 768 embedding numbers on the same scale
    # (mean 0, standard deviation 1). Learned from TRAIN only.
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_x)
    dev_scaled = scaler.transform(dev_x)
    test_scaled = scaler.transform(test_x)

    return tune_logistic_regression(
        name,
        [0.01, 0.1, 1, 10],
        train_scaled,
        train_labels,
        dev_scaled,
        dev_labels,
        test_scaled,
        test_labels,
    )
