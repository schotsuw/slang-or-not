"""Shared evaluation used by every model (Baseline 0, Baseline 1, Model 1, Model 2), and saving result tables."""

import csv

from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from load_data import RESULTS_DIR

LABELS = ["non-slang", "slang"]


def evaluate(name, gold_labels, predicted_labels):
    """Print the scores for one model on one split, and return them as a dict."""
    # Precision, recall and F1 for the slang class.
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold_labels, predicted_labels, labels=["slang"], zero_division=0)
    scores = {
        "n": len(gold_labels),
        "macro_f1": f1_score(gold_labels, predicted_labels, labels=LABELS,
                             average="macro", zero_division=0),  # our main metric
        "accuracy": accuracy_score(gold_labels, predicted_labels),
        "slang_precision": precision[0],
        "slang_recall": recall[0],
        "slang_f1": f1[0],
    }

    print(f"\n=== {name} (n={scores['n']}) ===")
    print(f"Macro-F1: {scores['macro_f1']:.3f}   (main metric)")
    print(f"Accuracy: {scores['accuracy']:.3f}")
    # Precision / recall / F1 for each class, slang and non-slang.
    print(classification_report(gold_labels, predicted_labels, labels=LABELS,
                                zero_division=0, digits=3))
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(gold_labels, predicted_labels, labels=LABELS))

    return scores


def save_csv(filename, records):
    """Save a list of dicts as results/<filename>. Decimal numbers are rounded to 3 places."""
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        for record in records:
            writer.writerow({key: round(value, 3) if isinstance(value, float) else value
                             for key, value in record.items()})
    print(f"Saved results/{filename}")
