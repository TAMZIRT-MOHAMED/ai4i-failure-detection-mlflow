import hashlib
import json
from io import BytesIO
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

DATA_PATH = Path("data/ai4i+2020+predictive+maintenance+dataset/ai4i2020.csv")
TARGET = "Machine failure"
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
CV_SHUFFLE = True
POSITIVE_LABEL = 1
DECISION_THRESHOLD = 0.5


def load_dataset():
    csv_bytes = DATA_PATH.read_bytes()
    data = pd.read_csv(BytesIO(csv_bytes), encoding="utf-8-sig")
    return data, hashlib.sha256(csv_bytes).hexdigest()


def split_dataset(data):
    """Return raw features and labels in development/test order."""
    target = data[TARGET]
    return train_test_split(
        data[FEATURES],
        target,
        test_size=TEST_SIZE,
        stratify=target,
        random_state=RANDOM_STATE,
    )


def validation_folds(X_dev, y_dev):
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=CV_SHUFFLE, random_state=RANDOM_STATE)
    return list(splitter.split(X_dev, y_dev))


def folds_sha256(X_dev, folds):
    """Hash the ordered training and validation row indices in the source CSV."""
    source_rows = X_dev.index.to_numpy()
    partitions = [
        [source_rows[train].tolist(), source_rows[validation].tolist()]
        for train, validation in folds
    ]
    encoded = json.dumps(partitions, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def score_classifier(classifier, X, y):
    positive_column = list(classifier.classes_).index(POSITIVE_LABEL)
    probabilities = classifier.predict_proba(X)[:, positive_column]
    predictions = (probabilities >= DECISION_THRESHOLD).astype(int)
    confusion = confusion_matrix(y, predictions, labels=[0, POSITIVE_LABEL])
    return {
        "average_precision": average_precision_score(y, probabilities, pos_label=POSITIVE_LABEL),
        "precision": precision_score(y, predictions, pos_label=POSITIVE_LABEL, zero_division=0),
        "recall": recall_score(y, predictions, pos_label=POSITIVE_LABEL, zero_division=0),
        "false_positives": int(confusion[0, 1]),
        "false_negatives": int(confusion[1, 0]),
    }


def evaluate_validation(classifier, X_dev, y_dev, folds):
    results = cross_validate(
        classifier, X_dev, y_dev, cv=folds, scoring=score_classifier, error_score="raise"
    )
    return {
        name.removeprefix("test_"): values
        for name, values in results.items()
        if name.startswith("test_")
    }


def summarize_validation(scores):
    return {
        "cv_average_precision_mean": float(scores["average_precision"].mean()),
        "cv_average_precision_std": float(scores["average_precision"].std(ddof=0)),
        "cv_precision_mean": float(scores["precision"].mean()),
        "cv_recall_mean": float(scores["recall"].mean()),
        "cv_false_positives_total": int(scores["false_positives"].sum()),
        "cv_false_negatives_total": int(scores["false_negatives"].sum()),
    }


def main():
    data, dataset_sha256 = load_dataset()
    X_dev, X_test, y_dev, _ = split_dataset(data)
    folds = validation_folds(X_dev, y_dev)
    print(f"dataset_sha256={dataset_sha256}")
    print(f"cv_folds_sha256={folds_sha256(X_dev, folds)}")
    print(f"Développement : {len(X_dev)} observations | Test final : {len(X_test)} observations")
    for number, (train, validation) in enumerate(folds, start=1):
        failures = y_dev.iloc[validation].eq(POSITIVE_LABEL).sum()
        print(
            f"Pli {number} : {len(train)} entraînement, {len(validation)} validation, "
            f"{failures} défaillances en validation"
        )


if __name__ == "__main__":
    main()
