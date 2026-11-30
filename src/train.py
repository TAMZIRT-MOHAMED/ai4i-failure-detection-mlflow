import json
import os

import mlflow
from sklearn.dummy import DummyClassifier

from src.validation import (
    CV_SHUFFLE,
    DATA_PATH,
    DECISION_THRESHOLD,
    FEATURES,
    POSITIVE_LABEL,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    evaluate_validation,
    folds_sha256,
    load_dataset,
    split_dataset,
    summarize_validation,
    validation_folds,
)


def main():
    data, dataset_sha256 = load_dataset()
    X_dev, _, y_dev, _ = split_dataset(data)

    model = DummyClassifier(strategy="prior")
    folds = validation_folds(X_dev, y_dev)
    scores = evaluate_validation(model, X_dev, y_dev, folds)
    summary = summarize_validation(scores)

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("ai4i-failure-detection")
    with mlflow.start_run(run_name="baseline-prior") as run:
        mlflow.log_params(
            {
                "classifier": type(model).__name__,
                "strategy": model.strategy,
                "target": TARGET,
                "features": json.dumps(FEATURES),
                "positive_label": POSITIVE_LABEL,
                "decision_threshold": DECISION_THRESHOLD,
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "split_stratified": True,
                "cv_splitter": "StratifiedKFold",
                "cv_folds": len(folds),
                "cv_shuffle": CV_SHUFFLE,
                "cv_folds_sha256": folds_sha256(X_dev, folds),
                "dataset_path": DATA_PATH.as_posix(),
                "dataset_sha256": dataset_sha256,
            }
        )
        for index in range(len(folds)):
            mlflow.log_metrics(
                {f"cv_{metric}": float(values[index]) for metric, values in scores.items()},
                step=index + 1,
            )
        mlflow.log_metrics(
            {
                **summary,
                "failure_prevalence": float(data[TARGET].eq(POSITIVE_LABEL).mean()),
            }
        )

    print(
        f"Run MLflow {run.info.run_id} | "
        f"Average Precision moyenne : {summary['cv_average_precision_mean']:.6f}"
    )


if __name__ == "__main__":
    main()
