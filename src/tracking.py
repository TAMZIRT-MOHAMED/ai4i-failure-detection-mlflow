import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import mlflow
from mlflow.tracking import MlflowClient

from src.validation import (
    CV_SHUFFLE,
    DATA_PATH,
    DECISION_THRESHOLD,
    FEATURES,
    POSITIVE_LABEL,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    folds_sha256,
    summarize_validation,
)

EXPERIMENT_NAME = "ai4i-failure-detection"


def configure_tracking():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return mlflow.set_experiment(EXPERIMENT_NAME)


def source_snapshot():
    paths = sorted(Path("src").glob("*.py")) + [Path("requirements.txt")]
    return {path.as_posix(): path.read_text() for path in paths}


def source_sha256():
    payload = json.dumps(source_snapshot(), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def log_protocol(dataset_sha256, X_dev, folds):
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    mlflow.log_params(
        {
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
            "git_commit": commit or "unavailable",
            "source_sha256": source_sha256(),
        }
    )


def log_validation_scores(scores):
    for index in range(len(scores["average_precision"])):
        mlflow.log_metrics(
            {f"cv_{metric}": float(values[index]) for metric, values in scores.items()},
            step=index + 1,
        )
    mlflow.log_metrics(summarize_validation(scores))


def require_artifact_access(experiment):
    if experiment.artifact_location.startswith("mlflow-artifacts:"):
        if not mlflow.get_tracking_uri().startswith(("http://", "https://")):
            raise ValueError(
                "Cette expérience utilise le serveur d’artefacts. Définir "
                "MLFLOW_TRACKING_URI avec son URL HTTP, par exemple http://127.0.0.1:5001."
            )


def read_artifact_json(run_id, artifact_path):
    with TemporaryDirectory(prefix="ai4i-artifact-") as directory:
        downloaded = MlflowClient().download_artifacts(run_id, artifact_path, directory)
        return json.loads(Path(downloaded).read_text())


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(content, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Vérifier le suivi et les artefacts MLflow.")
    parser.add_argument("--author", choices=["ss", "mt"], required=True)
    args = parser.parse_args()
    experiment = configure_tracking()
    require_artifact_access(experiment)
    with mlflow.start_run(run_name=f"tracking-check-{args.author}") as run:
        mlflow.set_tags({"stage": "tracking-check", "author": args.author})
        mlflow.log_dict({"author": args.author, "experiment": EXPERIMENT_NAME}, "check.json")
        with TemporaryDirectory(prefix="ai4i-tracking-") as directory:
            downloaded = MlflowClient().download_artifacts(run.info.run_id, "check.json", directory)
            assert json.loads(Path(downloaded).read_text())["author"] == args.author
    print(f"Suivi et transfert d’artefact vérifiés pour {args.author} | Run {run.info.run_id}")


if __name__ == "__main__":
    main()
