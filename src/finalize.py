import argparse
import json
import os
import warnings
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.models import build_model
from src.tracking import (
    configure_tracking,
    log_protocol,
    read_artifact_json,
    require_artifact_access,
    source_snapshot,
    write_json,
)
from src.validation import (
    DECISION_THRESHOLD,
    POSITIVE_LABEL,
    folds_sha256,
    load_dataset,
    score_classifier,
    split_dataset,
    validation_folds,
)

REPORTS = Path("reports")


@contextmanager
def exclusive_lock(path):
    with path.open("a+b") as lock:
        if os.name == "nt":
            # msvcrt.locking locks bytes from the current file position.
            if lock.tell() == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


def publish_evaluation(result):
    with mlflow.start_run(run_id=result["run_id"]):
        mlflow.log_metrics(result["metrics"])
        mlflow.log_dict(result, "evaluation.json")


def finalize(reports):
    final_path = reports / "final_evaluation.json"
    selection = json.loads((reports / "selection.json").read_text())
    experiment = configure_tracking()
    require_artifact_access(experiment)
    client = MlflowClient()
    if final_path.exists():
        result = json.loads(final_path.read_text())
        if result["selected_run_id"] != selection["selected_run_id"]:
            raise ValueError("Le test final est déjà associé à une autre sélection.")
        try:
            final_run = client.get_run(result["run_id"])
        except MlflowException as error:
            if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            # The historical result is local, but its run is on another server.
            # Reuse the recorded scores without evaluating the test set again.
            warnings.warn(
                "Run final absent du serveur MLflow actuel : résultats historiques "
                "réutilisés depuis final_evaluation.json, sans nouvelle évaluation.",
                RuntimeWarning,
                stacklevel=2,
            )
            return result
        if final_run.info.status != "FINISHED":
            publish_evaluation(result)
        return result

    previous = client.search_runs(
        [experiment.experiment_id],
        filter_string=(
            "tags.stage = 'final' "
            f"and params.selected_run_id = '{selection['selected_run_id']}'"
        ),
    )
    if previous:
        run = previous[0]
        if run.info.status == "FINISHED":
            result = read_artifact_json(run.info.run_id, "evaluation.json")
            write_json(final_path, result)
            return result
        if run.info.status == "RUNNING" or run.data.tags.get("test_evaluation_started") == "true":
            raise ValueError(
                "Une finalisation est déjà ouverte. Reprendre sur le poste hôte "
                "avec son fichier reports/final_evaluation.json."
            )

    candidate = client.get_run(selection["selected_run_id"])
    if candidate.info.status != "FINISHED" or candidate.data.tags.get("stage") != "validation":
        raise ValueError("Le candidat doit être un run de validation terminé.")
    data, dataset_sha256 = load_dataset()
    X_dev, X_test, y_dev, y_test = split_dataset(data)
    folds = validation_folds(X_dev, y_dev)
    fingerprint = folds_sha256(X_dev, folds)
    if selection["dataset_sha256"] != dataset_sha256 or selection["cv_folds_sha256"] != fingerprint:
        raise ValueError("Les données ou les plis diffèrent de la sélection.")
    if selection["decision_threshold"] != DECISION_THRESHOLD:
        raise ValueError("Le seuil diffère du protocole commun.")
    config = selection["model_config"]
    if json.loads(candidate.data.params["model_config"]) != config:
        raise ValueError("La configuration diffère du candidat sélectionné.")
    if config["family"] != "baseline":
        sources = read_artifact_json(candidate.info.run_id, "source.json")
        for path in ("src/models.py", "src/validation.py", "requirements.txt"):
            if sources[path] != Path(path).read_text():
                raise ValueError(f"Le fichier {path} diffère des sources du candidat.")
    model = build_model(**config)
    with mlflow.start_run(run_name=f"final-{selection['run_name']}") as run:
        mlflow.set_tags({"stage": "final", "author": "binome"})
        log_protocol(dataset_sha256, X_dev, folds)
        mlflow.log_params(
            {"selected_run_id": candidate.info.run_id, "model_config": json.dumps(config)}
        )
        mlflow.log_dict(source_snapshot(), "source.json")
        model.fit(X_dev, y_dev)
        examples = pd.concat(
            [X_dev.loc[y_dev.eq(0)].head(3), X_dev.loc[y_dev.eq(1)].head(2)]
        )
        positive_column = list(model.classes_).index(POSITIVE_LABEL)
        probabilities = model.predict_proba(examples)[:, positive_column]
        mlflow.log_dict(examples.to_dict(orient="records"), "demo_input.json")
        mlflow.log_dict(
            {
                "source_rows": examples.index.tolist(),
                "probabilities": probabilities.tolist(),
                "predictions": (probabilities >= DECISION_THRESHOLD).astype(int).tolist(),
            },
            "demo_expected.json",
        )
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="pipeline",
            input_example=examples,
            signature=infer_signature(examples, model.predict_proba(examples)),
            pyfunc_predict_fn="predict_proba",
            serialization_format="cloudpickle",
            pip_requirements=[
                f"{package}=={version(package)}"
                for package in ("mlflow", "scikit-learn", "pandas", "numpy", "cloudpickle")
            ],
        )
        mlflow.set_tag("test_evaluation_started", "true")
        scores = score_classifier(model, X_test, y_test)
        failures = int(y_test.eq(POSITIVE_LABEL).sum())
        false_positives = scores["false_positives"]
        false_negatives = scores["false_negatives"]
        result = {
            "run_id": run.info.run_id,
            "selected_run_id": candidate.info.run_id,
            "model_uri": model_info.model_uri,
            "dataset_sha256": dataset_sha256,
            "cv_folds_sha256": fingerprint,
            "decision_threshold": DECISION_THRESHOLD,
            "test_observations": len(X_test),
            "metrics": {f"test_{name}": float(value) for name, value in scores.items()},
            "confusion_matrix": [
                [len(y_test) - failures - false_positives, false_positives],
                [false_negatives, failures - false_negatives],
            ],
        }
        # Save the computed scores before network logging so a retry can reuse them.
        write_json(final_path, result)
        mlflow.log_metrics(result["metrics"])
        mlflow.log_dict(result, "evaluation.json")
    return result


def main():
    parser = argparse.ArgumentParser(description="Finaliser une sélection et sauvegarder son évaluation.")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS)
    reports = parser.parse_args().reports_dir
    reports.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(reports / ".finalize.lock"):
        result = finalize(reports)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
