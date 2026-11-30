import argparse
import json
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from src.tracking import configure_tracking, write_json
from src.validation import (
    DECISION_THRESHOLD,
    FEATURES,
    folds_sha256,
    load_dataset,
    split_dataset,
    validation_folds,
)

REPORTS = Path("reports")
SUMMARY_METRICS = (
    "cv_average_precision_mean",
    "cv_average_precision_std",
    "cv_precision_mean",
    "cv_recall_mean",
    "cv_false_positives_total",
    "cv_false_negatives_total",
)


def main():
    parser = argparse.ArgumentParser(description="Comparer les runs compatibles et figer le choix.")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS)
    reports = parser.parse_args().reports_dir
    data, dataset_sha256 = load_dataset()
    X_dev, _, y_dev, _ = split_dataset(data)
    fingerprint = folds_sha256(X_dev, validation_folds(X_dev, y_dev))
    experiment = configure_tracking()
    candidates = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' and tags.stage = 'validation' "
            f"and params.dataset_sha256 = '{dataset_sha256}' "
            f"and params.cv_folds_sha256 = '{fingerprint}'"
        ),
        output_format="list",
    )
    rows = []
    for run in candidates:
        params = run.data.params
        if (
            json.loads(params["features"]) != FEATURES
            or float(params["decision_threshold"]) != DECISION_THRESHOLD
        ):
            continue
        rows.append(
            {
                "run_id": run.info.run_id,
                "name": run.info.run_name,
                "family": run.data.tags["family"],
                "variant": run.data.tags["variant"],
                **{name: run.data.metrics[name] for name in SUMMARY_METRICS},
            }
        )
    table = pd.DataFrame(rows)
    required = {
        ("baseline", "standard"),
        ("rf", "standard"),
        ("rf", "balanced"),
        ("logreg", "standard"),
        ("logreg", "balanced"),
    }
    found = {(row["family"], row["variant"]) for row in rows}
    if not required.issubset(found):
        raise ValueError(f"Configurations de validation manquantes {sorted(required - found)}.")
    final_path = reports / "final_evaluation.json"
    final = json.loads(final_path.read_text()) if final_path.exists() else None
    table["already_selected"] = table["run_id"].eq(final["selected_run_id"] if final else "")
    table = table.sort_values(
        ["cv_average_precision_mean", "cv_average_precision_std", "name", "already_selected", "run_id"],
        ascending=[False, True, True, False, True],
    ).drop_duplicates(["family", "variant"]).drop(columns="already_selected")
    best = MlflowClient().get_run(table.iloc[0]["run_id"])
    selection = {
        "selected_run_id": best.info.run_id,
        "run_name": best.info.run_name,
        "model_config": json.loads(best.data.params["model_config"]),
        "dataset_sha256": dataset_sha256,
        "cv_folds_sha256": fingerprint,
        "decision_threshold": DECISION_THRESHOLD,
        "criterion": "cv_average_precision_mean",
        "validation_metrics": {name: best.data.metrics[name] for name in SUMMARY_METRICS},
    }
    if final and final["selected_run_id"] != best.info.run_id:
        raise ValueError("Le test final a déjà été évalué pour une autre sélection.")
    write_json(reports / "selection.json", selection)
    table.to_csv(reports / "validation.csv", index=False)
    print(table.to_string(index=False))
    print(f"Sélection enregistrée dans {reports / 'selection.json'}")


if __name__ == "__main__":
    main()
