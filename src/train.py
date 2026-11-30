import argparse
import json

import mlflow

from src.models import VARIANTS, build_model
from src.tracking import (
    configure_tracking,
    log_protocol,
    log_validation_scores,
    require_artifact_access,
    source_snapshot,
)
# Preserve the notebook's original import path.
from src.validation import (
    DATA_PATH,
    evaluate_validation,
    load_dataset,
    split_dataset,
    summarize_validation,
    validation_folds,
)


def train_candidate(family, variant, author):
    data, dataset_sha256 = load_dataset()
    X_dev, _, y_dev, _ = split_dataset(data)
    folds = validation_folds(X_dev, y_dev)
    model = build_model(family, variant)
    experiment = configure_tracking()
    if family != "baseline":
        require_artifact_access(experiment)
    name = "baseline-prior" if family == "baseline" else f"{family}-{variant}-{author}"
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags(
            {"stage": "validation", "family": family, "variant": variant, "author": author}
        )
        log_protocol(dataset_sha256, X_dev, folds)
        classifier = model if family == "baseline" else model.named_steps["classifier"]
        mlflow.log_params(
            {
                "classifier": type(classifier).__name__,
                "model_config": json.dumps({"family": family, "variant": variant}),
                **{f"model__{key}": value for key, value in classifier.get_params().items()},
            }
        )
        scores = evaluate_validation(model, X_dev, y_dev, folds)
        log_validation_scores(scores)
        mlflow.log_metric("failure_prevalence", float(data["Machine failure"].mean()))
        if family != "baseline":
            mlflow.log_dict(source_snapshot(), "source.json")
            mlflow.log_dict(
                {metric: values.tolist() for metric, values in scores.items()}, "fold_scores.json"
            )
    mean_ap = summarize_validation(scores)["cv_average_precision_mean"]
    print(f"Run {name} {run.info.run_id} | Average Precision moyenne : {mean_ap:.6f}")
    return run.info.run_id


def main():
    parser = argparse.ArgumentParser(description="Évaluer les candidats sur les cinq plis communs.")
    parser.add_argument("--family", choices=["baseline", "logreg", "rf"], default="baseline")
    parser.add_argument("--variant", choices=[*VARIANTS, "all"], default="all")
    parser.add_argument("--author", choices=["ss", "mt"])
    args = parser.parse_args()
    author = args.author or {"baseline": "binome", "logreg": "ss", "rf": "mt"}[args.family]
    variants = VARIANTS if args.variant == "all" else [args.variant]
    if args.family == "baseline":
        variants = ["standard"]
    for variant in variants:
        train_candidate(args.family, variant, author)


if __name__ == "__main__":
    main()
