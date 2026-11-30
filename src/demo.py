import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from mlflow.tracking import MlflowClient

from src.tracking import configure_tracking


def main():
    parser = argparse.ArgumentParser(description="Présenter les résultats et vérifier le rechargement.")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    reports = parser.parse_args().reports_dir
    configure_tracking()
    selection = json.loads((reports / "selection.json").read_text())
    final = json.loads((reports / "final_evaluation.json").read_text())
    run = MlflowClient().get_run(final["run_id"])
    if run.info.status != "FINISHED":
        raise ValueError("Le run final doit être terminé pour la démonstration.")
    if final["selected_run_id"] != selection["selected_run_id"]:
        raise ValueError("Le résultat final ne correspond pas à la sélection.")
    table = pd.read_csv(reports / "validation.csv")
    columns = ["name", "cv_average_precision_mean", "cv_precision_mean", "cv_recall_mean"]
    print(table[columns].to_string(index=False), flush=True)
    print(f"Modèle retenu {selection['run_name']} | Run final {run.info.run_id}", flush=True)
    print(json.dumps(final["metrics"], indent=2), flush=True)
    subprocess.run(
        [sys.executable, "-m", "src.predict", "--report", str(reports / "final_evaluation.json")],
        check=True,
    )


if __name__ == "__main__":
    main()
