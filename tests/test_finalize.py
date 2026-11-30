import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src import finalize


class FinalEvaluationRetryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.reports = Path(self.directory.name)
        self.result = {"run_id": "final-run", "selected_run_id": "candidate"}
        (self.reports / "selection.json").write_text(json.dumps({"selected_run_id": "candidate"}))
        self.report = self.reports / "final_evaluation.json"
        self.report.write_text(json.dumps(self.result))

    def test_finished_evaluation_reuses_scores(self):
        self.check_retry("FINISHED", publish=False)

    def test_failed_logging_resumes_without_evaluating_again(self):
        self.check_retry("FAILED", publish=True)

    def check_retry(self, status, publish):
        with (
            patch.object(finalize, "configure_tracking"),
            patch.object(finalize, "require_artifact_access"),
            patch.object(finalize, "MlflowClient") as client,
            patch.object(finalize, "load_dataset") as load,
            patch.object(finalize, "publish_evaluation") as log,
        ):
            client.return_value.get_run.return_value.info.status = status
            self.assertEqual(finalize.finalize(self.reports), self.result)
            load.assert_not_called()
            self.assertEqual(log.call_count, int(publish))

    def test_different_selection_rejects_second_evaluation(self):
        (self.reports / "selection.json").write_text(json.dumps({"selected_run_id": "other"}))
        with (
            patch.object(finalize, "configure_tracking"),
            patch.object(finalize, "require_artifact_access"),
            patch.object(finalize, "MlflowClient"),
            patch.object(finalize, "load_dataset") as load,
        ):
            with self.assertRaisesRegex(ValueError, "autre sélection"):
                finalize.finalize(self.reports)
            load.assert_not_called()

    def test_failure_before_test_evaluation_can_retry(self):
        self.report.unlink()
        with (
            patch.object(finalize, "configure_tracking"),
            patch.object(finalize, "require_artifact_access"),
            patch.object(finalize, "MlflowClient") as client,
            patch.object(finalize, "load_dataset", side_effect=RuntimeError("Reprise autorisée")),
        ):
            previous = Mock()
            previous.info.status = "FAILED"
            previous.data.tags = {}
            client.return_value.search_runs.return_value = [previous]
            candidate = client.return_value.get_run.return_value
            candidate.info.status = "FINISHED"
            candidate.data.tags = {"stage": "validation"}
            with self.assertRaisesRegex(RuntimeError, "Reprise autorisée"):
                finalize.finalize(self.reports)


if __name__ == "__main__":
    unittest.main()
