"""DAG ordering and ingestion failure propagation without API calls."""

import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class AirflowPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "quant_dag", ROOT / "dags/quant_data_pipeline.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.dag = module.dag

    def test_publication_requires_every_stage(self):
        self.assertEqual(self.dag.max_active_runs, 1)
        self.assertFalse(self.dag.catchup)
        order = ["ingest_raw", "clean_data", "validate_with_spark", "load_warehouse"]
        self.assertEqual(set(self.dag.task_ids), set(order))
        for previous, current in zip(order, order[1:]):
            task = self.dag.get_task(current)
            self.assertEqual(task.upstream_task_ids, {previous})
            self.assertEqual(task.trigger_rule, "all_success")

    def test_ingestion_failure_and_snapshot_mode(self):
        command = self.dag.get_task("ingest_raw").bash_command
        with tempfile.TemporaryDirectory() as temp:
            python = Path(temp) / "python"
            python.write_text('#!/bin/sh\ncase "$*" in *--strict*) exit 7;; *) exit 0;; esac\n')
            python.chmod(0o755)
            env = {**os.environ, "PATH": f"{temp}:{os.environ['PATH']}"}
            result = subprocess.run(["bash", "-c", command],
                                    env={**env, "SKIP_INGEST": "false"}, capture_output=True)
            self.assertEqual(result.returncode, 7)
            result = subprocess.run(["bash", "-c", command],
                                    env={**env, "SKIP_INGEST": "true"}, capture_output=True)
            self.assertEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
