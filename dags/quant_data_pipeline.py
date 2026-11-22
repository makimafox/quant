"""Daily source ingestion, policy cleaning, Spark validation, and warehouse publication."""

from datetime import timedelta

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG, Param

def _capture_publication_snapshot(**context):
    import importlib
    from quant.eda import research_resumption
    return importlib.reload(research_resumption).capture_publication_snapshot(context["run_id"])


def _run_resumption_cycle():
    import importlib
    from quant.eda import research_resumption
    return importlib.reload(research_resumption).run_resumption_cycle()


with DAG(
    dag_id="quant_data_pipeline",
    start_date=pendulum.datetime(2026, 10, 3, tz="Asia/Bangkok"),
    schedule="0 6 * * *",
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5),
                  "execution_timeout": timedelta(hours=2)},
    params={"skip_ingest": Param(False, type="boolean",
                                 description="Use the existing twelve raw CSVs without downloading.")},
    tags=["quant", "etl", "spark"],
) as dag:
    ingest = BashOperator(
        task_id="ingest_raw",
        env={"SKIP_INGEST": "{{ params.skip_ingest | lower }}"},
        append_env=True,
        bash_command="""
set -euo pipefail
if [ "$SKIP_INGEST" = "true" ]; then
    echo "Using existing raw snapshot"
else
    python -m quant.data.pipeline.raw_ingestion --all --strict --max-retries 3
fi
""",
    )
    clean = BashOperator(
        task_id="clean_data",
        bash_command="set -euo pipefail\npython -m quant.data.pipeline.clean_pipeline",
    )
    validate = BashOperator(
        task_id="validate_with_spark",
        bash_command="""
set -euo pipefail
spark-submit --master spark://spark-master:7077 --deploy-mode client \\
    --conf spark.authenticate=true \\
    --conf spark.authenticate.secret="$SPARK_AUTH_SECRET" \\
    --conf spark.driver.host=airflow-scheduler \\
    --conf spark.driver.bindAddress=0.0.0.0 \\
    --conf spark.cores.max=1 --conf spark.executor.cores=1 \\
    --driver-memory 512m --executor-memory 512m \\
    /opt/quant/src/quant/data/pipeline/spark_validate.py
""",
    )
    load = BashOperator(
        task_id="load_warehouse",
        env={
            # Airflow containers do not mount the repository's research/ tree.
            # Persist revision evidence in the host-mounted Airflow logs volume.
            "MARKET_VOLUME_REVISION_AUDIT_PATH": (
                "/opt/airflow/logs/research/prospective/market_volume_revision_audit.jsonl"
            ),
        },
        append_env=True,
        bash_command="set -euo pipefail\npython -m quant.data.pipeline.db_loader --load-all",
    )
    publication_snapshot = PythonOperator(
        task_id="verify_publication_snapshot",
        python_callable=_capture_publication_snapshot,
    )
    ingest >> clean >> validate >> load >> publication_snapshot


with DAG(
    dag_id="quant_research_resumption",
    start_date=pendulum.datetime(2026, 10, 3, tz="Asia/Bangkok"),
    schedule="*/2 * * * *",
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=2),
                  "execution_timeout": timedelta(minutes=10)},
    tags=["quant", "research-resumption", "read-only"],
) as resumption_dag:
    reconcile_and_resume = PythonOperator(
        task_id="reconcile_completed_runs_and_resume_eligible_work",
        python_callable=_run_resumption_cycle,
    )
